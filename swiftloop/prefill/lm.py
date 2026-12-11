import torch
from lm_eval.api.model import LM

from . import huginn
from .tasks import encode_pair


class ContextFreezingLM(LM):
    def __init__(self, model, tok, eng, batch_size, policy=None):
        super().__init__()
        self.model, self.tok, self.eng, self.batch_size, self.policy = model, tok, eng, batch_size, policy

    def loglikelihood_rolling(self, requests):
        raise NotImplementedError

    def generate_until(self, requests):
        raise NotImplementedError

    def _batches(self, encoded):
        order = sorted(range(len(encoded)), key=lambda i: -(len(encoded[i][0]) + len(encoded[i][1])))
        for b0 in range(0, len(order), self.batch_size):
            yield order[b0:b0 + self.batch_size]

    @staticmethod
    def _loglik_and_greedy(logprobs, cont):
        target = torch.tensor(cont, device=logprobs.device)
        return float(logprobs.gather(1, target[:, None]).sum()), bool((logprobs.argmax(-1) == target).all())


class OuroLM(ContextFreezingLM):
    def loglikelihood(self, requests):
        encoded = [encode_pair(self.tok, *r.args) for r in requests]
        results = [None] * len(encoded)
        dev = self.model.device
        for idx in self._batches(encoded):
            seqs = [(encoded[i][0] + encoded[i][1])[:-1] for i in idx]
            B, T, K = len(idx), max(len(s) for s in seqs), max(len(encoded[i][1]) for i in idx)
            ids = torch.full((B, T), self.tok.eos_token_id, dtype=torch.long)
            mask = torch.zeros(B, T, dtype=torch.long)
            context = torch.zeros(B, T, dtype=torch.bool)
            pinned = torch.zeros(B, T, dtype=torch.bool)
            for k, (s, i) in enumerate(zip(seqs, idx)):
                pad, n_context = T - len(s), len(encoded[i][0])
                ids[k, pad:], mask[k, pad:] = torch.tensor(s), 1
                context[k, pad:pad + n_context] = True
                pinned[k, pad + n_context - 1] = True
            ids, mask = ids.to(dev), mask.to(dev)
            positions = (mask.cumsum(1) - 1).clamp(min=0)
            with torch.no_grad(), self.eng.run(self.policy, context.to(dev), pinned.to(dev)):
                logits = self.model(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=False,
                                    logits_to_keep=K).logits.float()
            for k, i in enumerate(idx):
                cont = encoded[i][1]
                results[i] = self._loglik_and_greedy(torch.log_softmax(logits[k, K - len(cont):], -1), cont)
        return results


class HuginnLM(ContextFreezingLM):
    def __init__(self, model, tok, eng, batch_size, policy=None, shared_context=False):
        super().__init__(model, tok, eng, batch_size, policy)
        self.shared_context = shared_context

    def loglikelihood(self, requests):
        encoded = [encode_pair(self.tok, *r.args) for r in requests]
        return self._shared_contexts(encoded) if self.shared_context else self._whole_sequences(encoded)

    def _whole_sequences(self, encoded):
        results = [None] * len(encoded)
        dev, pad = self.model.device, self.tok.pad_token_id
        for idx in self._batches(encoded):
            seqs = [(encoded[i][0] + encoded[i][1])[:-1] for i in idx]
            B, T = len(idx), max(len(s) for s in seqs)
            ids = torch.full((B, T), pad, dtype=torch.long)
            mask = torch.zeros(B, T, dtype=torch.long)
            context = torch.zeros(B, T, dtype=torch.bool)
            pinned = torch.zeros(B, T, dtype=torch.bool)
            for k, (s, i) in enumerate(zip(seqs, idx)):
                n_context = len(encoded[i][0])
                ids[k, :len(s)], mask[k, :len(s)] = torch.tensor(s), 1
                context[k, :n_context] = True
                pinned[k, n_context - 1] = True
            with torch.no_grad(), self.eng.run(self.policy, context.to(dev), pinned.to(dev)):
                logits = self.model(input_ids=ids.to(dev), attention_mask=mask.to(dev), num_steps=huginn.SPEC.steps,
                                    output_details=huginn.LOGITS_ONLY).logits
            for k, i in enumerate(idx):
                L, cont = len(seqs[k]), encoded[i][1]
                results[i] = self._loglik_and_greedy(torch.log_softmax(logits[k, L - len(cont):L].float(), -1), cont)
            del logits
        return results

    def _shared_contexts(self, encoded):
        groups = {}
        for i, (context_ids, _) in enumerate(encoded):
            groups.setdefault(tuple(context_ids), []).append(i)
        results = [None] * len(encoded)
        dev, pad, R = self.model.device, self.tok.pad_token_id, huginn.SPEC.steps
        for context_ids, idx in sorted(groups.items(), key=lambda kv: -len(kv[0])):
            Tc = len(context_ids)
            context = torch.ones(1, Tc, dtype=torch.bool, device=dev)
            pinned = torch.zeros(1, Tc, dtype=torch.bool, device=dev)
            pinned[0, -1] = True
            cache = huginn.SharedContextCache()
            conts = [encoded[i][1] for i in idx]
            Tq = max(len(x) for x in conts) - 1
            with torch.no_grad():
                with self.eng.run(self.policy, context, pinned):
                    last_logits = self.model(input_ids=torch.tensor([list(context_ids)], device=dev), num_steps=R,
                                             past_key_values=cache, output_details=huginn.LOGITS_ONLY).logits[0, -1]
                first_logprobs = torch.log_softmax(last_logits.float(), -1)
                cont_logprobs = None
                if Tq > 0:
                    cache.store = False
                    cont_ids = torch.full((len(idx), Tq), pad, dtype=torch.long, device=dev)
                    for k, x in enumerate(conts):
                        if len(x) > 1:
                            cont_ids[k, :len(x) - 1] = torch.tensor(x[:-1])
                    self.model.position_offset = Tc
                    try:
                        logits = self.model(input_ids=cont_ids, num_steps=R, past_key_values=cache,
                                            position_ids=torch.arange(Tc, Tc + Tq, device=dev),
                                            output_details=huginn.LOGITS_ONLY).logits
                        cont_logprobs = torch.log_softmax(logits.float(), -1)
                    finally:
                        self.model.position_offset = 0
            for k, i in enumerate(idx):
                x = conts[k]
                total, greedy = float(first_logprobs[x[0]]), int(first_logprobs.argmax()) == x[0]
                if len(x) > 1:
                    rest, rest_greedy = self._loglik_and_greedy(cont_logprobs[k, :len(x) - 1], x[1:])
                    total, greedy = total + rest, greedy and rest_greedy
                results[i] = (total, greedy)
        return results


def make_lm(model_name, model, tok, eng, task, batch_size, policy=None):
    if model_name == "ouro":
        return OuroLM(model, tok, eng, batch_size, policy)
    return HuginnLM(model, tok, eng, batch_size, policy, shared_context=task in huginn.SPEC.shared_context_tasks)
