import torch

from swiftloop.engine import FreezeEngine
from .spec import ModelSpec

SPEC = ModelSpec(
    name="huginn", model_id="tomg-group-umd/huginn-0125", steps=32, min_freeze_step=3,
    reus_label_steps=tuple(range(1, 31)), ig_label_steps=(1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 28),
    exact_label_steps=(1, 2, 3, 4, 6, 8, 12, 16, 24), ig_nodes=2,
    shared_tail_rows=16, shared_random_rows=48,
    ig_label_docs={"winogrande": 300, "arc_challenge": 200, "hellaswag": 200},
    exact_label_docs={"winogrande": 200, "arc_challenge": 60, "hellaswag": 60},
    exact_rows_tail_random_nonshared={"winogrande": (4, 12, 8), "arc_challenge": (4, 12, 0),
                                      "hellaswag": (4, 12, 0)},
    batch_size={"winogrande": 16, "arc_challenge": 4, "hellaswag": 4},
    reus_shared_rows_weighted_by_choices=False,
    shared_context_tasks=("arc_challenge", "hellaswag"),
    target_eps={("ig", "winogrande"): 1e-5, ("ig", "arc_challenge"): 3.52e-7, ("ig", "hellaswag"): 1.6e-7,
                ("exact", "arc_challenge"): 3.52e-5, ("exact", "hellaswag"): 1.6e-5},
)
LOGITS_ONLY = {"return_logits": True, "return_latents": False, "return_head": False, "return_stats": False}


def load(path=SPEC.model_id, device="cuda", tf32=False, max_len=16384):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, dtype=torch.bfloat16).to(device).eval()
    if tf32:
        model = model.float()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    model.requires_grad_(False)
    install_per_position_initial_state(model, max_len)
    return model, tok


def install_per_position_initial_state(model, max_len, seed=1234):
    std = model.config.init_values["std"]
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.empty(max_len, model.config.n_embd).normal_(generator=generator)
    w = model.lm_head.weight
    model.initial_states = (x.clamp(-3, 3) * std * model.emb_scale).to(dtype=w.dtype, device=w.device)
    model.position_offset = 0

    def initialize_state(input_embeds, scale=1.0):
        B, T = input_embeds.shape[:2]
        o = model.position_offset
        return (model.initial_states[o:o + T] * scale).to(input_embeds.dtype)[None].expand(B, T, -1).clone()
    model.initialize_state = initialize_state


class Engine(FreezeEngine):
    def __init__(self, model):
        super().__init__()
        self.E = model.config.n_embd
        self.default_steps = model.config.mean_recurrence
        blocks = model.transformer.core_block
        for i, block in enumerate(blocks):
            block.attn.Wqkv.register_forward_hook(self._kv_hook(i))
        blocks[-1].register_forward_hook(lambda mod, inp, out: self.end_step(out) if self.prefill else None)
        model.register_forward_pre_hook(self._pre_hook, with_kwargs=True)

    def _pre_hook(self, mod, args, kwargs):
        x = kwargs.get("input_ids")
        x = x if x is not None else args[0]
        mask = kwargs.get("attention_mask")
        valid = mask.bool() if mask is not None else torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        n_steps = kwargs.get("num_steps")
        self.begin(valid, int(n_steps) if n_steps is not None else self.default_steps)

    def _kv_hook(self, entry):
        def replace_frozen_kv(mod, inp, out):
            if not self.prefill:
                return None
            kv = out[..., self.E:]
            new = self.kv(entry, kv)
            return None if new is kv else torch.cat([out[..., :self.E], new], -1)
        return replace_frozen_kv


class SharedContextCache:
    def __init__(self):
        self.k, self.v, self.store = {}, {}, True

    def update(self, k, v, block_idx, lookup_strategy=None):
        i = int(block_idx)
        if self.store:
            self.k[i], self.v[i] = k, v
            return k, v
        B = k.shape[0]
        return (torch.cat([self.k[i].expand(B, -1, -1, -1), k], 2), torch.cat([self.v[i].expand(B, -1, -1, -1), v], 2))


def score(model, eng, ids, cont, coef, n_rows=1, policy=None, record=None):
    x = torch.tensor([ids] * n_rows, device=model.device)
    with eng.run(policy=policy, record=record):
        logits = model(input_ids=x, num_steps=SPEC.steps, output_details=LOGITS_ONLY).logits
    L, n = len(ids), len(cont)
    logprobs = torch.log_softmax(logits[:, L - n:L].float(), -1)
    target = torch.tensor(cont, device=logprobs.device)[None, :, None].expand(n_rows, -1, 1)
    return coef * logprobs.gather(2, target).squeeze(-1).sum(1)


def kv_entries(capture, t):
    kv = capture["kv"][t]
    E = kv[0].shape[-1] // 2
    return [x for i in range(len(kv)) for x in (kv[i][0, :, :E], kv[i][0, :, E:])]


def path_scores(model, eng, ids, cont, coef, t, alpha):
    from torch.utils.checkpoint import checkpoint
    tr, E, dev = model.transformer, model.config.n_embd, model.device
    B, T, n = alpha.shape[0], len(ids), len(cont)
    alpha = alpha.detach().float().requires_grad_(True)
    state = {"step": -1, "kv_at_t": {}}

    def kv_hook(entry):
        def blend_toward_step_t(mod, inp, out):
            if state["step"] == t:
                state["kv_at_t"][entry] = out[..., E:].detach()
            elif state["step"] > t:
                o = out[..., E:].float()
                blended = o + alpha[..., None] * (state["kv_at_t"][entry].float() - o)
                return torch.cat([out[..., :E], blended.to(out.dtype)], -1)
            return None
        return blend_toward_step_t
    hooks = [block.attn.Wqkv.register_forward_hook(kv_hook(i)) for i, block in enumerate(tr.core_block)]
    try:
        freqs, block_idx = model.freqs_cis[:, :T], torch.tensor(0)
        with torch.no_grad():
            embeds = tr.wte(torch.tensor([ids] * B, device=dev)) * model.emb_scale
            for block in tr.prelude:
                embeds = block(embeds, freqs, block_idx, None, None)
            x = model.initialize_state(embeds)

        def recurrent_step(x, s):
            state["step"] = s
            x = tr.adapter(torch.cat([x, embeds], -1))
            for block in tr.core_block:
                x = block(x, freqs, block_idx, None, None)
            return x
        with torch.enable_grad():
            for s in range(SPEC.steps):
                if s <= t:
                    with torch.no_grad():
                        x = recurrent_step(x, s)
                    if s == t:
                        h_t = x.detach()
                else:
                    x = checkpoint(recurrent_step, x, s, use_reentrant=False, preserve_rng_state=False)
            state["step"] = -1
            x = (x.float() + alpha[..., None] * (h_t.float() - x.float())).to(x.dtype)
            x = tr.ln_f(x)
            for block in tr.coda:
                x = block(x, freqs, block_idx, None, None)
            x = tr.ln_f(x[:, T - n:T])
            logprobs = torch.log_softmax(model.lm_head(x).float(), -1)
            target = torch.tensor(cont, device=dev)[None, :, None].expand(B, -1, 1)
            scores = coef * logprobs.gather(2, target).squeeze(-1).sum(1)
            grad, = torch.autograd.grad(scores.sum(), alpha)
        return scores.detach(), grad
    finally:
        for hook in hooks:
            hook.remove()
