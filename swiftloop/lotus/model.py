import re

import torch

from .engine import LatentPolicy, LotusEngine, kv_reuse_deviation

K, C, R = 6, 25, 6
ANSWER_PROMPT = "The answer is:"
MODELS = {
    "codi1b": {"family": "codi", "base": "meta-llama/Llama-3.2-1B-Instruct", "max_new": 16},
    "codi3b": {"family": "codi", "base": "meta-llama/Llama-3.2-3B-Instruct", "max_new": 16},
    "lotus3b": {"family": "coconut", "base": "yingfanbot/gsm-lotus-llama3b", "max_new": 24},
}


def clone_cache(cache, batch=None):
    from transformers import DynamicCache
    new = DynamicCache()
    if batch is None:
        new.key_cache, new.value_cache = list(cache.key_cache), list(cache.value_cache)
    else:
        new.key_cache = [k.expand(batch, -1, -1, -1) for k in cache.key_cache]
        new.value_cache = [v.expand(batch, -1, -1, -1) for v in cache.value_cache]
    new._seen_tokens = cache._seen_tokens
    return new


def extract_answer_number(text):
    pred = re.findall(r"-?\d+\.?\d*", text.replace(",", ""))
    return float(pred[-1]) if pred else float("inf")


def judge_codi(text, gold):
    p = extract_answer_number(text)
    try:
        g = float(gold.replace(",", ""))
    except ValueError:
        g = float("inf")
    return p, p == g


def extract_answer(text):
    parts = text.split("###")
    if len(parts) > 1:
        ans = parts[-1].replace(",", "").strip()
        if ans:
            return ans
    numbers = re.findall(r"-?[\d,]+\.?\d*", text)
    if numbers:
        return numbers[-1].replace(",", "").strip()
    return text.split("#")[-1].replace(",", "").strip()


def same_value(pred, gold):
    if pred is None:
        return False
    p, g = str(pred).replace(",", "").strip(), str(gold).replace(",", "").strip()
    try:
        return float(p) == float(g)
    except ValueError:
        return p == g


def judge_coconut(text, gold):
    p = extract_answer(text)
    return p, bool(same_value(p, gold))


class LoopRunner:
    def __init__(self, causal, tok, *, start_id, lat_id, end_id, pad_id, check, encode, judge, max_new,
                 n_lat=K * C, loops=R):
        self.causal, self.tok = causal, tok
        self.backbone, self.head = causal.model, causal.lm_head
        self.emb = causal.get_input_embeddings()
        self.n_layers = len(self.backbone.layers)
        self.engine = LotusEngine(self.backbone)
        self.start_id, self.lat_id, self.end_id, self.pad_id = start_id, lat_id, end_id, pad_id
        self.eos = tok.eos_token_id
        self.check, self.encode, self.judge, self.max_new = check, encode, judge, max_new
        self.n_lat, self.n_loop, self.R = n_lat, 1 + n_lat, loops

    @property
    def device(self):
        return self.head.weight.device

    @property
    def d_model(self):
        return self.head.weight.shape[1]

    def prep(self, questions):
        from transformers import DynamicCache
        dev = self.device
        qs = [self.encode(q) for q in questions]
        B, L = len(qs), max(len(q) for q in qs)
        q_ids = torch.full((B, L), self.pad_id, dtype=torch.long)
        q_mask = torch.zeros(B, L, dtype=torch.long)
        for i, q in enumerate(qs):
            q_ids[i, L - len(q):] = torch.tensor(q)
            q_mask[i, L - len(q):] = 1
        q_ids, q_mask = q_ids.to(dev), q_mask.to(dev)
        Lq = q_mask.sum(1)
        kv_q = self.backbone(input_ids=q_ids, attention_mask=q_mask, position_ids=(q_mask.cumsum(1) - 1).clamp(min=0),
                             past_key_values=DynamicCache(), use_cache=True).past_key_values
        ids = torch.full((B, self.n_loop), self.lat_id, dtype=torch.long, device=dev)
        ids[:, 0] = self.start_id
        mask = torch.cat([q_mask, torch.ones_like(ids)], 1)
        cp = len(self.check)
        return {"B": B, "q_mask": q_mask, "Lq": Lq, "kv_q": kv_q, "X0": self.emb(ids),
                "pos": Lq[:, None] + torch.arange(self.n_loop, device=dev)[None], "mask": mask,
                "cid": torch.tensor([self.check], device=dev).expand(B, -1),
                "cmask": torch.cat([mask, torch.ones(B, cp, dtype=mask.dtype, device=dev)], 1),
                "cpos": Lq[:, None] + self.n_loop + torch.arange(cp, device=dev)[None]}

    def loop_pass(self, ctx, H, rows=None):
        X0, mask, pos = ctx["X0"], ctx["mask"], ctx["pos"]
        if rows is not None:
            X0, mask, pos = X0.expand(rows, -1, -1), mask.expand(rows, -1), pos.expand(rows, -1)
        X = X0 if H is None else torch.cat([X0[:, :1], X0[:, 1:] + H], 1)
        o = self.backbone(inputs_embeds=X, attention_mask=mask, position_ids=pos,
                          past_key_values=clone_cache(ctx["kv_q"], rows), use_cache=True)
        return o.last_hidden_state[:, 1:], o.past_key_values

    def answer_check_hidden(self, ctx, kv, rows=None):
        cid, cmask, cpos = ctx["cid"], ctx["cmask"], ctx["cpos"]
        if rows is not None:
            cid, cmask, cpos = cid.expand(rows, -1), cmask.expand(rows, -1), cpos.expand(rows, -1)
        o = self.backbone(input_ids=cid, attention_mask=cmask, position_ids=cpos,
                          past_key_values=clone_cache(kv), use_cache=True)
        return o.last_hidden_state[:, -1]

    def margin(self, h, a, b):
        with torch.autocast(self.device.type, enabled=False):
            return h.float() @ (self.head.weight[a].float() - self.head.weight[b].float())

    def rollout(self, ctx, policy=None, capture=False):
        eng = self.engine
        with eng.passes(ctx["B"], self.n_loop, self.R + 1, self.device,
                        policy=None if policy is None else LatentPolicy(policy), record="kv" if capture else None):
            H = None
            for _ in range(self.R + 1):
                H, kv = self.loop_pass(ctx, H)
        out = {"active": eng.active_per_pass, "texts": self.decode(ctx, kv)}
        if capture:
            rec, eng.recorded = eng.recorded, None
            with torch.autocast(self.device.type, enabled=False):
                out["h"] = torch.stack([h[:, 1:].half() for h in rec["h"]], 1)
            out["ekv"] = kv_reuse_deviation([eng.latent_kv(kv_of_pass) for kv_of_pass in rec["kv"]])
        return out

    def decode(self, ctx, kv):
        B, dev = ctx["B"], self.device
        cache = clone_cache(kv)
        m = torch.cat([ctx["q_mask"], torch.ones(B, self.n_loop, dtype=ctx["q_mask"].dtype, device=dev)], 1)
        cur = torch.full((B, 1), self.end_id, dtype=torch.long, device=dev)
        toks, done = [[] for _ in range(B)], [False] * B
        for step in range(self.max_new):
            m = torch.cat([m, torch.ones(B, 1, dtype=m.dtype, device=dev)], 1)
            o = self.backbone(input_ids=cur, attention_mask=m, position_ids=ctx["Lq"][:, None] + self.n_loop + step,
                              past_key_values=cache, use_cache=True)
            cache = o.past_key_values
            nxt = self.head(o.last_hidden_state[:, -1]).argmax(-1)
            for i, x in enumerate(nxt.tolist()):
                if not done[i]:
                    if x == self.eos:
                        done[i] = True
                    else:
                        toks[i].append(x)
            if all(done):
                break
            cur = nxt[:, None]
        return [self.tok.decode(t, skip_special_tokens=True) for t in toks]


def codi_runner(model, tok, max_new=16):
    prompt = tok(ANSWER_PROMPT, add_special_tokens=False)["input_ids"]
    space = tok(f"{ANSWER_PROMPT} 1", add_special_tokens=False)["input_ids"][len(prompt)]
    assert tok.decode([space]) == " ", "expected a lone-space token after the answer prompt"
    return LoopRunner(model.causal, tok, start_id=model.start_id, lat_id=model.lat_id, end_id=model.end_id,
                      pad_id=model.pad_id, check=[model.end_id] + prompt + [space],
                      encode=lambda q: tok(q.strip().replace("  ", " "))["input_ids"], judge=judge_codi,
                      max_new=max_new, n_lat=model.K * model.c, loops=model.R)


def coconut_runner(path, device="cuda", dtype=torch.bfloat16, max_new=24):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    tok.pad_token = tok.eos_token
    for t in ("<|start-latent|>", "<|end-latent|>", "<|latent|>"):
        tok.add_tokens(t)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype)
    if model.get_input_embeddings().weight.shape[0] < len(tok):
        model.resize_token_embeddings(len(tok))
    model = model.to(device).to(dtype).eval()
    assert all(m.inv_freq.dtype == dtype for m in model.modules() if hasattr(m, "inv_freq")), "RoPE must run in bf16"
    marker = tok.encode("###", add_special_tokens=False)
    space = tok.encode("### 1", add_special_tokens=False)
    assert len(marker) == 1 and space[0] == marker[0] and tok.decode([space[1]]) == " ", space
    end_id = tok.convert_tokens_to_ids("<|end-latent|>")
    return LoopRunner(model, tok, start_id=tok.convert_tokens_to_ids("<|start-latent|>"),
                      lat_id=tok.convert_tokens_to_ids("<|latent|>"), end_id=end_id, pad_id=tok.eos_token_id,
                      check=[end_id, marker[0], space[1]],
                      encode=lambda q: tok.encode(q.strip() + "\n", add_special_tokens=True),
                      judge=judge_coconut, max_new=max_new)


def load_runner(name, ckpt=None, base=None, device="cuda"):
    spec = MODELS[name]
    if spec["family"] == "codi":
        from .codi import load_codi
        assert ckpt, f"{name} needs --ckpt, a LoRA checkpoint such as lora_epoch10.pt"
        model, tok = load_codi(base or spec["base"], ckpt, device)
        runner = codi_runner(model, tok, spec["max_new"])
    else:
        runner = coconut_runner(ckpt or base or spec["base"], device, max_new=spec["max_new"])
    runner.causal.requires_grad_(False)
    return runner
