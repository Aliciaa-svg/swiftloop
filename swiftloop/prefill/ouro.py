import torch

from swiftloop.engine import FreezeEngine
from .spec import ModelSpec

SPEC = ModelSpec(
    name="ouro", model_id="ByteDance/Ouro-1.4B", steps=4, min_freeze_step=1,
    reus_label_steps=(0, 1, 2), ig_label_steps=(0, 1, 2), exact_label_steps=(0, 1, 2), ig_nodes=4,
    shared_tail_rows=64, shared_random_rows=320,
    ig_label_docs={"winogrande": None, "arc_challenge": None, "hellaswag": None},
    exact_label_docs={"winogrande": None, "arc_challenge": None, "hellaswag": None},
    exact_rows_tail_random_nonshared={"winogrande": (32, 32, None), "arc_challenge": (8, 16, None),
                                      "hellaswag": (8, 16, None)},
    batch_size={"winogrande": 16, "arc_challenge": 4, "hellaswag": 16},
    reus_shared_rows_weighted_by_choices=True,
    target_eps={("ig", "hellaswag"): 1.6e-5, ("exact", "arc_challenge"): 3.52e-5, ("exact", "hellaswag"): 1.6e-5},
)


def load(path=SPEC.model_id, device="cuda", tf32=False):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to(device).eval()
    if tf32:
        model = model.float()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    model.requires_grad_(False)
    return model, tok


class Engine(FreezeEngine):
    def __init__(self, model):
        super().__init__()
        core = model.model
        for i, layer in enumerate(core.layers):
            layer.self_attn.k_proj.register_forward_hook(self._kv_hook(2 * i))
            layer.self_attn.v_proj.register_forward_hook(self._kv_hook(2 * i + 1))
        core.norm.register_forward_hook(lambda mod, inp, out: self.end_step(out) if self.prefill else None)
        core.register_forward_pre_hook(self._pre_hook, with_kwargs=True)
        self.ig_path = IntegratedGradientPath(core, self)

    def _pre_hook(self, mod, args, kwargs):
        x = kwargs.get("input_ids")
        x = x if x is not None else kwargs.get("inputs_embeds")
        mask = kwargs.get("attention_mask")
        valid = mask.bool() if mask is not None else torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        self.begin(valid, mod.total_ut_steps)

    def _kv_hook(self, entry):
        return lambda mod, inp, out: self.kv(entry, out) if self.prefill else None


class IntegratedGradientPath:
    def __init__(self, core, eng):
        self.eng, self.t, self.alpha, self.kv_at_t = eng, None, None, {}
        for i, layer in enumerate(core.layers):
            layer.self_attn.k_proj.register_forward_hook(self._hook(2 * i))
            layer.self_attn.v_proj.register_forward_hook(self._hook(2 * i + 1))

    def _hook(self, entry):
        def blend_toward_step_t(mod, inp, out):
            if self.alpha is None or not self.eng.prefill or self.eng.step < self.t:
                return None
            if self.eng.step == self.t:
                self.kv_at_t[entry] = out.detach()
                return None
            o = out.float()
            return (o + self.alpha[..., None] * (self.kv_at_t[entry].float() - o)).to(out.dtype)
        return blend_toward_step_t


def continuation_scores(h, lm_head_weight, cont, coef):
    logits = h.float() @ lm_head_weight.float().T
    target = torch.tensor(cont, device=h.device)[None, :, None].expand(h.shape[0], -1, 1)
    return coef * torch.log_softmax(logits, -1).gather(2, target).squeeze(-1).sum(1)


def score(model, eng, ids, cont, coef, n_rows=1, policy=None, record="h"):
    x = torch.tensor([ids] * n_rows, device=model.device)
    with eng.run(policy=policy, record=record):
        model(input_ids=x, use_cache=False, logits_to_keep=1)
    return continuation_scores(eng.capture["h"][-1][:, -len(cont):], model.lm_head.weight, cont, coef)


def kv_entries(capture, t):
    kv = capture["kv"][t]
    return [torch.cat([kv[2 * i][0], kv[2 * i + 1][0]], -1) for i in range(len(kv) // 2)]


def path_scores(model, eng, ids, cont, coef, t, alpha):
    path = eng.ig_path
    alpha = alpha.detach().float().requires_grad_(True)
    path.t, path.alpha, path.kv_at_t = t, alpha, {}
    try:
        with torch.enable_grad():
            scores = score(model, eng, ids, cont, coef, n_rows=alpha.shape[0])
            grad, = torch.autograd.grad(scores.sum(), alpha)
    finally:
        path.alpha, path.kv_at_t, eng.capture = None, {}, None
    return scores.detach(), grad
