from contextlib import contextmanager

import torch

from swiftloop.engine import FreezeEngine


class LotusEngine(FreezeEngine):
    def __init__(self, backbone):
        super().__init__()
        self.n_layers = len(backbone.layers)
        for i, layer in enumerate(backbone.layers):
            layer.self_attn.k_proj.register_forward_hook(self._kv_hook(2 * i))
            layer.self_attn.v_proj.register_forward_hook(self._kv_hook(2 * i + 1))
        backbone.norm.register_forward_hook(lambda mod, inp, out: self.end_step(out) if self.prefill else None)
        self.ig_path = IntegratedGradientPath(backbone, self)

    def _kv_hook(self, entry):
        return lambda mod, inp, out: self.kv(entry, out) if self.prefill else None

    @contextmanager
    def passes(self, rows, n_loop, n_passes, device, policy=None, record=None):
        valid = torch.ones(rows, n_loop, dtype=torch.bool, device=device)
        start_latent = torch.zeros_like(valid)
        start_latent[:, 0] = True
        with self.run(policy=policy, context=valid, pinned=start_latent, record=record):
            self.begin(valid, n_passes)
            yield self
            self.active_per_pass = self.step_counts.pop()[0]
            self.recorded, self.capture = self.capture, None

    def latent_kv(self, kv_of_pass):
        return torch.stack([torch.cat([kv_of_pass[2 * i][:, 1:], kv_of_pass[2 * i + 1][:, 1:]], -1)
                            for i in range(self.n_layers)], 2)


class LatentPolicy:
    def __init__(self, freezing_policy):
        self.freezing_policy = freezing_policy

    def __call__(self, t, h, h_prev):
        latent = self.freezing_policy(h[:, 1:], None if h_prev is None else h_prev[:, 1:])
        return torch.cat([torch.zeros_like(latent[:, :1]), latent], 1)


class IntegratedGradientPath:
    def __init__(self, backbone, eng):
        self.eng, self.t, self.alpha, self.kv_at_t = eng, None, None, None
        for i, layer in enumerate(backbone.layers):
            layer.self_attn.k_proj.register_forward_hook(self._hook(2 * i))
            layer.self_attn.v_proj.register_forward_hook(self._hook(2 * i + 1))

    def _hook(self, entry):
        def blend_toward_pass_t(mod, inp, out):
            if self.alpha is None or not self.eng.prefill or self.eng.step <= self.t:
                return None
            al = torch.cat([torch.zeros_like(self.alpha[:, :1]), self.alpha], 1)[..., None]
            o = out.float()
            return (o + al * (self.kv_at_t[entry].float() - o)).to(out.dtype)
        return blend_toward_pass_t


def kv_reuse_deviation(kvs):
    out = []
    for t in range(len(kvs) - 1):
        a = kvs[t].float()
        d = []
        for u in range(t + 1, len(kvs)):
            b = kvs[u].float()
            d.append(((a - b).norm(dim=-1) / b.norm(dim=-1).clamp(min=1e-6)).mean(-1))
        out.append(torch.stack(d).max(0).values)
    return torch.stack(out, 1)
