from contextlib import contextmanager

import torch


class FreezeEngine:
    def __init__(self):
        self.enabled = self.prefill = False
        self.policy = None
        self.context = None
        self.pinned = None
        self.record = None
        self.capture = None
        self.step_counts = []

    @contextmanager
    def run(self, policy=None, context=None, pinned=None, record=None):
        self.enabled, self.policy, self.context, self.pinned, self.record = True, policy, context, pinned, record
        try:
            yield self
        finally:
            self.enabled = self.prefill = False
            self.policy = self.context = self.pinned = self.record = None

    def begin(self, valid, n_steps):
        self.prefill = self.enabled and valid.shape[1] > 1
        if not self.prefill:
            return
        self.R, self.step, self.valid = n_steps, 0, valid
        self.counted = valid if self.context is None else valid & self.context
        self.frozen = torch.zeros_like(valid)
        self.kv_frozen, self.kv_current, self.h_frozen, self.h_prev, self.active = {}, {}, None, None, []
        if self.record is not None:
            self.capture = {"h": [None] * n_steps, "kv": [{} for _ in range(n_steps)] if self.record == "kv" else None}

    def kv(self, entry, kv):
        if self.h_frozen is not None:
            kv = torch.where(self.frozen[..., None], self.kv_frozen[entry], kv)
        self.kv_current[entry] = kv
        if self.record == "kv":
            self.capture["kv"][self.step][entry] = kv
        return kv

    def end_step(self, h):
        t = self.step
        if self.h_frozen is not None:
            h = torch.where(self.frozen[..., None], self.h_frozen, h)
        live = self.valid & ~self.frozen
        self.active.append((live & self.counted).sum(1))
        if self.record is not None:
            self.capture["h"][t] = h
        if self.policy is not None and t < self.R - 1:
            eligible = live if self.context is None else live & self.context & ~self.pinned
            new = self.policy(t, h, self.h_prev) & eligible
            if bool(new.any()):
                hd = h.detach()
                self.h_frozen = hd.clone() if self.h_frozen is None else torch.where(new[..., None], hd, self.h_frozen)
                for entry, v in self.kv_current.items():
                    old = self.kv_frozen.get(entry, torch.zeros_like(v))
                    self.kv_frozen[entry] = torch.where(new[..., None], v.detach(), old)
                self.frozen = self.frozen | new
        self.h_prev = h
        self.step += 1
        if self.step == self.R:
            self.step_counts.append((torch.stack(self.active, 1).cpu(), self.counted.sum(1).cpu()))
            self.prefill = False
        return h

    def resume_after_step(self, step, h, kv):
        self.step, self.kv_current = step, dict(kv)
        return self.end_step(h)

    def steps_per_counted_position(self):
        active = sum(float(a.sum()) for a, _ in self.step_counts)
        counted = sum(float(c.sum()) for _, c in self.step_counts)
        return active / max(counted, 1.0)


class StepwisePolicy:
    def __init__(self, freezing_policy, min_freeze_step):
        self.freezing_policy, self.min_freeze_step = freezing_policy, min_freeze_step

    @torch.no_grad()
    def __call__(self, t, h, h_prev):
        if t < self.min_freeze_step:
            return torch.zeros(h.shape[:2], dtype=torch.bool, device=h.device)
        return self.freezing_policy(h, torch.zeros_like(h) if h_prev is None else h_prev)


class SingleFreeze:
    def __init__(self, freeze_step, position, device):
        self.freeze_step = torch.as_tensor(freeze_step, device=device)
        self.position = torch.as_tensor(position, device=device)

    def __call__(self, t, h, h_prev):
        mask = torch.zeros(h.shape[:2], dtype=torch.bool, device=h.device)
        rows = (self.freeze_step == t).nonzero().squeeze(-1)
        mask[rows, self.position[rows]] = True
        return mask
