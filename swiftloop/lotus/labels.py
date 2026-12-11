import glob
import os

import numpy as np
import torch

from swiftloop.engine import SingleFreeze


def dense_states(runner, ctx):
    eng = runner.engine
    with eng.passes(1, runner.n_loop, runner.R + 1, runner.device, record="kv"):
        H = None
        for _ in range(runner.R + 1):
            H, kv = runner.loop_pass(ctx, H)
    rec, eng.recorded = eng.recorded, None
    h = runner.answer_check_hidden(ctx, kv)
    with torch.autocast(runner.device.type, enabled=False):
        z = runner.head.weight.float() @ h[0].float()
    a, b = z.topk(2).indices.tolist()
    return rec["kv"], rec["h"], a, b, float(z[a] - z[b])


def passes_after(runner, ctx, kvs, hs, t, rows, policy=None):
    eng = runner.engine
    with eng.passes(rows, runner.n_loop, runner.R + 1, runner.device, policy=policy):
        h = eng.resume_after_step(t, hs[t].expand(rows, -1, -1), {e: v.expand(rows, -1, -1) for e, v in kvs[t].items()})
        H = h[:, 1:]
        for _ in range(t + 1, runner.R + 1):
            H, kv = runner.loop_pass(ctx, H, rows)
    return runner.answer_check_hidden(ctx, kv, rows)


def exact_change(runner, ctx, kvs, hs, a, b, chunk=50):
    R, M, dev = runner.R, runner.n_lat, runner.device
    out = np.zeros((R, M))
    for t in range(R):
        for c0 in range(0, M, chunk):
            latents = list(range(c0, min(c0 + chunk, M)))
            rows = len(latents) + 1
            only_one_frozen = SingleFreeze([-1] + [t] * len(latents), [0] + [1 + m for m in latents], dev)
            mg = runner.margin(passes_after(runner, ctx, kvs, hs, t, rows, only_one_frozen), a, b)
            out[t, c0:c0 + rows - 1] = (mg[1:] - mg[0]).cpu().numpy()
    return out


def ig_change(runner, ctx, kvs, hs, a, b, nodes=4, bs=4):
    path, R, M, dev = runner.engine.ig_path, runner.R, runner.n_lat, runner.device
    alphas = [(2 * k - 1) / (2 * nodes) for k in range(1, nodes + 1)]
    grads = torch.zeros(len(alphas), R, M, device=dev)
    for t in range(R):
        for k0 in range(0, len(alphas), bs):
            al = torch.tensor(alphas[k0:k0 + bs], device=dev)[:, None].repeat(1, M).requires_grad_(True)
            path.t, path.alpha, path.kv_at_t = t, al, kvs[t]
            try:
                with torch.enable_grad():
                    mg = runner.margin(passes_after(runner, ctx, kvs, hs, t, len(al)), a, b)
                    g, = torch.autograd.grad(mg.sum(), al)
            finally:
                path.alpha = path.kv_at_t = None
            grads[k0:k0 + len(al), t] = g.float()
    return grads.mean(0).cpu().numpy()


def merge_labels(label_dir, kind, n):
    parts = sorted(glob.glob(os.path.join(label_dir, f"{kind}_*_*.npz")),
                   key=lambda p: int(os.path.basename(p).split("_")[-2]))
    parts = [np.load(p) for p in parts]
    assert parts, f"no {kind} labels in {label_dir}"
    starts, ends = [int(p["start"]) for p in parts], [int(p["end"]) for p in parts]
    assert starts[0] == 0 and starts[1:] == ends[:-1] and ends[-1] >= n, \
        f"label shards {list(zip(starts, ends))}, need 0..{n}"
    return np.concatenate([p["labels"] for p in parts])[:n]
