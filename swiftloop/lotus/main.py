import argparse
import json
import os
import time

import numpy as np
import torch

from swiftloop.policy import DEFAULT_ETA, FreezingPolicy, PredictorTrainer, ThresholdSelector, features, freezing_target

from .data import SPLITS, load_split
from .labels import dense_states, exact_change, ig_change, merge_labels
from .model import MODELS, load_runner

GRID_SHARES = {"reus": (0.2, 0.5, 0.7, 0.85, 0.95), "ig": (0.5, 0.7, 0.85, 0.95), "exact": (0.5, 0.7, 0.85, 0.95)}
GRID_SIZE = {"reus": 14, "ig": 12, "exact": 12}
MIN_LOOPS_SAVED_TO_EXTEND_HI = 0.2


def path(args, name):
    return os.path.join(args.out, name)


def save_json(obj, f, indent=None):
    with open(f, "w") as fh:
        json.dump(obj, fh, indent=indent)


def load_json(f):
    with open(f) as fh:
        return json.load(fh)


def bf16_autocast(device, enabled=True):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=enabled)


def get_runner(args):
    return load_runner(args.model, ckpt=args.ckpt, base=args.base, device=args.device)


def selector_for(kind, n_grid=0):
    return ThresholdSelector(n=n_grid or GRID_SIZE[kind], shares=GRID_SHARES[kind])


def policy_path(args):
    return path(args, f"predictor_{args.kind}.pt")


def run_policies(runner, questions, golds, policies, bs):
    res = {k: {"ok": [], "problem_loops": []} for k in policies}
    t0 = time.time()
    with torch.no_grad(), bf16_autocast(runner.device):
        for bi in range(0, len(questions), bs):
            ctx = runner.prep(questions[bi:bi + bs])
            for name, policy in policies.items():
                out = runner.rollout(ctx, policy)
                res[name]["ok"] += [bool(runner.judge(x, g)[1]) for x, g in zip(out["texts"], golds[bi:bi + bs])]
                res[name]["problem_loops"] += (out["active"].sum(1).double() / runner.n_loop - 1).tolist()
            print(f"{min(bi + bs, len(questions))}/{len(questions)}  {time.time() - t0:.0f}s", flush=True)
    return res


def summary(r):
    return {"acc": float(np.mean(r["ok"])), "loops": float(np.mean(r["problem_loops"]))}


def tau_name(tau):
    return f"tau={tau!r}"


def dump(args):
    runner = get_runner(args)
    qs, golds = load_split("valid", args.data_dir, args.limit)
    n, R, M = len(qs), runner.R, runner.n_lat
    hm = np.lib.format.open_memmap(path(args, "valid_h.npy"), mode="w+", dtype=np.float16,
                                   shape=(n, R + 1, M, runner.d_model))
    ekv = np.zeros((n, R, M), dtype=np.float16)
    ok = []
    t0 = time.time()
    with torch.no_grad(), bf16_autocast(runner.device):
        for bi in range(0, n, args.eval_bs):
            ctx = runner.prep(qs[bi:bi + args.eval_bs])
            out = runner.rollout(ctx, capture=True)
            hm[bi:bi + ctx["B"]] = out["h"].cpu().numpy()
            ekv[bi:bi + ctx["B"]] = out["ekv"].cpu().numpy()
            ok += [bool(runner.judge(x, g)[1]) for x, g in zip(out["texts"], golds[bi:bi + ctx["B"]])]
            print(f"{min(bi + ctx['B'], n)}/{n}  {time.time() - t0:.0f}s", flush=True)
    hm.flush()
    np.save(path(args, "valid_ekv.npy"), ekv)
    save_json({"split": "valid", "n": n, "acc": float(np.mean(ok)), "ok": ok}, path(args, "dense_valid.json"))
    print(f"dense valid accuracy {100 * np.mean(ok):.2f}%; wrote valid_h.npy {hm.shape}, valid_ekv.npy {ekv.shape}")


def labels(args):
    runner = get_runner(args)
    qs, _ = load_split("valid", args.data_dir, args.limit)
    start, end = args.start, min(args.end or len(qs), len(qs))
    exact = args.kind == "exact"
    if exact:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        runner.causal.float()
    lab, margin, ab = [], [], []
    t0 = time.time()
    for i in range(start, end):
        with torch.no_grad(), bf16_autocast(runner.device, enabled=not exact):
            ctx = runner.prep([qs[i]])
            kvs, hs, a, b, m = dense_states(runner, ctx)
            if exact:
                lab.append(exact_change(runner, ctx, kvs, hs, a, b, chunk=args.chunk))
        if not exact:
            with bf16_autocast(runner.device):
                lab.append(ig_change(runner, ctx, kvs, hs, a, b, nodes=args.ig_nodes, bs=args.ig_bs))
        margin.append(m)
        ab.append((a, b))
        print(f"{i + 1 - start}/{end - start}  {time.time() - t0:.0f}s", flush=True)
    os.makedirs(path(args, "labels"), exist_ok=True)
    f = path(args, os.path.join("labels", f"{args.kind}_{start}_{end}.npz"))
    np.savez_compressed(f, labels=np.stack(lab).astype(np.float32), margin=np.array(margin), ab=np.array(ab),
                        start=start, end=end)
    print("wrote", f)


def feature_rows(h, device):
    n, T1, M, D = h.shape
    Hg = torch.from_numpy(np.array(h)).to(device).view(-1, D)
    q, t, m = np.meshgrid(np.arange(n), np.arange(T1 - 1), np.arange(M), indexing="ij")
    row = torch.as_tensor(((q * T1 + t) * M + m).reshape(-1), device=device)
    first_pass = torch.as_tensor((t == 0).reshape(-1), device=device)

    def X(idx):
        r = row[idx]
        cur = Hg[r].float()
        return features(cur, torch.where(first_pass[idx, None], cur, Hg[(r - M).clamp(min=0)].float()))
    return X, q.reshape(-1)


def fit(args):
    h = np.load(path(args, "valid_h.npy"), mmap_mode="r")
    n, T1, M, D = h.shape
    if args.kind == "reus":
        c = np.load(path(args, "valid_ekv.npy")).astype(np.float32)
    else:
        c = merge_labels(path(args, "labels"), args.kind, n)
    assert c.shape == (n, T1 - 1, M), (c.shape, h.shape)
    X, problem_ids = feature_rows(h, args.device)
    y = freezing_target(c, args.floor).reshape(-1)
    trainer = PredictorTrainer(2 * D, device=args.device)
    net, cv = trainer.fit(X, y, problem_ids)
    scores = trainer.predict(net, X, torch.arange(len(y), device=args.device)).reshape(n, T1 - 1, M).cpu().numpy()
    grid = selector_for(args.kind, args.n_grid).grid(scores)
    net.save(policy_path(args), kind=args.kind, model=args.model, grid=grid, cv=cv)
    print(json.dumps({"kind": args.kind, **cv, "grid": [round(t, 4) for t in grid]}))


def run_thresholds(args, runner, policy, taus, with_dense):
    qs, golds = load_split("valid", args.data_dir, args.limit)
    policies = {"dense": None} if with_dense else {}
    policies.update({tau_name(t): policy.with_threshold(t) for t in taus})
    res = run_policies(runner, qs, golds, policies, args.eval_bs)
    runs = [{"tau": t, **summary(res[tau_name(t)]), **res[tau_name(t)]} for t in taus]
    return (res["dense"] if with_dense else None), runs


def sweep(args):
    runner = get_runner(args)
    policy = FreezingPolicy.load(policy_path(args), float("inf"), args.device)
    dense, runs = run_thresholds(args, runner, policy, policy.predictor.meta["grid"], with_dense=True)
    d = {"kind": args.kind, "model": args.model, "R": runner.R, "n": len(dense["ok"]),
         "dense": {**summary(dense), **dense}, "runs": runs}
    save_json(d, path(args, f"sweep_{args.kind}.json"))
    print(f"dense {100 * d['dense']['acc']:.2f}%; " + "  ".join(
        f"{r['tau']:.3f}: {100 * r['acc']:.2f}% @ {r['loops']:.2f}" for r in runs))


def choose(d, selector):
    results = [{"tau": r["tau"], "acc": r["acc"], "cost": r["loops"]} for r in d["runs"]]
    most_conservative_cost = max(results, key=lambda r: r["tau"])["cost"]
    ch = selector.select(results, d["dense"]["acc"])
    side = selector.needs_extension(results, ch)
    if side == "hi" and most_conservative_cost >= d["R"] - MIN_LOOPS_SAVED_TO_EXTEND_HI:
        side = None
    return {"eta": ch["eta"], "tau": ch["tau"], "acc": ch["acc"], "loops": ch["cost"], "fallback": ch["fallback"],
            "extend": side}


def selection_path(args):
    return args.selection or path(args, f"select_{args.kind}.json")


def select_thresholds(args):
    f = path(args, f"sweep_{args.kind}.json")
    d = load_json(f)
    selector = ThresholdSelector(n=GRID_SIZE[args.kind], shares=GRID_SHARES[args.kind], eta=args.eta)
    runner = policy = None
    for rnd in range(args.max_rounds + 1):
        choice = choose(d, selector)
        if not args.extend or not choice["extend"] or rnd == args.max_rounds:
            break
        if runner is None:
            runner = get_runner(args)
            policy = FreezingPolicy.load(policy_path(args), float("inf"), args.device)
        taus = [r["tau"] for r in d["runs"]]
        new = [t for t in selector.extend(taus, choice["extend"]) if t not in taus]
        print(f"extending the grid ({choice['extend']}): {[round(t, 4) for t in new]}", flush=True)
        d["runs"] += run_thresholds(args, runner, policy, new, with_dense=False)[1]
        save_json(d, f)
    print(f"dense valid {100 * d['dense']['acc']:.2f}% @ {d['dense']['loops']:.2f} loops")
    for r in sorted(d["runs"], key=lambda r: -r["tau"]):
        mark = "  <- selected" if r["tau"] == choice["tau"] else ""
        print(f"  tau {r['tau']:8.4f}  {100 * r['acc']:6.2f}% @ {r['loops']:.2f}{mark}")
    print(f"eta {choice['eta']:g}: tau {choice['tau']:.4f}, "
          f"valid {100 * choice['acc']:.2f}% @ {choice['loops']:.2f} loops"
          + (" [fallback: most accurate]" if choice["fallback"] else "")
          + (f" [at the grid edge: run select --extend ({choice['extend']})]" if choice["extend"] and not args.extend
             else ""))
    save_json({"kind": args.kind, "model": args.model, "dense_acc": d["dense"]["acc"], "choice": choice},
              selection_path(args), indent=1)


def resolve_tau(args):
    if args.tau is not None:
        return args.tau, f"tau{args.tau:g}"
    sel = load_json(selection_path(args))
    assert sel["kind"] == args.kind, f"{selection_path(args)} selects thresholds for {sel['kind']}, not {args.kind}"
    return sel["choice"]["tau"], f"eta{sel['choice']['eta']:g}"


def evaluate(args):
    runner = get_runner(args)
    qs, golds = load_split(args.split, args.data_dir, args.limit)
    policies = {"dense": None}
    if args.kind:
        tau, label = resolve_tau(args)
        policies["swiftloop"] = FreezingPolicy.load(policy_path(args), tau, args.device)
    res = run_policies(runner, qs, golds, policies, args.eval_bs)
    out = {"split": args.split, "model": args.model, "n": len(qs), "dense": summary(res["dense"])}
    if args.kind:
        out["swiftloop"] = {"kind": args.kind, "tau": tau, "tau_source": label, **summary(res["swiftloop"])}
    out["per_problem"] = res
    save_json(out, path(args, f"eval_{args.split}_{f'{args.kind}_{label}' if args.kind else 'dense'}.json"))
    print(f"{args.split}: dense {100 * out['dense']['acc']:.2f}% @ {out['dense']['loops']:.2f} loops")
    if args.kind:
        p = out["swiftloop"]
        print(f"  swiftloop ({args.kind}, tau {tau:.4f} from {label}): {100 * p['acc']:.2f}% @ {p['loops']:.2f} loops")


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", required=True, choices=list(MODELS))
    common.add_argument("--ckpt", default=None)
    common.add_argument("--base", default=None)
    common.add_argument("--out", default=None)
    common.add_argument("--data_dir", default="data")
    common.add_argument("--device", default="cuda")
    common.add_argument("--eval_bs", type=int, default=16)
    common.add_argument("--limit", type=int, default=0)
    ap = argparse.ArgumentParser(prog="python -m swiftloop.lotus.main")
    sub = ap.add_subparsers(dest="phase", required=True)
    sub.add_parser("dump", parents=[common])
    p = sub.add_parser("labels", parents=[common])
    p.add_argument("--kind", required=True, choices=["ig", "exact"])
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=0)
    p.add_argument("--ig_nodes", type=int, default=4)
    p.add_argument("--ig_bs", type=int, default=4)
    p.add_argument("--chunk", type=int, default=50)
    p = sub.add_parser("fit", parents=[common])
    p.add_argument("--kind", required=True, choices=list(GRID_SIZE))
    p.add_argument("--n_grid", type=int, default=0)
    p.add_argument("--floor", type=float, default=1e-3)
    p = sub.add_parser("sweep", parents=[common])
    p.add_argument("--kind", required=True, choices=list(GRID_SIZE))
    p = sub.add_parser("select", parents=[common])
    p.add_argument("--kind", required=True, choices=list(GRID_SIZE))
    p.add_argument("--eta", type=float, default=DEFAULT_ETA)
    p.add_argument("--selection", default=None)
    p.add_argument("--extend", action="store_true")
    p.add_argument("--max_rounds", type=int, default=3)
    p = sub.add_parser("eval", parents=[common])
    p.add_argument("--split", required=True, choices=list(SPLITS))
    p.add_argument("--kind", default="", choices=["", *GRID_SIZE])
    p.add_argument("--tau", type=float, default=None)
    p.add_argument("--selection", default=None)
    args = ap.parse_args()
    args.device = torch.device(args.device)
    args.out = args.out or os.path.join("runs", args.model)
    os.makedirs(args.out, exist_ok=True)
    phases = {"dump": dump, "labels": labels, "fit": fit, "sweep": sweep, "select": select_thresholds, "eval": evaluate}
    phases[args.phase](args)


if __name__ == "__main__":
    main()
