import argparse
import json
import os
from types import SimpleNamespace

import numpy as np
import torch

from swiftloop.policy import DEFAULT_ETA, FreezingPolicy, PredictorTrainer, ThresholdSelector, features, freezing_target

from . import huginn, ouro
from swiftloop.engine import StepwisePolicy
from .labels import exact_labels, ig_labels, load_impact_labels, load_label_rows, reusability_labels, row_weights
from .lm import make_lm
from .tasks import FEWSHOT_SEED, TASKS, label_docs, per_doc_correct, selection_docs

BACKENDS = {"ouro": ouro, "huginn": huginn}
KINDS = ("reus", "ig", "exact")
GRID_SIZE = 12
GRID_SPAN_SHARES = (0.3, 0.5, 0.7, 0.8, 0.85, 0.9, 0.95)
FIT_EPOCHS = 4
MIN_SAVING_FOR_CONSERVATIVE_EXTENSION = 1 / 32


def path(args, name):
    return os.path.join(args.out, name)


def save_json(obj, f, indent=None):
    with open(f, "w") as fh:
        json.dump(obj, fh, indent=indent)


def load_json(f):
    with open(f) as fh:
        return json.load(fh)


def predictor_path(args):
    return path(args, f"predictor_{args.kind}.pt")


def get_model(args, tf32=False):
    backend = BACKENDS[args.model]
    model, tok = backend.load(args.model_path or backend.SPEC.model_id, args.device, tf32=tf32)
    return backend, model, tok, backend.Engine(model)


def labels(args):
    spec = BACKENDS[args.model].SPEC
    docs = label_docs(args.task, args.seed)
    n = min(spec.label_docs(args.kind, args.task) or len(docs), args.limit or len(docs), len(docs))
    start, end = args.start, min(args.end or n, n)
    backend, model, tok, eng = get_model(args, tf32=args.kind == "exact")
    label_dir = path(args, "labels")
    os.makedirs(label_dir, exist_ok=True)
    if args.kind == "reus":
        out = reusability_labels(backend, model, tok, eng, docs, start, end, args.seed)
    elif args.kind == "ig":
        out = ig_labels(backend, model, tok, eng, docs, load_label_rows(label_dir), start, end, args.ig_bs)
    else:
        out = exact_labels(backend, model, tok, eng, docs, load_label_rows(label_dir), start, end,
                           spec.exact_rows_tail_random_nonshared[args.task], args.ex_bs, args.seed)
    f = os.path.join(label_dir, f"{args.kind}_{start}_{end}.npz")
    np.savez(f, start=start, end=end, **out)
    print(f"wrote {f}: {len(out['doc'] if args.kind == 'reus' else out['row'])} rows", flush=True)


def stored_state_features(states, rows, steps, device):
    row_of = torch.as_tensor(rows, device=device).repeat_interleave(len(steps))
    step_of = torch.as_tensor(steps, device=device).repeat(len(rows))

    def X(idx):
        r, s = row_of[idx], step_of[idx]
        h = states[r, s].float()
        h_prev = torch.where((s > 0)[:, None], states[r, (s - 1).clamp(min=0)].float(), torch.zeros_like(h))
        return features(h, h_prev)
    return X


def fit(args):
    spec = BACKENDS[args.model].SPEC
    dev = torch.device(args.device)
    base = load_label_rows(path(args, "labels"), with_states=True)
    steps = np.array(spec.label_steps(args.kind))
    weights = row_weights(base, spec, args.kind)
    if args.kind == "reus":
        rows, measure, fit_weights = np.arange(len(base["doc"])), base["kvd"][:, steps], weights
    else:
        impact = load_impact_labels(path(args, "labels"), args.kind)
        rows, measure = impact["row"], impact["label"]
        fit_weights = weights[rows] * impact.get("subsample_weight", 1.0)
    states = torch.from_numpy(base.pop("h")).to(dev)
    eps = spec.target_eps.get((args.kind, args.task), 1e-3) if args.floor is None else args.floor
    trainer = PredictorTrainer(2 * states.shape[-1], hidden_options=(0, 256) if args.kind == "reus" else (256,),
                               epochs=FIT_EPOCHS, select_epochs=False, device=dev)
    net, cv = trainer.fit(stored_state_features(states, rows, steps, dev), freezing_target(measure, eps).reshape(-1),
                          np.repeat(base["doc"][rows], len(steps)), weights=np.repeat(fit_weights, len(steps)))
    all_rows, decision_steps = np.arange(len(base["doc"])), np.arange(spec.min_freeze_step, spec.steps - 1)
    scores = trainer.predict(net, stored_state_features(states, all_rows, decision_steps, dev),
                             torch.arange(len(all_rows) * len(decision_steps), device=dev))
    grid = ThresholdSelector(n=args.n_grid, shares=GRID_SPAN_SHARES).grid(
        scores.reshape(len(all_rows), len(decision_steps), 1).cpu().numpy(), weights=weights)
    net.save(predictor_path(args), kind=args.kind, model=args.model, task=args.task,
             label_steps=steps.tolist(), grid=grid, cv=cv)
    print(json.dumps({"kind": args.kind, "rows": len(rows), **cv, "grid": [round(t, 4) for t in grid]}))


def run_docs(args, backend, model, tok, eng, docs, policy):
    requests = [SimpleNamespace(args=r) for d in docs for r in d["req"]]
    eng.step_counts = []
    lm = make_lm(args.model, model, tok, eng, args.task, args.batch_size, policy)
    correct = per_doc_correct(docs, lm.loglikelihood(requests))
    return {"acc": float(correct.mean()), "steps": eng.steps_per_counted_position(), "ok": correct.tolist()}


def run_thresholds(args, selection, freezing_policy, taus):
    backend, model, tok, eng, docs = selection
    runs = []
    for tau in taus:
        policy = StepwisePolicy(freezing_policy.with_threshold(tau), backend.SPEC.min_freeze_step)
        runs.append({"tau": float(tau), **run_docs(args, backend, model, tok, eng, docs, policy)})
        print(f"  tau {tau:8.4f}  {100 * runs[-1]['acc']:6.2f}% @ {runs[-1]['steps']:.2f} steps", flush=True)
    return runs


def load_selection(args):
    backend, model, tok, eng = get_model(args)
    docs = selection_docs(args.task, args.seed)
    return backend, model, tok, eng, docs[:args.limit or len(docs)]


def sweep(args):
    selection = load_selection(args)
    freezing_policy = FreezingPolicy.load(predictor_path(args), float("inf"), args.device)
    dense = run_docs(args, *selection, None)
    print(f"dense {100 * dense['acc']:.2f}% @ {dense['steps']:.2f} steps", flush=True)
    runs = run_thresholds(args, selection, freezing_policy, freezing_policy.predictor.meta["grid"])
    save_json({"kind": args.kind, "model": args.model, "task": args.task, "R": selection[0].SPEC.steps,
               "n": len(selection[4]), "dense": dense, "runs": runs}, path(args, f"sweep_{args.kind}.json"))


def choose(sweep_result, selector):
    results = [{"tau": r["tau"], "acc": r["acc"], "cost": r["steps"]} for r in sweep_result["runs"]]
    conservative_cost = max(results, key=lambda r: r["tau"])["cost"]
    saves_at_conservative_end = conservative_cost < sweep_result["R"] * (1 - MIN_SAVING_FOR_CONSERVATIVE_EXTENSION)
    choice = selector.select(results, sweep_result["dense"]["acc"])
    side = selector.needs_extension(results, choice)
    if side == "hi" and not saves_at_conservative_end:
        side = None
    return {"eta": choice["eta"], "tau": choice["tau"], "acc": choice["acc"], "steps": choice["cost"],
            "fallback": choice["fallback"], "extend": side}


def selection_path(args):
    return args.selection or path(args, f"select_{args.kind}.json")


def select_threshold(args):
    f = path(args, f"sweep_{args.kind}.json")
    sweep_result = load_json(f)
    selector = ThresholdSelector(eta=args.eta)
    selection = freezing_policy = None
    for rnd in range(args.max_rounds + 1):
        choice = choose(sweep_result, selector)
        if not args.extend or not choice["extend"] or rnd == args.max_rounds:
            break
        if selection is None:
            selection = load_selection(args)
            freezing_policy = FreezingPolicy.load(predictor_path(args), float("inf"), args.device)
        taus = [r["tau"] for r in sweep_result["runs"]]
        new = [t for t in selector.extend(taus, choice["extend"]) if t not in taus]
        print(f"extending the grid ({choice['extend']}): {[round(t, 4) for t in new]}", flush=True)
        sweep_result["runs"] += run_thresholds(args, selection, freezing_policy, new)
        save_json(sweep_result, f)
    print(f"dense {100 * sweep_result['dense']['acc']:.2f}% @ {sweep_result['dense']['steps']:.2f} steps")
    for r in sorted(sweep_result["runs"], key=lambda r: -r["tau"]):
        mark = "  <- selected" if r["tau"] == choice["tau"] else ""
        print(f"  tau {r['tau']:8.4f}  {100 * r['acc']:6.2f}% @ {r['steps']:.2f}{mark}")
    print(f"eta {choice['eta']:g}: tau {choice['tau']:.4f}, {100 * choice['acc']:.2f}% @ {choice['steps']:.2f} steps"
          + (" [fallback: most accurate]" if choice["fallback"] else "")
          + (f" [at the grid edge: run select --extend ({choice['extend']})]" if choice["extend"] and not args.extend
             else ""))
    save_json({"kind": args.kind, "model": args.model, "task": args.task, "dense_acc": sweep_result["dense"]["acc"],
               "choice": choice}, selection_path(args), indent=1)


def lm_eval_run(args, model, tok, eng, policy):
    import lm_eval
    eng.step_counts = []
    lm = make_lm(args.model, model, tok, eng, args.task, args.batch_size, policy)
    r = lm_eval.simple_evaluate(model=lm, tasks=[args.task], num_fewshot=TASKS[args.task].shots,
                                limit=args.limit or None, log_samples=True, random_seed=0, numpy_random_seed=1234,
                                torch_random_seed=1234, fewshot_random_seed=FEWSHOT_SEED)
    metric = TASKS[args.task].metric
    samples = sorted(r["samples"][args.task], key=lambda s: s["doc_id"])
    return {"acc": float(r["results"][args.task][f"{metric},none"]), "steps": eng.steps_per_counted_position(),
            "ok": [bool(s[metric]) for s in samples]}


def resolve_tau(args):
    if args.tau is not None:
        return args.tau, f"tau{args.tau:g}"
    selection = load_json(selection_path(args))
    assert selection["kind"] == args.kind, f"{selection_path(args)} selects a threshold for {selection['kind']}"
    return selection["choice"]["tau"], f"eta{selection['choice']['eta']:g}"


def evaluate(args):
    backend, model, tok, eng = get_model(args)
    suffix = f"_limit{args.limit}" if args.limit else ""
    out = {"model": args.model, "task": args.task, "kind": args.kind or None, "R": backend.SPEC.steps}
    if args.kind:
        tau, label = resolve_tau(args)
        freezing_policy = FreezingPolicy.load(predictor_path(args), tau, args.device)
        out.update(tau=tau, tau_source=label)
        out["result"] = lm_eval_run(args, model, tok, eng,
                                    StepwisePolicy(freezing_policy, backend.SPEC.min_freeze_step))
        name = f"eval_{args.kind}_{label}{suffix}"
    else:
        out["result"] = lm_eval_run(args, model, tok, eng, None)
        name = f"eval_dense{suffix}"
    save_json(out, path(args, name + ".json"))
    dense_file = path(args, f"eval_dense{suffix}.json")
    dense = load_json(dense_file)["result"] if args.kind and os.path.exists(dense_file) else None
    r = out["result"]
    description = f"{args.kind}, tau {out['tau']:.4f} from {out['tau_source']}" if args.kind else "dense"
    delta = f" ({100 * (r['acc'] - dense['acc']):+.2f} vs dense)" if dense else ""
    print(f"{args.task} {description}: {100 * r['acc']:.2f}%{delta} @ {r['steps']:.2f} steps per context token")


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", required=True, choices=list(BACKENDS))
    common.add_argument("--task", required=True, choices=list(TASKS))
    common.add_argument("--model_path", default=None)
    common.add_argument("--out", default=None)
    common.add_argument("--device", default="cuda")
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--batch_size", type=int, default=0)
    common.add_argument("--limit", type=int, default=0)
    ap = argparse.ArgumentParser(prog="python -m swiftloop.prefill.main")
    sub = ap.add_subparsers(dest="phase", required=True)
    p = sub.add_parser("labels", parents=[common])
    p.add_argument("--kind", required=True, choices=KINDS)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=0)
    p.add_argument("--ig_bs", type=int, default=1)
    p.add_argument("--ex_bs", type=int, default=8)
    p = sub.add_parser("fit", parents=[common])
    p.add_argument("--kind", required=True, choices=KINDS)
    p.add_argument("--n_grid", type=int, default=GRID_SIZE)
    p.add_argument("--floor", type=float, default=None)
    p = sub.add_parser("sweep", parents=[common])
    p.add_argument("--kind", required=True, choices=KINDS)
    p = sub.add_parser("select", parents=[common])
    p.add_argument("--kind", required=True, choices=KINDS)
    p.add_argument("--eta", type=float, default=DEFAULT_ETA)
    p.add_argument("--selection", default=None)
    p.add_argument("--extend", action="store_true")
    p.add_argument("--max_rounds", type=int, default=3)
    p = sub.add_parser("eval", parents=[common])
    p.add_argument("--kind", default="", choices=["", *KINDS])
    p.add_argument("--tau", type=float, default=None)
    p.add_argument("--selection", default=None)
    args = ap.parse_args()
    args.batch_size = args.batch_size or BACKENDS[args.model].SPEC.batch_size[args.task]
    args.out = args.out or os.path.join("runs", args.model, args.task)
    os.makedirs(args.out, exist_ok=True)
    phases = {"labels": labels, "fit": fit, "sweep": sweep, "select": select_threshold, "eval": evaluate}
    phases[args.phase](args)


if __name__ == "__main__":
    main()
