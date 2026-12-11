import glob
import os
import time

import numpy as np
import torch

from swiftloop.engine import SingleFreeze
from .tasks import encode_pair

SEQ_A, SEQ_B, SEQ_SHARED = 0, 1, 2
GROUP_SHARED_RANDOM, GROUP_SHARED_TAIL, GROUP_NONSHARED = 0, 1, 2


def choice_sequences(tok, doc):
    out = []
    for request in doc["req"]:
        context_ids, cont = encode_pair(tok, *request)
        out.append(((context_ids + cont)[:-1], cont, len(context_ids)))
    return out


def shared_prefix_len(x, y):
    n = 0
    while n < min(len(x), len(y)) and x[n] == y[n]:
        n += 1
    return n


def sample_label_rows(n_shared, n_context_a, n_context_b, n_tail, n_random, rng):
    rest = np.arange(max(0, n_shared - n_tail))
    picked = np.sort(rng.choice(rest, size=min(n_random, len(rest)), replace=False)) if len(rest) else []
    positions_per_pick = len(rest) / max(len(picked), 1)
    rows = [(SEQ_SHARED, int(i), GROUP_SHARED_RANDOM, positions_per_pick) for i in picked]
    rows += [(SEQ_SHARED, i, GROUP_SHARED_TAIL, 1.0) for i in range(len(rest), n_shared)]
    rows += [(SEQ_A, i, GROUP_NONSHARED, 1.0) for i in range(n_shared, n_context_a - 1)]
    return rows + [(SEQ_B, i, GROUP_NONSHARED, 1.0) for i in range(n_shared, n_context_b - 1)]


def kv_deviation(entries):
    R, G = len(entries), len(entries[0])
    T = entries[0][0].shape[0]
    relative_change = torch.zeros(R - 1, R, T, device=entries[0][0].device)
    for g in range(G):
        x = torch.stack([entries[t][g].float() for t in range(R)])
        norm = x.norm(dim=-1).clamp(min=1e-6)
        for t in range(R - 1):
            relative_change[t, t + 1:] += (x[t][None] - x[t + 1:]).norm(dim=-1) / norm[t + 1:]
    return (relative_change / G).max(1).values


def integrated_gradient_change(backend, model, eng, ids, cont, coef, steps, alphas, batch):
    T = len(ids)
    out = torch.zeros(len(steps), T, device=model.device)
    for k, t in enumerate(steps):
        for a0 in range(0, len(alphas), batch):
            alpha = torch.tensor(alphas[a0:a0 + batch], device=model.device)[:, None].repeat(1, T)
            out[k] += backend.path_scores(model, eng, ids, cont, coef, t, alpha)[1].float().sum(0)
    return out / len(alphas)


def _progress(name, j, start, end, t0):
    if (j + 1 - start) % 10 == 0 or j + 1 == end:
        print(f"{name} {j + 1 - start}/{end - start}  {time.time() - t0:.0f}s", flush=True)


@torch.no_grad()
def reusability_labels(backend, model, tok, eng, docs, start, end, seed):
    spec = backend.SPEC
    rows = {k: [] for k in ("h", "kvd", "doc", "seq", "pos", "group", "w")}
    per_doc = {k: [] for k in ("doc", "a", "b", "shared", "choices")}
    t0 = time.time()
    for j in range(start, end):
        d = docs[j]
        seqs = choice_sequences(tok, d)
        scores = [float(backend.score(model, eng, ids, cont, d["w"][k])[0]) for k, (ids, cont, _) in enumerate(seqs)]
        a, b = sorted(range(len(scores)), key=lambda k: -scores[k])[:2]
        n_shared = min(shared_prefix_len(seqs[a][0], seqs[b][0]), seqs[a][2] - 1, seqs[b][2] - 1)
        rng = np.random.default_rng([seed, j])
        selected = sample_label_rows(n_shared, seqs[a][2], seqs[b][2], spec.shared_tail_rows,
                                     spec.shared_random_rows, rng)
        for seq, choice in ((SEQ_A, a), (SEQ_B, b)):
            own = [r for r in selected if r[0] == seq or (seq == SEQ_A and r[0] == SEQ_SHARED)]
            if not own:
                continue
            ids, cont, _ = seqs[choice]
            backend.score(model, eng, ids, cont, d["w"][choice], record="kv")
            capture, eng.capture = eng.capture, None
            kvd = kv_deviation([backend.kv_entries(capture, t) for t in range(spec.steps)])
            h = torch.stack([capture["h"][t][0] for t in range(spec.steps - 1)], 1)
            positions = torch.tensor([r[1] for r in own], device=h.device)
            rows["h"].append(h[positions].half().cpu().numpy())
            rows["kvd"].append(kvd[:, positions].T.float().cpu().numpy())
            for key, values in zip(("seq", "pos", "group", "w"), zip(*own)):
                rows[key] += values
            rows["doc"] += [j] * len(own)
            del capture, kvd, h
        for key, value in (("doc", j), ("a", a), ("b", b), ("shared", n_shared), ("choices", len(seqs))):
            per_doc[key].append(value)
        _progress("reus labels", j, start, end, t0)
    out = {"h": np.concatenate(rows["h"]), "kvd": np.concatenate(rows["kvd"])}
    out.update({k: np.array(rows[k]) for k in ("doc", "seq", "pos", "group", "w")})
    out.update({f"doc_{k}": np.array(v) for k, v in per_doc.items()})
    return out


def _top_pair(base, j):
    k = int(np.nonzero(base["doc_doc"] == j)[0][0])
    return int(base["doc_a"][k]), int(base["doc_b"][k])


def _margin_change(change_a, change_b, seq, key):
    if seq == SEQ_SHARED:
        return change_a[key] + change_b[key]
    return (change_a if seq == SEQ_A else change_b)[key]


def ig_labels(backend, model, tok, eng, docs, base, start, end, batch):
    spec = backend.SPEC
    out_rows, out_labels = [], []
    t0 = time.time()
    for j in range(start, end):
        rows = np.nonzero(base["doc"] == j)[0]
        if not len(rows):
            continue
        d, (a, b) = docs[j], _top_pair(base, j)
        seqs = choice_sequences(tok, d)
        change = [integrated_gradient_change(backend, model, eng, seqs[c][0], seqs[c][1], sign * d["w"][c],
                                             spec.ig_label_steps, spec.ig_alphas, batch).T.cpu().numpy()
                  for c, sign in ((a, 1.0), (b, -1.0))]
        for r in rows:
            out_rows.append(int(r))
            out_labels.append(_margin_change(change[0], change[1], int(base["seq"][r]), int(base["pos"][r])))
        _progress("ig labels", j, start, end, t0)
    return {"row": np.array(out_rows), "label": np.array(out_labels, dtype=np.float32)}


@torch.no_grad()
def counterfactual_changes(backend, model, eng, ids, cont, coef, step_position_pairs, batch):
    out = {}
    for k0 in range(0, len(step_position_pairs), batch - 1):
        chunk = [(-1, 0)] + step_position_pairs[k0:k0 + batch - 1]
        policy = SingleFreeze([p[0] for p in chunk], [p[1] for p in chunk], model.device)
        scores = backend.score(model, eng, ids, cont, coef, n_rows=len(chunk), policy=policy)
        for r, pair in enumerate(chunk[1:], 1):
            out[pair] = float(scores[r] - scores[0])
    eng.capture = None
    return out


def exact_labels(backend, model, tok, eng, docs, base, start, end, rows_tail_random_nonshared, batch, seed):
    spec = backend.SPEC
    n_tail, n_random, n_nonshared = rows_tail_random_nonshared
    out_rows, out_labels, out_scale = [], [], []
    t0 = time.time()
    for j in range(start, end):
        rows = np.nonzero(base["doc"] == j)[0]
        if not len(rows):
            continue
        d, (a, b) = docs[j], _top_pair(base, j)
        seqs = choice_sequences(tok, d)
        rng = np.random.default_rng([seed, j])
        picked, scale = [], {}
        for group, k in ((GROUP_SHARED_RANDOM, n_random), (GROUP_SHARED_TAIL, n_tail), (GROUP_NONSHARED, n_nonshared)):
            candidates = rows[base["group"][rows] == group]
            n = len(candidates) if k is None else min(k, len(candidates))
            if n:
                chosen = [int(candidates[i]) for i in sorted(rng.choice(len(candidates), size=n, replace=False))]
                picked += chosen
                scale.update({r: len(candidates) / n for r in chosen})
        pairs = {SEQ_A: set(), SEQ_B: set()}
        for r in picked:
            seq, i = int(base["seq"][r]), int(base["pos"][r])
            for target_seq in ((SEQ_A, SEQ_B) if seq == SEQ_SHARED else (seq,)):
                pairs[target_seq].update((t, i) for t in spec.exact_label_steps)
        change = [counterfactual_changes(backend, model, eng, seqs[c][0], seqs[c][1], sign * d["w"][c],
                                         sorted(pairs[seq]), batch) if pairs[seq] else {}
                  for seq, c, sign in ((SEQ_A, a, 1.0), (SEQ_B, b, -1.0))]
        for r in picked:
            seq, i = int(base["seq"][r]), int(base["pos"][r])
            out_rows.append(r)
            out_scale.append(scale[r])
            out_labels.append([_margin_change(change[0], change[1], seq, (t, i)) for t in spec.exact_label_steps])
        _progress("exact labels", j, start, end, t0)
    return {"row": np.array(out_rows), "label": np.array(out_labels, dtype=np.float32),
            "subsample_weight": np.array(out_scale)}


def shard_files(label_dir, kind):
    files = sorted(glob.glob(os.path.join(label_dir, f"{kind}_*_*.npz")), key=lambda f: int(f.split("_")[-2]))
    assert files, f"no {kind} labels in {label_dir}"
    return files


def load_label_rows(label_dir, with_states=False):
    parts = [np.load(f) for f in shard_files(label_dir, "reus")]
    ranges = [(int(p["start"]), int(p["end"])) for p in parts]
    assert ranges[0][0] == 0 and all(x[1] == y[0] for x, y in zip(ranges, ranges[1:])), ranges
    keys = ["kvd", "doc", "seq", "pos", "group", "w", "doc_doc", "doc_a", "doc_b", "doc_shared", "doc_choices"]
    out = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    if with_states:
        n = len(out["doc"])
        states, k = None, 0
        for p in parts:
            x = p["h"]
            if states is None:
                states = np.empty((n,) + x.shape[1:], dtype=x.dtype)
            states[k:k + len(x)] = x
            k += len(x)
        out["h"] = states
    return out


def row_weights(base, spec, kind):
    w = base["w"].astype(np.float64)
    if kind == "reus" and spec.reus_shared_rows_weighted_by_choices:
        choices = dict(zip(base["doc_doc"].tolist(), base["doc_choices"].tolist()))
        n_choices = np.array([choices[j] for j in base["doc"].tolist()], dtype=np.float64)
        w = np.where(base["seq"] == SEQ_SHARED, w * n_choices, w)
    return w


def load_impact_labels(label_dir, kind):
    parts = [np.load(f) for f in shard_files(label_dir, kind)]
    keys = [k for k in parts[0].files if k not in ("start", "end")]
    out = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    assert len(np.unique(out["row"])) == len(out["row"]), f"overlapping {kind} shards"
    return out
