from dataclasses import dataclass

import numpy as np

FEWSHOT_SEED = 1234


@dataclass(frozen=True)
class TaskSpec:
    shots: int
    metric: str
    label_docs: int
    selection_docs: int | None


TASKS = {
    "winogrande": TaskSpec(5, "acc", 600, 600),
    "arc_challenge": TaskSpec(25, "acc_norm", 400, None),
    "hellaswag": TaskSpec(10, "acc_norm", 400, 600),
}


def training_docs_with_requests(name, n=None, seed=0):
    from lm_eval.tasks import TaskManager, get_task_dict
    spec = TASKS[name]
    task = get_task_dict([name], TaskManager())[name]
    cfg = task.config
    task.set_config(key="num_fewshot", value=spec.shots)
    task.set_fewshot_seed(seed=FEWSHOT_SEED)
    split = cfg.training_split
    task.dataset[split] = task.dataset[split].shuffle(seed=seed)
    cfg.test_split, cfg.fewshot_split = split, split
    task.build_all_requests(limit=n, rank=0, world_size=1)
    requests = {}
    for inst in task.instances:
        requests.setdefault(inst.doc_id, {"doc": inst.doc, "req": {}})["req"][inst.idx] = inst.args
    docs = []
    for doc_id in sorted(requests):
        d = requests[doc_id]["doc"]
        choices = task.doc_to_choice(d)
        gold = task.doc_to_text(d) if task.multiple_input else task.doc_to_target(d)
        if isinstance(gold, str):
            gold = int(gold) if gold.strip().isdigit() else choices.index(gold)
        weights = [1.0 / len(c) for c in choices] if spec.metric == "acc_norm" else [1.0] * len(choices)
        docs.append({"doc_id": doc_id, "req": [requests[doc_id]["req"][i] for i in range(len(choices))],
                     "gold": int(gold), "w": weights})
    return docs


def label_docs(name, seed=0):
    return training_docs_with_requests(name, TASKS[name].label_docs, seed)


def selection_docs(name, seed=0):
    spec = TASKS[name]
    n = None if spec.selection_docs is None else spec.label_docs + spec.selection_docs
    return training_docs_with_requests(name, n, seed)[spec.label_docs:]


def encode_pair(tok, context, continuation):
    n_spaces = len(context) - len(context.rstrip())
    if n_spaces > 0:
        continuation, context = context[-n_spaces:] + continuation, context[:-n_spaces]
    whole = tok(context + continuation, add_special_tokens=False).input_ids
    context_ids = tok(context, add_special_tokens=False).input_ids
    if not context_ids:
        context_ids = [tok.eos_token_id]
        whole = context_ids + tok(continuation, add_special_tokens=False).input_ids
    return context_ids, whole[len(context_ids):]


def per_doc_correct(docs, loglik):
    correct, k = [], 0
    for d in docs:
        n = len(d["req"])
        correct.append(int(np.argmax([loglik[k + j][0] * d["w"][j] for j in range(n)])) == d["gold"])
        k += n
    return np.array(correct)
