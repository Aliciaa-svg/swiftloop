import argparse
import json
import os
from urllib.request import urlopen

from .data import SPLITS

ICOT = ("https://raw.githubusercontent.com/da03/Internalize_CoT_Step_by_Step/"
        "e06a32ee5e4cd117171daeb4755d2a97ece62761/data/gsm8k/{}.txt")


def gsm8k(split):
    lines = urlopen(ICOT.format(split)).read().decode("utf-8").splitlines()
    return [{"question": d.split("||")[0], "steps": d.split("||")[1].split("##")[0].strip().split(" "),
             "answer": d.split("##")[-1].strip()} for d in lines]


def _answer(a):
    a = str(a).strip().replace(",", "")
    return a[:-2] if a.endswith(".0") else a


def ood(name):
    from datasets import concatenate_datasets, load_dataset
    if name == "gsmhard":
        rows = [(x["input"], x["target"]) for x in load_dataset("reasoning-machines/gsm-hard", split="train")]
    elif name == "multiarith":
        rows = [(x["question"], x["final_ans"]) for x in load_dataset("ChilleD/MultiArith", split="test")]
    else:
        ds = load_dataset("ChilleD/SVAMP")
        rows = [(x["question_concat"], x["Answer"]) for x in concatenate_datasets([ds["train"], ds["test"]])]
    return [{"question": q.strip(), "answer": _answer(a), "steps": []} for q, a in rows]


def main():
    ap = argparse.ArgumentParser(description="Write the evaluation splits as JSON lists of {question, answer}.")
    ap.add_argument("--out", default="data")
    ap.add_argument("--splits", default=",".join(SPLITS))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for s in args.splits.split(","):
        items = gsm8k(s) if s in ("valid", "test") else ood(s)
        path = os.path.join(args.out, SPLITS[s])
        with open(path, "w") as f:
            json.dump(items, f)
        print(f"{path}: {len(items)} problems")


if __name__ == "__main__":
    main()
