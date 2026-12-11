import json
import os

SPLITS = {
    "valid": "gsm_valid.json",
    "test": "gsm_test.json",
    "gsmhard": "ood_gsmhard.json",
    "svamp": "ood_svamp.json",
    "multiarith": "ood_multiarith.json",
}


def load_split(split, data_dir="data", limit=0):
    with open(os.path.join(data_dir, SPLITS[split])) as f:
        items = json.load(f)
    if limit:
        items = items[:limit]
    return [x["question"] for x in items], [str(x["answer"]) for x in items]
