"""Download PubMedQA (labeled subset) and create the fixed dev/test splits.

Usage:  python scripts/download_data.py

Outputs
  data/raw/pqa_labeled.jsonl   (gitignored; never redistributed)
  data/splits/dev_ids.json     (committed)  200 questions
  data/splits/test_ids.json    (committed)  400 questions, used ONCE per final configuration
  data/splits/reserve_ids.json (committed)  400 questions, unused (spare / few-shot examples)

The split is stratified on the expert label (yes/no/maybe) and fixed by SPLIT_SEED.
"""
import json
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from sklearn.model_selection import train_test_split

SPLIT_SEED = 42
N_TEST, N_DEV = 400, 200

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
SPLITS = ROOT / "data" / "splits"
RAW.mkdir(parents=True, exist_ok=True)
SPLITS.mkdir(parents=True, exist_ok=True)

ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
print("Rows:", len(ds), "| Columns:", ds.column_names)

rows = []
for ex in ds:
    rows.append({
        "id": str(ex["pubid"]),
        "question": ex["question"],
        "contexts": ex["context"]["contexts"],  # list of abstract passages
        "long_answer": ex["long_answer"],
        "label": ex["final_decision"],           # yes / no / maybe
    })

with open(RAW / "pqa_labeled.jsonl", "w", encoding="utf-8") as f:
    for row in rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

ids = [r["id"] for r in rows]
labels = [r["label"] for r in rows]

rest, test = train_test_split(ids, test_size=N_TEST, stratify=labels, random_state=SPLIT_SEED)
rest_labels = [labels[ids.index(i)] for i in rest]
reserve, dev = train_test_split(rest, test_size=N_DEV, stratify=rest_labels, random_state=SPLIT_SEED)

by_id = {r["id"]: r["label"] for r in rows}
for name, part in [("dev", dev), ("test", test), ("reserve", reserve)]:
    with open(SPLITS / f"{name}_ids.json", "w") as f:
        json.dump(sorted(part), f)
    print(f"{name:8s} n={len(part):4d} labels={dict(Counter(by_id[i] for i in part))}")

assert not (set(dev) & set(test)) and not (set(dev) & set(reserve)) and not (set(test) & set(reserve))
print("Splits are disjoint. Done.")
