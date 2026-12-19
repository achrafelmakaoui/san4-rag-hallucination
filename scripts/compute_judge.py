"""Add the D3c (LLM-judge) column to an existing scores CSV.  Run when the GPU is otherwise idle.

Usage: python scripts/compute_judge.py --split dev --seed 0
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.judge import judge_record

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--split", default="dev")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

samples = ROOT / "results" / f"samples_{args.split}_seed{args.seed}.jsonl"
scores = ROOT / "results" / f"scores_{args.split}_seed{args.seed}.csv"
recs = {json.loads(l)["id"]: json.loads(l) for l in open(samples, encoding="utf-8")}
rows = list(csv.DictReader(open(scores, encoding="utf-8")))

judge_record(next(iter(recs.values())))  # warm-up call, excluded from the results
for k, row in enumerate(rows, 1):
    row.update(judge_record(recs[row["id"]]))
    if k % 20 == 0:
        print(f"  {k}/{len(rows)}")

with open(scores, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("updated", scores)
