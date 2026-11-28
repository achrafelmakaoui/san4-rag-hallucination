"""Compute all detector scores from a samples file.  Run AFTER sampling has finished (it uses the GPU).

Usage: python scripts/compute_scores.py --split dev --seed 0
Output: results/scores_{split}_seed{seed}.csv
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detectors import score_record
from src.nli import DCFG, NLI

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--split", default="dev")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

src = ROOT / "results" / f"samples_{args.split}_seed{args.seed}.jsonl"
dst = ROOT / "results" / f"scores_{args.split}_seed{args.seed}.csv"
recs = [json.loads(l) for l in open(src, encoding="utf-8")]
print(f"{len(recs)} records from {src.name}")

nli = NLI()
nli.predict([("warm up", "warm up")])  # keep model load / CUDA init out of the timings
rows = []
for k, rec in enumerate(recs, 1):
    rows.append(score_record(rec, nli, ns=tuple(DCFG["n_values"])))
    if k % 20 == 0:
        print(f"  {k}/{len(recs)}")

with open(dst, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("saved", dst)
