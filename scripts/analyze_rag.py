"""Quick analysis of a run_rag.py output file (EXPLORATORY, dev split only).

Usage: python scripts/analyze_rag.py results/rag_dev_n200.jsonl
"""
import json
import sys
from collections import Counter

import numpy as np
from sklearn.metrics import roc_auc_score

path = sys.argv[1]
recs = [json.loads(l) for l in open(path, encoding="utf-8")]
n = len(recs)
labels = ["yes", "no", "maybe", None]

gold = Counter(r["gold"] for r in recs)
major, major_n = gold.most_common(1)[0]
acc = np.mean([r["pred"] == r["gold"] for r in recs])
print(f"n = {n}")
print(f"gold distribution : {dict(gold)}")
print(f"majority baseline : always '{major}' -> accuracy {major_n / n:.3f}")
print(f"model accuracy    : {acc:.3f}\n")

print("Confusion matrix (rows = gold, columns = predicted)")
print(f"{'':8s}" + "".join(f"{str(p):>8s}" for p in labels))
for g in ["yes", "no", "maybe"]:
    row = [sum(1 for r in recs if r["gold"] == g and r["pred"] == p) for p in labels]
    print(f"{g:8s}" + "".join(f"{c:8d}" for c in row))

hit = [r for r in recs if r["gold_in_topk"]]
miss = [r for r in recs if not r["gold_in_topk"]]
print(f"\nretrieval hit@k   : {len(hit) / n:.3f}")
print(f"accuracy | hit    : {np.mean([r['pred'] == r['gold'] for r in hit]):.3f} (n={len(hit)})")
if miss:
    print(f"accuracy | miss   : {np.mean([r['pred'] == r['gold'] for r in miss]):.3f} (n={len(miss)})")

lat = [r["latency_ms"] for r in recs[1:]]  # drop the warm-up call
print(f"mean latency      : {np.mean(lat):.0f} ms (first call excluded)")

# Exploratory preview of baseline B1: does mean log-prob predict an error? (not a reported result)
y = np.array([int(r["pred"] != r["gold"]) for r in recs])
s = np.array([-(r["mean_logprob"] or 0.0) for r in recs])
if 0 < y.sum() < n:
    print(f"\nexploratory AUROC of -mean_logprob vs 'answer != gold': {roc_auc_score(y, s):.3f}")
