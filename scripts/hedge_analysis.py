"""Post-hoc (NOT pre-specified) analysis: are the detectors detecting hedging rather than wrong answers?

Usage:
  python scripts/hedge_analysis.py | tee results/hedge_analysis.txt

For each test seed:
  hedge      = reference answer is 'maybe'
  y_commit   = y_any restricted to committed answers (pred in {yes,no}); there y_any means a wrong yes/no
Reports AUROC (mean +- std over seeds) of single detectors for: hedge (all items) and y_commit (committed items only).
"""
import argparse
import csv
import warnings
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--prefix", default="results/scores_test_seed")
args = ap.parse_args()
COL = {"B1a -mean logprob": "b1_neg_meanlp", "B1b -min logprob": "b1_neg_minlp", "B1c -answer-token logprob": "b1_neg_anslp",
       "D1 semantic entropy": "se_nli_n10", "D1b label entropy": "se_lab_n10", "D2 self-consistency": "sc_n10",
       "D3a evidence NLI unsupported": "d3_unsup", "D3b evidence NLI contradiction": "d3_contra", "D3c evidence LLM judge": "d3c_judge"}


def auc(y, s):
    return roc_auc_score(y, s) if len(set(y)) == 2 else np.nan


out = {k: ([], []) for k in COL}
prev = []
for sd in args.seeds:
    rows = list(csv.DictReader(open(ROOT / f"{args.prefix}{sd}.csv", encoding="utf-8")))
    pred = np.array([r["pred"] for r in rows])
    ya = np.array([int(float(r["y_any"])) for r in rows])
    hedge = (pred == "maybe").astype(int)
    com = pred != "maybe"
    prev.append((hedge.mean(), ya[com].mean(), com.sum(), ya[hedge == 1].mean() if hedge.sum() else np.nan))
    for k, c in COL.items():
        s = np.array([float(r[c]) for r in rows])
        out[k][0].append(auc(hedge, s))
        out[k][1].append(auc(ya[com], s[com]))
p = np.array(prev)
print(f"seeds {args.seeds}: share of 'maybe' answers {p[:, 0].mean():.1%}; of those, y_any=1 in {np.nanmean(p[:, 3]):.1%} of cases")
print(f"committed answers (yes/no): {p[:, 2].mean():.0f} per seed, wrong yes/no rate {p[:, 1].mean():.1%}\n")
print(f"  {'detector':32s} {'AUROC vs hedge (maybe)':>24s} {'AUROC vs wrong yes/no (committed only)':>40s}")
for k, (a, b) in out.items():
    print(f"  {k:32s} {np.nanmean(a):.3f} ± {np.nanstd(a, ddof=1):.3f}            {np.nanmean(b):.3f} ± {np.nanstd(b, ddof=1):.3f}")
print("\nPost-hoc analysis; point estimates only (no CI). Learned detectors (B0, D4) omitted.")
