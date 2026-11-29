"""Validity check: detector AUROC against MANUAL labels (closed answers, test seed 0, 120 annotated items).

Usage:
  python scripts/eval_manual.py | tee results/manual_eval_closed.txt

Targets (from annotation/closed_final.csv):
  fe     = factual_error
  fe_us  = factual_error OR unsupported_claim   (any real hallucination)
Reference: y_any (automatic label) on the same 120 items, and its agreement with the manual labels.

Notes
- The annotation sample is stratified (50 clean / 40 corrupted / 30 missing; corrupted_failed counted as clean), so
  the headline AUROC is reweighted to the test-seed-0 population (weights = stratum size / sample size). Unweighted
  numbers are printed too.
- Learned detectors (B0, D4) are fitted on the AUTOMATIC label y_any with out-of-fold predictions over all 400 test
  questions; the manual labels are never used for fitting.
- CI: bootstrap over the 120 items (1000 resamples). With few positives the CIs are wide: read them, not the point.
"""
import argparse
import csv
import json
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
D = json.loads((ROOT / "configs" / "detectors.json").read_text())
N, B = D["main_n"], D["bootstrap_resamples"]
ap = argparse.ArgumentParser()
ap.add_argument("--scores", default="results/scores_test_seed0.csv")
ap.add_argument("--labels", default="annotation/closed_final.csv")
ap.add_argument("--suffix", default="_closed")
args = ap.parse_args()
rng = np.random.default_rng(0)

COL = {"B1a": "b1_neg_meanlp", "B1b": "b1_neg_minlp", "B1c": "b1_neg_anslp", "D1": f"se_nli_n{N}", "D1b": f"se_lab_n{N}",
       "D2": f"sc_n{N}", "D3a": "d3_unsup", "D3b": "d3_contra", "D3c": "d3c_judge"}
LABEL = {"B0": "B0 logistic (len, retrieval)", "B1a": "B1a -mean logprob", "B1b": "B1b -min logprob", "B1c": "B1c -answer-token logprob",
         "D1": "D1 semantic entropy (NLI)", "D1b": "D1b label entropy", "D2": "D2 self-consistency", "D3a": "D3a evidence NLI unsupported",
         "D3b": "D3b evidence NLI contradiction", "D3c": "D3c evidence LLM judge", "D4": "D4 internal+evidence"}
D4_SET = ["D1", "D1b", "D2", "D3a", "D3b", "D3c"]

rows = list(csv.DictReader(open(ROOT / args.scores, encoding="utf-8")))
col = lambda k: np.array([float(r[k]) for r in rows])
y_auto = col("y_any").astype(int)


def oof_lr(X, y):
    pipe = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=[0.01, 0.1, 1, 10], cv=3, max_iter=2000, scoring="roc_auc"))
    skf = StratifiedKFold(D["cv_folds"], shuffle=True, random_state=D["cv_seed"])
    return cross_val_predict(pipe, X, y, cv=skf, method="predict_proba")[:, 1]


S_all = {"B0": oof_lr(np.c_[col("ans_len"), col("top_score"), col("mean_score")], y_auto)}
for k, c in COL.items():
    S_all[k] = col(c)
S_all["D4"] = oof_lr(np.column_stack([col(COL[m]) for m in D4_SET]), y_auto)
cond_all = np.array(["clean" if r["condition"] == "corrupted_failed" else r["condition"] for r in rows])
ids_all = [r["id"] for r in rows]
idx = {q: i for i, q in enumerate(ids_all)}

lab = list(csv.DictReader(open(ROOT / args.labels, encoding="utf-8-sig")))
sel = [(idx[r["item_id"].removesuffix(args.suffix)], r) for r in lab]
ii = np.array([i for i, _ in sel])
fe = np.array([int(r["factual_error"]) for _, r in sel])
us = np.array([int(r["unsupported_claim"]) for _, r in sel])
etype = [r["error_type"] for _, r in sel]
Y = {"fe": fe, "fe_us": np.maximum(fe, us)}
cond = cond_all[ii]
pop = Counter(cond_all)
samp = Counter(cond)
w = np.array([pop[c] / samp[c] for c in cond])
S = {k: v[ii] for k, v in S_all.items()}
ya = y_auto[ii]
print(f"Manual-label evaluation: {len(ii)} annotated items from {args.scores} | strata sample={dict(samp)} population={dict(pop)}")
print(f"Prevalence in sample: factual_error {fe.mean():.1%}, factual_error|unsupported {Y['fe_us'].mean():.1%}, y_any {ya.mean():.1%}")
wp = lambda y: (w * y).sum() / w.sum()
print(f"Reweighted to test population: factual_error {wp(fe):.1%}, factual_error|unsupported {wp(Y['fe_us']):.1%}, y_any {wp(ya):.1%}\n")

print("=== Does the automatic label y_any match expert judgement? (counts in the 120 items) ===")
for t, y in Y.items():
    tp, fp = int(((ya == 1) & (y == 1)).sum()), int(((ya == 1) & (y == 0)).sum())
    fn, tn = int(((ya == 0) & (y == 1)).sum()), int(((ya == 0) & (y == 0)).sum())
    print(f"  vs {t:6s}: y_any=1 & manual=1: {tp:3d} | y_any=1 & manual=0: {fp:3d} | y_any=0 & manual=1: {fn:3d} | y_any=0 & manual=0: {tn:3d}"
          f"   precision of y_any {tp / max(tp + fp, 1):.2f}, recall {tp / max(tp + fn, 1):.2f}")
print("  error_type among y_any=1 items:", dict(Counter(t for t, a in zip(etype, ya) if a == 1)))
print("  error_type among y_any=0 items:", dict(Counter(t for t, a in zip(etype, ya) if a == 0)))
print()


def auc(y, s, wt=None):
    return roc_auc_score(y, s, sample_weight=wt) if len(set(y)) == 2 else np.nan


def ci(y, s, wt):
    out = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            out.append(roc_auc_score(y[i], s[i], sample_weight=wt[i]))
    return np.percentile(out, [2.5, 97.5]) if out else (np.nan, np.nan)


for t, y in Y.items():
    print(f"=== AUROC vs manual '{t}' ({int(y.sum())} positives / {len(y)}); weighted [95% CI], unweighted ===")
    for k in S:
        lo, hi = ci(y, S[k], w)
        print(f"  {LABEL[k]:36s} {auc(y, S[k], w):.3f}  [{lo:.3f}, {hi:.3f}]   unweighted {auc(y, S[k]):.3f}")
    print()

print("=== Reference: same detectors vs the automatic label y_any on these 120 items (weighted) ===")
for k in S:
    print(f"  {LABEL[k]:36s} {auc(ya, S[k], w):.3f}")

print("\n=== By condition, vs fe_us (unweighted; positives in brackets) ===")
show = ["B1a", "D1", "D1b", "D3c", "D4"]
print(f"  {'condition':10s} {'n':>4s} {'pos':>4s} " + " ".join(f"{k:>8s}" for k in show))
for c in ("clean", "corrupted", "missing"):
    m = cond == c
    y = Y["fe_us"][m]
    print(f"  {c:10s} {m.sum():4d} {y.sum():4d} " + " ".join(f"{auc(y, S[k][m]):8.3f}" for k in show))
print("\nCaution: few positives per field; treat differences < 0.1 as unresolved. Learned detectors were fitted to y_any, not to manual labels.")
