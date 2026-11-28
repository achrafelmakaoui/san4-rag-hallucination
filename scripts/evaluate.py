"""Evaluate detectors on a scores file (dev = exploratory; test = reported results).

Usage: python scripts/evaluate.py results/scores_dev_seed0.csv
Learned detectors (B0, D4) are evaluated with out-of-fold predictions (5-fold CV) on the file itself.
For the final test runs we will fit them on dev and apply them to test (separate step).
"""
import csv
import warnings
import json
import sys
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
N = D["main_n"]
DELTA = D["equivalence_margin"]
rng = np.random.default_rng(0)

path = Path(sys.argv[1])
rows = list(csv.DictReader(open(path, encoding="utf-8")))
col = lambda k: np.array([float(r[k]) for r in rows])
cond = np.array([r["condition"] for r in rows])
targets = {"y_any": col("y_any").astype(int), "y_flip": col("y_flip").astype(int)}
print(f"{path.name}: n={len(rows)} | conditions={dict(zip(*np.unique(cond, return_counts=True)))}")
for t, y in targets.items():
    print(f"  {t}: {y.sum()} positives ({y.mean():.1%})")


def oof_lr(X, y):
    pipe = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=[0.01, 0.1, 1, 10], cv=3, max_iter=2000, scoring="roc_auc"))
    skf = StratifiedKFold(D["cv_folds"], shuffle=True, random_state=D["cv_seed"])
    try:
        return cross_val_predict(pipe, X, y, cv=skf, method="predict_proba")[:, 1]
    except ValueError:
        return np.full(len(y), np.nan)  # too few positives for CV


def build_scores(y):
    s = {
        "B0 logistic (len, retrieval)": oof_lr(np.c_[col("ans_len"), col("top_score"), col("mean_score")], y),
        "B1a -mean logprob": col("b1_neg_meanlp"),
        "B1b -min logprob": col("b1_neg_minlp"),
        "B1c -answer-token logprob": col("b1_neg_anslp"),
        f"D1 semantic entropy (NLI, N={N})": col(f"se_nli_n{N}"),
        f"D1b label entropy (N={N})": col(f"se_lab_n{N}"),
        f"D2 self-consistency (N={N})": col(f"sc_n{N}"),
        "D3a evidence unsupported": col("d3_unsup"),
        "D3b evidence contradiction": col("d3_contra"),
    }
    X4 = np.c_[col(f"se_nli_n{N}"), col(f"se_lab_n{N}"), col(f"sc_n{N}"), col("d3_unsup"), col("d3_contra")]
    s["D4 combined (D1+D1b+D2+D3)"] = oof_lr(X4, y)
    return s


def auc(y, s):
    return roc_auc_score(y, s) if len(set(y)) == 2 and not np.isnan(s).any() else np.nan


def boot(y, scores, B=D["bootstrap_resamples"]):
    """Bootstrap resample questions; returns {name: array of AUROCs} (same resamples for every detector)."""
    n = len(y)
    out = {k: [] for k in scores}
    for _ in range(B):
        i = rng.integers(0, n, n)
        if len(set(y[i])) < 2:
            continue
        for k, s in scores.items():
            out[k].append(roc_auc_score(y[i], s[i]) if not np.isnan(s).any() else np.nan)
    return {k: np.array(v) for k, v in out.items()}


results = {}
for tname, y in targets.items():
    scores = build_scores(y)
    bs = boot(y, scores)
    results[tname] = (scores, bs)
    print(f"\n=== AUROC vs {tname} (95% bootstrap CI) ===")
    for k, s in scores.items():
        a = auc(y, s)
        lo, hi = np.nanpercentile(bs[k], [2.5, 97.5]) if len(bs[k]) else (np.nan, np.nan)
        print(f"  {k:36s} {a:.3f}  [{lo:.3f}, {hi:.3f}]")

# H1 / H3 style comparison on the primary target
y = targets["y_any"]
scores, bs = results["y_any"]
k_int, k_ev, k_all = f"D1 semantic entropy (NLI, N={N})", "D3a evidence unsupported", "D4 combined (D1+D1b+D2+D3)"
print(f"\n=== Pre-specified comparison on y_any (equivalence margin delta = {DELTA}) ===")
for a, b, label in [(k_int, k_ev, "gap = AUROC(D1) - AUROC(D3a)"), (k_all, max([k_int, k_ev], key=lambda k: auc(y, scores[k])), "D4 minus best single of D1/D3a")]:
    d = bs[a] - bs[b]
    gap = auc(y, scores[a]) - auc(y, scores[b])
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    verdict = "EQUIVALENT within margin" if (-DELTA <= lo and hi <= DELTA) else ("DIFFERENT" if (lo > 0 or hi < 0) else "INCONCLUSIVE")
    print(f"  {label}: {gap:+.3f}  CI [{lo:+.3f}, {hi:+.3f}]  -> {verdict}")

# Ablation A1: number of samples
print("\n=== A1: number of samples (AUROC vs y_any) ===")
for n in D["n_values"]:
    print(f"  N={n:2d}  SE-NLI {auc(y, col(f'se_nli_n{n}')):.3f}   label-entropy {auc(y, col(f'se_lab_n{n}')):.3f}   self-consistency {auc(y, col(f'sc_n{n}')):.3f}")

# Ablation A4: evidence condition
print("\n=== A4: AUROC vs y_any by evidence condition ===")
names = ["B1a -mean logprob", k_int, f"D2 self-consistency (N={N})", k_ev]
print(f"  {'condition':18s} {'n':>4s} {'pos':>4s} " + " ".join(f"{n[:14]:>14s}" for n in names))
for c in sorted(set(cond)):
    m = cond == c
    print(f"  {c:18s} {m.sum():4d} {y[m].sum():4d} " + " ".join(f"{auc(y[m], scores[n][m]):14.3f}" for n in names))

# Costs
print("\n=== Cost per query (mean, ms of extra compute beyond the reference answer) ===")
ref_ms = col("gen_ms_ref").mean()
print(f"  reference answer generation : {ref_ms:7.0f}")
print(f"  B1 log-prob baselines       : {0:7.0f}  (0 extra LLM calls)")
print(f"  D1/D2 with N={N} samples      : {N * col('mean_sample_ms').mean():7.0f} (generation) + {col('t_se_ms').mean():.0f} (NLI, matrix for 10 samples)  ({N} extra LLM calls)")
print(f"  D3 evidence verification    : {col('t_d3_ms').mean():7.0f}  (0 extra LLM calls, NLI only)")
print("\nNOTE: dev results are exploratory. Only the test split gives reportable numbers.")
