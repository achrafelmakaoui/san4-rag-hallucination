"""Evaluate detectors on a scores file (dev = exploratory; test = reported results).

Usage:
  python scripts/evaluate.py results/scores_dev_seed0.csv                     # picks the family representatives on this file
  python scripts/evaluate.py results/scores_test_seed0.csv --internal D1b --evidence D3c   # test: representatives fixed from dev

Learned detectors (B0, D4) are evaluated with out-of-fold predictions (CV) on the file itself.
Family-representative rule (protocol section 2): internal in {D1, D1b, D2}, evidence in {D3a, D3c}, best dev AUROC on y_any.
"""
import argparse
import csv
import json
import warnings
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
N, DELTA = D["main_n"], D["equivalence_margin"]
rng = np.random.default_rng(0)

ap = argparse.ArgumentParser()
ap.add_argument("path")
ap.add_argument("--internal", choices=["D1", "D1b", "D2"])
ap.add_argument("--evidence", choices=["D3a", "D3c"])
args = ap.parse_args()

rows = list(csv.DictReader(open(args.path, encoding="utf-8")))
has = lambda k: k in rows[0]
col = lambda k: np.array([float(r[k]) for r in rows])
cond = np.array([r["condition"] for r in rows])
targets = {"y_any": col("y_any").astype(int), "y_flip": col("y_flip").astype(int)}
print(f"{Path(args.path).name}: n={len(rows)} | conditions={ {c: int((cond == c).sum()) for c in sorted(set(cond))} }")
for t, y in targets.items():
    print(f"  {t}: {y.sum()} positives ({y.mean():.1%})")


def oof_lr(X, y):
    pipe = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=[0.01, 0.1, 1, 10], cv=3, max_iter=2000, scoring="roc_auc"))
    skf = StratifiedKFold(D["cv_folds"], shuffle=True, random_state=D["cv_seed"])
    try:
        return cross_val_predict(pipe, X, y, cv=skf, method="predict_proba")[:, 1]
    except ValueError:
        return np.full(len(y), np.nan)


NAMES = {  # short id -> (display name, column)
    "B1a": ("B1a -mean logprob", "b1_neg_meanlp"), "B1b": ("B1b -min logprob", "b1_neg_minlp"),
    "B1c": ("B1c -answer-token logprob", "b1_neg_anslp"),
    "D1": (f"D1 semantic entropy (NLI, N={N})", f"se_nli_n{N}"), "D1b": (f"D1b label entropy (N={N})", f"se_lab_n{N}"),
    "D2": (f"D2 self-consistency (N={N})", f"sc_n{N}"), "D3a": ("D3a evidence NLI unsupported", "d3_unsup"),
    "D3b": ("D3b evidence NLI contradiction", "d3_contra"), "D3c": ("D3c evidence LLM judge", "d3c_judge"),
}
ids = [k for k in NAMES if has(NAMES[k][1])]
d4_cols = [NAMES[k][1] for k in ("D1", "D1b", "D2", "D3a", "D3b", "D3c") if k in ids]


def build_scores(y):
    s = {"B0 logistic (len, retrieval)": oof_lr(np.c_[col("ans_len"), col("top_score"), col("mean_score")], y)}
    for k in ids:
        s[NAMES[k][0]] = col(NAMES[k][1])
    s["D4 combined"] = oof_lr(np.column_stack([col(c) for c in d4_cols]), y)
    return s


def auc(y, s):
    return roc_auc_score(y, s) if len(set(y)) == 2 and not np.isnan(s).any() else np.nan


def boot(y, scores, B=D["bootstrap_resamples"]):
    n, out = len(y), {k: [] for k in scores}
    for _ in range(B):
        i = rng.integers(0, n, n)
        if len(set(y[i])) < 2:
            continue
        for k, s in scores.items():
            out[k].append(roc_auc_score(y[i], s[i]) if not np.isnan(s).any() else np.nan)
    return {k: np.array(v) for k, v in out.items()}


res = {}
for tname, y in targets.items():
    scores = build_scores(y)
    bs = boot(y, scores)
    res[tname] = (scores, bs)
    print(f"\n=== AUROC vs {tname} (95% bootstrap CI) ===")
    for k, s in scores.items():
        lo, hi = np.nanpercentile(bs[k], [2.5, 97.5]) if len(bs[k]) else (np.nan, np.nan)
        print(f"  {k:36s} {auc(y, s):.3f}  [{lo:.3f}, {hi:.3f}]")

y, (scores, bs) = targets["y_any"], res["y_any"]
dev_pick = lambda fam: max([k for k in fam if k in ids], key=lambda k: auc(y, scores[NAMES[k][0]]))
internal = args.internal or dev_pick(["D1", "D1b", "D2"])
evidence = args.evidence or dev_pick(["D3a", "D3c"])
src = "given on the command line" if args.internal and args.evidence else "selected on THIS file (valid only when this is the dev file)"
print(f"\n=== Family representatives ({src}): internal = {internal}, evidence = {evidence} ===")
k_int, k_ev, k_all = NAMES[internal][0], NAMES[evidence][0], "D4 combined"
best_single = max([k_int, k_ev], key=lambda k: auc(y, scores[k]))
print(f"=== Pre-specified comparisons on y_any (equivalence margin delta = {DELTA}) ===")
for a, b, label in [(k_int, k_ev, f"H1/H2 gap = AUROC({internal}) - AUROC({evidence})"), (k_all, best_single, "H3: D4 minus best single representative")]:
    d = bs[a] - bs[b]
    gap = auc(y, scores[a]) - auc(y, scores[b])
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    verdict = "EQUIVALENT within margin" if (-DELTA <= lo and hi <= DELTA) else ("DIFFERENT" if (lo > 0 or hi < 0) else "INCONCLUSIVE")
    print(f"  {label}: {gap:+.3f}  CI [{lo:+.3f}, {hi:+.3f}]  -> {verdict}")

print("\n=== A1: number of samples (AUROC vs y_any) ===")
for n in D["n_values"]:
    print(f"  N={n:2d}  SE-NLI {auc(y, col(f'se_nli_n{n}')):.3f}   label-entropy {auc(y, col(f'se_lab_n{n}')):.3f}   self-consistency {auc(y, col(f'sc_n{n}')):.3f}")

print("\n=== A4: AUROC vs y_any by evidence condition ===")
names = ["B1a -mean logprob", k_int, k_ev]
print(f"  {'condition':18s} {'n':>4s} {'pos':>4s} " + " ".join(f"{n[:16]:>16s}" for n in names))
for c in sorted(set(cond)):
    m = cond == c
    print(f"  {c:18s} {m.sum():4d} {y[m].sum():4d} " + " ".join(f"{auc(y[m], scores[n][m]):16.3f}" for n in names))

print("\n=== Cost per query (mean ms beyond the reference answer) ===")
print(f"  reference answer generation : {col('gen_ms_ref').mean():7.0f}")
print(f"  B1 log-prob baselines       : {0:7.0f}  (0 extra LLM calls)")
print(f"  D1/D2 with N={N} samples     : {N * col('mean_sample_ms').mean():7.0f} generation + {col('t_se_ms').mean():.0f} NLI  ({N} extra LLM calls)")
print(f"  D3a evidence NLI            : {col('t_d3_ms').mean():7.0f}  (0 extra LLM calls)")
if has("t_d3c_ms"):
    print(f"  D3c evidence LLM judge      : {col('t_d3c_ms').mean():7.0f}  (1 extra LLM call)")
print("\nNOTE: dev results are exploratory. Only the test split gives reportable numbers.")
