"""Aggregate the test evaluation over seeds (reportable results).

Usage:
  python scripts/aggregate_test.py                      # seeds 0 1 2, representatives fixed from dev (D1b, D3c)
  python scripts/aggregate_test.py --seeds 0 1 2 --internal D1b --evidence D3c | tee results/test_summary.txt

- Point estimate = mean over seeds of the per-seed AUROC (std = across seeds, ddof=1).
- CI = bootstrap over QUESTIONS (the same test questions are shared by all seeds, so seeds are not independent
  samples of questions); each resample draws questions once and averages the AUROC over seeds.
- Paired differences use the same resamples. Learned detectors (B0, D4, A6 variants) use out-of-fold predictions.
- Pre-specified: H1/H2 (internal vs evidence representative), H3 (D4 vs best single representative).
  Post-hoc / exploratory (labelled as such): D1 vs D3c, D4 vs B1a.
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
N, DELTA, B = D["main_n"], D["equivalence_margin"], D["bootstrap_resamples"]

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--internal", default="D1b", choices=["D1", "D1b", "D2"])
ap.add_argument("--evidence", default="D3c", choices=["D3a", "D3c"])
ap.add_argument("--prefix", default="results/scores_test_seed")
ap.add_argument("--fig", default="results/fig_auroc_test.png")
args = ap.parse_args()
rng = np.random.default_rng(0)

COL = {"B1a": "b1_neg_meanlp", "B1b": "b1_neg_minlp", "B1c": "b1_neg_anslp", "D1": f"se_nli_n{N}", "D1b": f"se_lab_n{N}",
       "D2": f"sc_n{N}", "D3a": "d3_unsup", "D3b": "d3_contra", "D3c": "d3c_judge"}
LABEL = {"B0": "B0 logistic (len, retrieval)", "B1a": "B1a -mean logprob", "B1b": "B1b -min logprob",
         "B1c": "B1c -answer-token logprob", "D1": "D1 semantic entropy (NLI)", "D1b": "D1b label entropy",
         "D2": "D2 self-consistency", "D3a": "D3a evidence NLI unsupported", "D3b": "D3b evidence NLI contradiction",
         "D3c": "D3c evidence LLM judge", "D4": "D4 internal+evidence",
         "A6_int": "A6 internal only (D1,D1b,D2)", "A6_ev": "A6 evidence only (D3a,D3b,D3c)",
         "A6_lp": "A6 log-prob only (B1a,B1b,B1c)", "A6_all": "A6 D4 + log-probs"}
SETS = {"D4": ["D1", "D1b", "D2", "D3a", "D3b", "D3c"], "A6_int": ["D1", "D1b", "D2"], "A6_ev": ["D3a", "D3b", "D3c"],
        "A6_lp": ["B1a", "B1b", "B1c"], "A6_all": ["B1a", "B1b", "B1c", "D1", "D1b", "D2", "D3a", "D3b", "D3c"]}
ORDER = ["B0", "B1a", "B1b", "B1c", "D1", "D1b", "D2", "D3a", "D3b", "D3c", "D4", "A6_int", "A6_ev", "A6_lp", "A6_all"]


def load(seed):
    rows = list(csv.DictReader(open(ROOT / f"{args.prefix}{seed}.csv", encoding="utf-8")))
    rows.sort(key=lambda r: r["id"])
    return rows


def oof_lr(X, y):
    pipe = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=[0.01, 0.1, 1, 10], cv=3, max_iter=2000, scoring="roc_auc"))
    skf = StratifiedKFold(D["cv_folds"], shuffle=True, random_state=D["cv_seed"])
    try:
        return cross_val_predict(pipe, X, y, cv=skf, method="predict_proba")[:, 1]
    except ValueError:
        return np.full(len(y), np.nan)


def all_scores(rows, y):
    col = lambda k: np.array([float(r[k]) for r in rows])
    s = {"B0": oof_lr(np.c_[col("ans_len"), col("top_score"), col("mean_score")], y)}
    for k, c in COL.items():
        s[k] = col(c)
    for k, members in SETS.items():
        s[k] = oof_lr(np.column_stack([col(COL[m]) for m in members]), y)
    return s


def auc(y, s):
    return roc_auc_score(y, s) if len(set(y)) == 2 and not np.isnan(s).any() else np.nan


seeds = args.seeds
data = [load(s) for s in seeds]
ids0 = [r["id"] for r in data[0]]
assert all([r["id"] for r in rows] == ids0 for rows in data), "seeds do not share the same test questions"
n = len(ids0)
print(f"Test aggregation: seeds={seeds}, {n} questions per seed, {B} bootstrap resamples over questions")
print(f"Representatives (fixed from dev): internal={args.internal}, evidence={args.evidence}\n")

T = {}  # target -> (Y [S,n], scores {name: [S,n]})
for t in ("y_any", "y_flip"):
    Y = np.array([[int(float(r[t])) for r in rows] for rows in data])
    per = [all_scores(rows, Y[i]) for i, rows in enumerate(data)]
    T[t] = (Y, {k: np.array([p[k] for p in per]) for k in per[0]})
cond = np.array([[r["condition"] for r in rows] for rows in data])
cond = np.where(cond == "corrupted_failed", "clean", cond)  # protocol: corrupted_failed counts as clean


def point(Y, S, k):
    a = np.array([auc(Y[i], S[k][i]) for i in range(len(Y))])
    return np.nanmean(a), (np.nanstd(a, ddof=1) if len(a) > 1 else 0.0)


def boot_means(Y, S, keys):
    out = {k: [] for k in keys}
    for _ in range(B):
        i = rng.integers(0, n, n)
        for k in keys:
            a = [auc(Y[s][i], S[k][s][i]) for s in range(len(Y))]
            out[k].append(np.nanmean(a) if not np.all(np.isnan(a)) else np.nan)
    return {k: np.array(v) for k, v in out.items()}


results = {}
for t in ("y_any", "y_flip"):
    Y, S = T[t]
    bs = boot_means(Y, S, ORDER)
    results[t] = (bs,)
    print(f"=== {t}: AUROC mean ± std over seeds [95% bootstrap CI over questions] ===  ({int(Y.sum(1).mean())} positives/seed on avg)")
    for k in ORDER:
        m, sd = point(Y, S, k)
        lo, hi = np.nanpercentile(bs[k], [2.5, 97.5])
        print(f"  {LABEL[k]:38s} {m:.3f} ± {sd:.3f}   [{lo:.3f}, {hi:.3f}]")
    print()


def compare(t, a, b, label):
    Y, S = T[t]
    bs = results[t][0]
    gap = point(Y, S, a)[0] - point(Y, S, b)[0]
    d = bs[a] - bs[b]
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    verdict = "EQUIVALENT within margin" if (-DELTA <= lo and hi <= DELTA) else ("DIFFERENT" if (lo > 0 or hi < 0) else "INCONCLUSIVE")
    per_seed = ", ".join(f"{auc(Y[s], S[a][s]) - auc(Y[s], S[b][s]):+.3f}" for s in range(len(Y)))
    print(f"  {label}: {gap:+.3f}  CI [{lo:+.3f}, {hi:+.3f}]  -> {verdict}   (per seed: {per_seed})")


Y, S = T["y_any"]
best = max([args.internal, args.evidence], key=lambda k: point(Y, S, k)[0])
print(f"=== Pre-specified comparisons on y_any (delta = {DELTA}) ===")
compare("y_any", args.internal, args.evidence, f"H1/H2  AUROC({args.internal}) - AUROC({args.evidence})")
compare("y_any", "D4", best, f"H3     D4 - best single representative ({best})")
print("=== Post-hoc / exploratory comparisons (NOT pre-specified) ===")
compare("y_any", "D1", args.evidence, f"D1 - {args.evidence}")
compare("y_any", "D4", "B1a", "D4 - B1a (free log-prob baseline)")
compare("y_any", "A6_all", "D4", "A6_all - D4 (do log-probs add to D4?)")
compare("y_any", "D4", "A6_int", "D4 - internal-only combination")
compare("y_any", "D4", "A6_ev", "D4 - evidence-only combination")

print("\n=== A1: number of samples (AUROC vs y_any, mean ± std over seeds) ===")
for nn in D["n_values"]:
    row = []
    for nm, pre in (("SE-NLI", "se_nli_n"), ("label-entropy", "se_lab_n"), ("self-consistency", "sc_n")):
        a = [auc(Y[s], np.array([float(r[f"{pre}{nn}"]) for r in data[s]])) for s in range(len(seeds))]
        row.append(f"{nm} {np.mean(a):.3f}±{np.std(a, ddof=1):.3f}")
    print(f"  N={nn:2d}  " + "   ".join(row))

print("\n=== A4: AUROC vs y_any by evidence condition (mean ± std over seeds; corrupted_failed merged into clean) ===")
show = ["B1a", args.internal, args.evidence, "D4"]
print(f"  {'condition':10s} {'n/seed':>7s} {'pos/seed':>8s} " + " ".join(f"{k:>12s}" for k in show))
for c in ("clean", "corrupted", "missing"):
    cells, nn_, pp_ = [], [], []
    for k in show:
        a = []
        for s in range(len(seeds)):
            m = cond[s] == c
            a.append(auc(Y[s][m], S[k][s][m]))
        cells.append(f"{np.nanmean(a):.3f}±{np.nanstd(a, ddof=1):.3f}")
    nn_ = np.mean([(cond[s] == c).sum() for s in range(len(seeds))])
    pp_ = np.mean([Y[s][cond[s] == c].sum() for s in range(len(seeds))])
    print(f"  {c:10s} {nn_:7.0f} {pp_:8.0f} " + " ".join(f"{x:>12s}" for x in cells))

print("\n=== Cost per query (mean ms beyond the reference answer; mean over seeds) ===")
mean_col = lambda k: np.mean([np.mean([float(r[k]) for r in rows]) for rows in data])
gen, nli, jud = N * mean_col("mean_sample_ms"), mean_col("t_se_ms"), mean_col("t_d3c_ms")
print(f"  reference answer generation : {mean_col('gen_ms_ref'):7.0f}")
print(f"  D1/D2 (N={N} samples)         : {gen:7.0f} generation + {nli:.0f} NLI  ({N} extra LLM calls)")
print(f"  D3a evidence NLI            : {mean_col('t_d3_ms'):7.0f}  (0 extra LLM calls)")
print(f"  D3c evidence LLM judge      : {jud:7.0f}  (1 extra LLM call)   -> D1/D2 are {(gen + nli) / jud:.0f}x slower")
print("\nNote: test results. Representatives were fixed on dev before looking at test.")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = ["B0", "B1a", "B1c", "D1", "D1b", "D2", "D3a", "D3c", "D4"]
    bs = results["y_any"][0]
    m = [point(Y, S, k)[0] for k in keys]
    lo = [np.nanpercentile(bs[k], 2.5) for k in keys]
    hi = [np.nanpercentile(bs[k], 97.5) for k in keys]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(len(keys)), m, yerr=[np.array(m) - lo, np.array(hi) - m], capsize=3, color="#4c78a8")
    ax.axhline(0.5, color="grey", ls="--", lw=1)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(keys)
    ax.set_ylim(0.3, 0.9)
    ax.set_ylabel("AUROC vs y_any (mean of 3 seeds, 95% CI)")
    fig.tight_layout()
    fig.savefig(ROOT / args.fig, dpi=200)
    print(f"figure written: {args.fig}")
except ImportError:
    print("matplotlib not installed: skip figure (pip install matplotlib)")
