"""Open answers: detector AUROC against the MANUAL labels (annotation/open_final.csv).

Usage:
  python scripts/eval_open.py | tee results/manual_eval_open.txt

Same method as eval_manual.py (closed answers): headline AUROC reweighted to the test-seed-0 condition mix, bootstrap 95% CI over the
120 items, unweighted AUROC alongside. Targets: fe = factual_error, fe_us = factual_error OR unsupported_claim.
Also prints the abstention table (abstain = regex heuristic: the answer says the passages do not contain the information).
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
B = json.loads((ROOT / "configs" / "detectors.json").read_text())["bootstrap_resamples"]
ap = argparse.ArgumentParser()
ap.add_argument("--scores", default="results/scores_open_seed0.csv")
ap.add_argument("--labels", default="annotation/open_final.csv")
ap.add_argument("--population", default="results/scores_test_seed0.csv")
args = ap.parse_args()
rng = np.random.default_rng(0)

rd = lambda p: list(csv.DictReader(open(ROOT / p, encoding="utf-8-sig")))
sc = {r["id"]: r for r in rd(args.scores)}
lab = rd(args.labels)
qid = [r["item_id"].removesuffix("_open") for r in lab]
rows = [sc[q] for q in qid]
fe = np.array([int(r["factual_error"]) for r in lab])
us = np.array([int(r["unsupported_claim"]) for r in lab])
Y = {"fe": fe, "fe_us": np.maximum(fe, us)}
norm = lambda c: "clean" if c == "corrupted_failed" else c
cond = np.array([norm(r["condition"]) for r in rows])
popc = Counter(norm(r["condition"]) for r in rd(args.population))
samp = Counter(cond)
w = np.array([popc[c] / samp[c] for c in cond])
ab = np.array([int(r["abstain"]) for r in rows])

COL = [("B1a -mean logprob", "b1_neg_meanlp"), ("B1b -min logprob", "b1_neg_minlp"), ("D1 semantic entropy (NLI)", "se_nli_n10"),
       ("D2-open (not entailing reference)", "sc_n10"), ("D3a evidence NLI unsupported", "d3_unsup"),
       ("D3b evidence NLI contradiction", "d3_contra"), ("D3c evidence LLM judge", "d3c_judge")]
COL = [(n, c) for n, c in COL if c in rows[0]]
S = {n: np.array([float(r[c]) for r in rows]) for n, c in COL}
print(f"Open answers vs manual labels: {len(rows)} items | strata {dict(samp)} | population {dict(popc)}")
print(f"Prevalence: factual_error {fe.mean():.1%}, factual_error|unsupported {Y['fe_us'].mean():.1%}\n")

print("=== Abstention (answer says the passages do not contain the information; regex heuristic) ===")
print(f"  {'condition':10s} {'n':>4s} {'abstain':>8s} {'errors|abstain':>15s} {'errors|answered':>16s}")
for c in ("clean", "corrupted", "missing"):
    m = cond == c
    a, na = m & (ab == 1), m & (ab == 0)
    e = lambda mm: f"{Y['fe_us'][mm].sum()}/{mm.sum()}"
    print(f"  {c:10s} {m.sum():4d} {int(a.sum()):8d} {e(a):>15s} {e(na):>16s}")
print()


def auc(y, s, wt=None):
    return roc_auc_score(y, s, sample_weight=wt) if len(set(y)) == 2 else float("nan")


def ci(y, s, wt):
    out = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            out.append(roc_auc_score(y[i], s[i], sample_weight=wt[i]))
    return np.percentile(out, [2.5, 97.5]) if out else (float("nan"),) * 2


for t, y in Y.items():
    print(f"=== AUROC vs manual '{t}' ({int(y.sum())} positives / {len(y)}); weighted [95% CI], unweighted ===")
    for n, _ in COL:
        lo, hi = ci(y, S[n], w)
        print(f"  {n:36s} {auc(y, S[n], w):.3f}  [{lo:.3f}, {hi:.3f}]   unweighted {auc(y, S[n]):.3f}")
    print()

print("=== By condition, vs fe_us (unweighted; undefined = nan when a condition has no errors) ===")
show = [n for n, _ in COL if n.split()[0] in ("B1a", "D1", "D3a", "D3c")]
print(f"  {'condition':10s} {'n':>4s} {'pos':>4s} " + " ".join(f"{n.split()[0]:>8s}" for n in show))
for c in ("clean", "corrupted", "missing"):
    m = cond == c
    print(f"  {c:10s} {m.sum():4d} {Y['fe_us'][m].sum():4d} " + " ".join(f"{auc(Y['fe_us'][m], S[n][m]):8.3f}" for n in show))
print("\nCaution: few positives; treat differences < 0.1 as unresolved. Free-text variants of D2 and the absence of B1c/D1b are declared deviations.")
