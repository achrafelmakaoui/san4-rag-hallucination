"""Numbers the protocol requires that are not in the earlier outputs. Read-only: writes nothing but stdout.

Usage:
  python scripts/article_extras.py | tee results/article_extras.txt

  A. Protocol-compliant learned detectors: B0 and D4 FITTED ON DEV and applied unchanged to test (protocol section 6),
     AUROC mean +- std over the 3 test seeds, and H3 = D4(dev-fitted) vs the best single detector (paired bootstrap over questions).
  B. Secondary metrics on test, y_any (protocol section 7): AUPRC, TPR at 10% FPR, ECE after Platt scaling fitted on dev.
  C. H2 on open answers: paired bootstrap of AUROC(evidence D3c) - AUROC(internal D1 / D2-open) vs the manual labels.
  D. Error analysis (protocol section 10) on the 120 annotated closed and open answers: false negatives and false
     positives per detector (threshold = flag as many items as there are manual positives), by error type and condition,
     with 2 examples each.
"""
import csv
import json
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
B = json.loads((ROOT / "configs" / "detectors.json").read_text())["bootstrap_resamples"]
rng = np.random.default_rng(0)
rd = lambda p: list(csv.DictReader(open(ROOT / p, encoding="utf-8-sig")))
norm = lambda c: "clean" if c == "corrupted_failed" else c

COL = {"B1a": "b1_neg_meanlp", "B1b": "b1_neg_minlp", "B1c": "b1_neg_anslp", "D1": "se_nli_n10", "D1b": "se_lab_n10",
       "D2": "sc_n10", "D3a": "d3_unsup", "D3b": "d3_contra", "D3c": "d3c_judge"}
B0F = ["ans_len", "top_score", "mean_score"]
D4F = [COL[k] for k in ("D1", "D1b", "D2", "D3a", "D3b", "D3c")]


def X(rows, cols):
    return np.array([[float(r[c]) for c in cols] for r in rows])


def fit(rows, cols, y):
    m = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=[0.01, 0.1, 1, 10], cv=3, max_iter=2000, scoring="roc_auc"))
    return m.fit(X(rows, cols), y)


def auc(y, s, w=None):
    return roc_auc_score(y, s, sample_weight=w) if len(set(y)) == 2 else np.nan


def tpr_at(y, s, fpr_max=0.10):
    f, t, _ = roc_curve(y, s)
    return float(t[f <= fpr_max].max())


def ece(y, p, bins=10):
    e, idx = 0.0, np.minimum((p * bins).astype(int), bins - 1)
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return e


# ---------------- A + B: closed, test, y_any ----------------
dev = rd("results/scores_dev_seed0.csv")
ydev = np.array([int(float(r["y_any"])) for r in dev])
test = [sorted(rd(f"results/scores_test_seed{s}.csv"), key=lambda r: r["id"]) for s in (0, 1, 2)]
assert all([r["id"] for r in t] == [r["id"] for r in test[0]] for t in test)
Y = np.array([[int(float(r["y_any"])) for r in t] for t in test])
m_b0, m_d4 = fit(dev, B0F, ydev), fit(dev, D4F, ydev)
S = {k: np.array([X(t, [c])[:, 0] for t in test]) for k, c in COL.items()}
S["B0dev"] = np.array([m_b0.predict_proba(X(t, B0F))[:, 1] for t in test])
S["D4dev"] = np.array([m_d4.predict_proba(X(t, D4F))[:, 1] for t in test])
n = Y.shape[1]

print("=== A. Learned detectors fitted on DEV, applied to test (protocol-compliant); AUROC vs y_any, mean +- std over 3 seeds ===")
for k in ("B0dev", "D4dev"):
    a = [auc(Y[s], S[k][s]) for s in range(3)]
    print(f"  {k:6s} {np.mean(a):.3f} +- {np.std(a, ddof=1):.3f}   per seed {', '.join(f'{x:.3f}' for x in a)}")
singles = [k for k in COL]
mean_auc = {k: np.mean([auc(Y[s], S[k][s]) for s in range(3)]) for k in singles}
best = max(mean_auc, key=mean_auc.get)
std_d4 = np.std([auc(Y[s], S["D4dev"][s]) for s in range(3)], ddof=1)
for ref in sorted({best, "D3c"}):
    d = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        d.append(np.mean([auc(Y[s][i], S["D4dev"][s][i]) - auc(Y[s][i], S[ref][s][i]) for s in range(3)]))
    gap = mean_auc_d4 = np.mean([auc(Y[s], S["D4dev"][s]) for s in range(3)]) - mean_auc[ref]
    lo, hi = np.percentile(d, [2.5, 97.5])
    ok = gap > std_d4 and lo > 0
    print(f"  H3 D4dev - {ref} ({'best single detector' if ref == best else 'evidence representative'}): {gap:+.3f}  CI [{lo:+.3f}, {hi:+.3f}]"
          f"  seed std of D4dev {std_d4:.3f}  -> {'CONFIRMED' if ok else 'NOT CONFIRMED'}")

print("\n=== B. Secondary metrics on test vs y_any (mean +- std over 3 seeds); ECE after Platt scaling fitted on dev ===")
print(f"  {'detector':8s} {'AUPRC':>14s} {'TPR@10%FPR':>14s} {'ECE (Platt)':>14s}   (prevalence {Y.mean():.3f})")
for k in list(COL) + ["B0dev", "D4dev"]:
    ap_, tp_, ec_ = [], [], []
    if k in COL:
        pl = LogisticRegression().fit(X(dev, [COL[k]]), ydev)
        P = np.array([pl.predict_proba(X(t, [COL[k]]))[:, 1] for t in test])
    else:
        P = S[k]
    for s in range(3):
        ap_.append(average_precision_score(Y[s], S[k][s]))
        tp_.append(tpr_at(Y[s], S[k][s]))
        ec_.append(ece(Y[s], P[s]))
    f = lambda v: f"{np.mean(v):.3f}+-{np.std(v, ddof=1):.3f}"
    print(f"  {k:8s} {f(ap_):>14s} {f(tp_):>14s} {f(ec_):>14s}")

# ---------------- C: H2 on open answers ----------------
pop = Counter(norm(r["condition"]) for r in test[0])
sco = {r["id"]: r for r in rd("results/scores_open_seed0.csv")}
lab = rd("annotation/open_final.csv")
rows = [sco[r["item_id"].removesuffix("_open")] for r in lab]
fe = np.array([int(r["factual_error"]) for r in lab])
Yo = {"fe": fe, "fe_us": np.maximum(fe, [int(r["unsupported_claim"]) for r in lab])}
co = np.array([norm(r["condition"]) for r in rows])
sa = Counter(co)
w = np.array([pop[c] / sa[c] for c in co])
So = {k: np.array([float(r[c]) for r in rows]) for k, c in (("D1", "se_nli_n10"), ("D2open", "sc_n10"), ("D3c", "d3c_judge"), ("D3a", "d3_unsup"))}
print("\n=== C. H2 (open): evidence representative D3c minus internal, paired bootstrap over the 120 items (weighted to test mix) ===")
for t, y in Yo.items():
    for internal in ("D1", "D2open"):
        gap = auc(y, So["D3c"], w) - auc(y, So[internal], w)
        d = []
        for _ in range(B):
            i = rng.integers(0, len(y), len(y))
            if len(set(y[i])) == 2:
                d.append(auc(y[i], So["D3c"][i], w[i]) - auc(y[i], So[internal][i], w[i]))
        lo, hi = np.percentile(d, [2.5, 97.5])
        v = "CONFIRMED" if (gap > 0.03 and lo > 0) else "NOT CONFIRMED"
        print(f"  vs {t:6s}  D3c - {internal:6s}: {gap:+.3f}  CI [{lo:+.3f}, {hi:+.3f}]  -> H2 {v}")

# ---------------- D: error analysis ----------------
def jl(p):
    return {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / p, encoding="utf-8")}


def analysis(name, labels, scores, suffix, dets, texts, extra):
    ids = [r["item_id"].removesuffix(suffix) for r in labels]
    pos = np.array([max(int(r["factual_error"]), int(r["unsupported_claim"])) for r in labels])
    et = [r["error_type"] for r in labels]
    cond = [norm(scores[q]["condition"]) for q in ids]
    k = int(pos.sum())
    print(f"\n=== D. Error analysis, {name} answers: {len(ids)} items, {k} manual errors (factual or unsupported); each detector flags its top {k} ===")
    for dname, sc in dets.items():
        s = np.array([sc(q) for q in ids])
        flag = np.zeros(len(ids), bool)
        flag[np.argsort(-s, kind="stable")[:k]] = True
        fn = [i for i in range(len(ids)) if pos[i] and not flag[i]]
        fp = [i for i in range(len(ids)) if flag[i] and not pos[i]]
        print(f"  {dname:5s} caught {k - len(fn)}/{k} | missed by type {dict(Counter(et[i] for i in fn))} | missed by condition {dict(Counter(cond[i] for i in fn))}")
        print(f"        false alarms {len(fp)} by condition {dict(Counter(cond[i] for i in fp))}" + (f" | {extra(ids, fp)}" if extra else ""))
        for tag, lst in (("missed", fn[:2]), ("false alarm", fp[:2])):
            for i in lst:
                print(f"        e.g. {tag}: {ids[i]} [{cond[i]}, {et[i]}] {texts(ids[i])[:170]!r}")


closed_lab = rd("annotation/closed_final.csv")
t0 = {r["id"]: r for r in test[0]}
d4s = dict(zip([r["id"] for r in test[0]], S["D4dev"][0]))
samp = jl("results/samples_test_seed0.jsonl")
analysis("closed", closed_lab, t0, "_closed",
         {"B1a": lambda q: float(t0[q][COL["B1a"]]), "D1": lambda q: float(t0[q][COL["D1"]]),
          "D3c": lambda q: float(t0[q][COL["D3c"]]), "D4dev": lambda q: d4s[q]},
         lambda q: samp[q]["ref"]["text"].replace("\n", " "),
         lambda ids, fp: f"'maybe' answers among false alarms: {sum(t0[ids[i]]['pred'] == 'maybe' for i in fp)}")
opn = jl("results/open_test_seed0.jsonl")
analysis("open", lab, sco, "_open",
         {"B1a": lambda q: float(sco[q]["b1_neg_meanlp"]), "D1": lambda q: float(sco[q]["se_nli_n10"]),
          "D3c": lambda q: float(sco[q]["d3c_judge"]), "D3a": lambda q: float(sco[q]["d3_unsup"])},
         lambda q: opn[q]["ref"]["text"].replace("\n", " "),
         lambda ids, fp: f"abstentions among false alarms: {sum(int(sco[ids[i]]['abstain']) for i in fp)}")
print("\nAll numbers in A, B and D are for the protocol; C and D use one seed and small counts.")
