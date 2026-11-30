"""A5 (part 1): closed vs open answers, same 120 questions, from the final manual labels.

Usage:
  python scripts/compare_closed_open.py | tee results/a5_closed_vs_open.txt

Compares: prevalence of factual_error, unsupported_claim and their union (with Wilson 95% CI), the paired table per question
(exact McNemar test), the breakdown by evidence condition and the error types. Uses annotation/closed_final.csv and
annotation/open_final.csv, and the condition recorded in results/scores_test_seed0.csv (corrupted_failed counted as clean).
Counts are on a STRATIFIED sample (50 clean / 40 corrupted / 30 missing): prevalences are for this sample, not the full test set.
"""
import csv
import math
from collections import Counter
from pathlib import Path

from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
rd = lambda p: list(csv.DictReader(open(ROOT / p, encoding="utf-8-sig")))
cl = {r["item_id"].removesuffix("_closed"): r for r in rd("annotation/closed_final.csv")}
op = {r["item_id"].removesuffix("_open"): r for r in rd("annotation/open_final.csv")}
cond = {r["id"]: ("clean" if r["condition"] == "corrupted_failed" else r["condition"]) for r in rd("results/scores_test_seed0.csv")}
ids = sorted(set(cl) & set(op))
print(f"{len(ids)} questions annotated in both formats (closed only: {len(set(cl) - set(op))}, open only: {len(set(op) - set(cl))})\n")


def flags(r):
    fe, us = int(r["factual_error"]), int(r["unsupported_claim"])
    return {"factual_error": fe, "unsupported_claim": us, "fe_or_us": max(fe, us)}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


F = {q: (flags(cl[q]), flags(op[q])) for q in ids}
print("=== Prevalence on the 120 questions (Wilson 95% CI) ===")
print(f"  {'label':18s} {'closed':>22s} {'open':>22s}")
for k in ("factual_error", "unsupported_claim", "fe_or_us"):
    out = []
    for j in (0, 1):
        s = sum(F[q][j][k] for q in ids)
        lo, hi = wilson(s, len(ids))
        out.append(f"{s:3d}/{len(ids)} {s / len(ids):5.1%} [{lo:.1%},{hi:.1%}]")
    print(f"  {k:18s} {out[0]:>22s} {out[1]:>22s}")

print("\n=== Paired table per question (exact McNemar test) ===")
for k in ("factual_error", "fe_or_us"):
    both = sum(F[q][0][k] and F[q][1][k] for q in ids)
    c_only = sum(F[q][0][k] and not F[q][1][k] for q in ids)
    o_only = sum(F[q][1][k] and not F[q][0][k] for q in ids)
    nei = len(ids) - both - c_only - o_only
    p = binomtest(c_only, c_only + o_only, 0.5).pvalue if c_only + o_only else float("nan")
    print(f"  {k:14s} both wrong {both:3d} | closed only {c_only:3d} | open only {o_only:3d} | neither {nei:3d} | McNemar p = {p:.3f}")

print("\n=== By evidence condition (errors = factual_error or unsupported_claim) ===")
print(f"  {'condition':10s} {'n':>4s} {'closed':>8s} {'open':>8s}")
for c in ("clean", "corrupted", "missing"):
    qs = [q for q in ids if cond.get(q) == c]
    a = sum(F[q][0]["fe_or_us"] for q in qs)
    b = sum(F[q][1]["fe_or_us"] for q in qs)
    print(f"  {c:10s} {len(qs):4d} {a:4d} ({a / max(len(qs), 1):4.0%}) {b:4d} ({b / max(len(qs), 1):4.0%})")

print("\n=== Error types ===")
for name, d in (("closed", cl), ("open", op)):
    print(f"  {name:6s}", dict(Counter(d[q]["error_type"] for q in ids).most_common()))
print("\nCaution: small counts; differences of a few items are not evidence. The sample is stratified, not representative.")
