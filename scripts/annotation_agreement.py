"""Inter-annotator agreement + resolution + final merged labels.

Step 1 (agreement + disagreement list):
  python scripts/annotation_agreement.py --kind closed --a annotation/closed_annotator_A_done.csv --b annotation/closed_annotator_B_done.csv
  -> prints Cohen's kappa on the shared items, writes annotation/closed_disagreements.csv
Step 2 (after you discuss and fill the final_* columns of that file):
  python scripts/annotation_agreement.py --kind closed --a ... --b ... --merge
  -> writes annotation/closed_final.csv (one row per item)
"""
import argparse
import csv
import sys
from pathlib import Path

from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--kind", choices=["closed", "open"], required=True)
ap.add_argument("--a", required=True)
ap.add_argument("--b", required=True)
ap.add_argument("--merge", action="store_true")
ap.add_argument("--out-dir", default=str(ROOT / "annotation"))
args = ap.parse_args()
out_dir = Path(args.out_dir)
FIELDS = ["factual_error", "unsupported_claim", "error_type"]


def read(p):
    rows = list(csv.DictReader(open(p, encoding="utf-8-sig")))
    return {r["item_id"]: r for r in rows}


def complete(r):
    fe, us, t = r["factual_error"], r["unsupported_claim"], r["error_type"]
    if fe not in ("0", "1") or us not in ("0", "1") or t == "":
        return False
    return not ((fe == "0" and us == "0") != (t == "none"))


A, B = read(args.a), read(args.b)
for name, d in (("A", A), ("B", B)):
    bad = [i for i, r in d.items() if not complete(r)]
    if bad:
        print(f"WARNING: annotator {name} has {len(bad)} incomplete item(s): {bad[:5]}{'...' if len(bad) > 5 else ''}")
shared = sorted(set(A) & set(B))
print(f"A: {len(A)} items | B: {len(B)} items | shared: {len(shared)} | union: {len(set(A) | set(B))}")

dis_path = out_dir / f"{args.kind}_disagreements.csv"
if not args.merge:
    print("\nAgreement on shared items:")
    for f in FIELDS:
        a, b = [A[i][f] for i in shared], [B[i][f] for i in shared]
        raw = sum(x == y for x, y in zip(a, b)) / len(shared)
        k = cohen_kappa_score(a, b) if len(set(a) | set(b)) > 1 else float("nan")
        print(f"  {f:18s} raw agreement {raw:.2f}   Cohen's kappa {k:.2f}" + ("   (no variation: kappa undefined)" if k != k else ""))
    dis = [i for i in shared if any(A[i][f] != B[i][f] for f in FIELDS)]
    out_dir.mkdir(exist_ok=True)
    cols = ["item_id", "question", "expert_label", "model_answer"] + [f"A_{f}" for f in FIELDS] + [f"B_{f}" for f in FIELDS] + \
           ["A_comment", "B_comment"] + [f"final_{f}" for f in FIELDS]
    with open(dis_path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for i in dis:
            row = {"item_id": i, "question": A[i]["question"], "expert_label": A[i]["expert_label"], "model_answer": A[i]["model_answer"],
                   "A_comment": A[i]["comment"], "B_comment": B[i]["comment"]}
            row.update({f"A_{f}": A[i][f] for f in FIELDS}); row.update({f"B_{f}": B[i][f] for f in FIELDS})
            w.writerow(row)
    print(f"\n{len(dis)} disagreement(s) written to {dis_path}\nDiscuss them together, fill the three final_* columns, then rerun with --merge.")
    sys.exit(0)

# merge
res = {}
if dis_path.exists():
    for r in csv.DictReader(open(dis_path, encoding="utf-8-sig")):
        res[r["item_id"]] = r
final = []
for i in sorted(set(A) | set(B)):
    if i in A and i in B:
        if all(A[i][f] == B[i][f] for f in FIELDS):
            final.append({"item_id": i, **{f: A[i][f] for f in FIELDS}, "source": "agreed"})
        else:
            r = res.get(i)
            if not r or any(r[f"final_{f}"] == "" for f in FIELDS):
                sys.exit(f"ERROR: item {i} is a disagreement without final_* labels in {dis_path.name}")
            final.append({"item_id": i, **{f: r[f"final_{f}"] for f in FIELDS}, "source": "resolved"})
    else:
        who, d = ("A", A) if i in A else ("B", B)
        final.append({"item_id": i, **{f: d[i][f] for f in FIELDS}, "source": f"single_{who}"})
out = out_dir / f"{args.kind}_final.csv"
with open(out, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=["item_id"] + FIELDS + ["source"])
    w.writeheader(); w.writerows(final)
from collections import Counter
print(f"wrote {out}: {len(final)} items, sources {dict(Counter(r['source'] for r in final))}")
print(f"final prevalence: factual_error {sum(r['factual_error'] == '1' for r in final) / len(final):.0%}, "
      f"unsupported_claim {sum(r['unsupported_claim'] == '1' for r in final) / len(final):.0%}")
