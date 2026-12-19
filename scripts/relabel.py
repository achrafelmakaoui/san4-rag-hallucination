"""Change the labels of ONE item in an annotation CSV (safe, logged, with backup).

Works on both kinds of file:
  - an annotator file (columns factual_error, unsupported_claim, error_type)
  - the disagreements file (columns final_factual_error, final_unsupported_claim, final_error_type)

Examples:
  python scripts/relabel.py --file annotation/open_disagreements.csv --item 20297950_open --fe 1 --us 0 --type follows_passage
  python scripts/relabel.py --file annotation/open_annotator_A_done.csv --item 11111111_open --fe 1 --us 0 --type follows_passage --why "rule v2"

Rules checked: fe and us in {0,1}; error_type is 'none' if and only if fe=0 and us=0.
A backup <file>.bak is made once; every change is appended to annotation/relabel_log.csv.
"""
import argparse
import csv
import shutil
from datetime import datetime
from pathlib import Path

TYPES = ["none", "contradiction", "hedge", "invented", "numeric", "follows_passage", "other"]
ap = argparse.ArgumentParser()
ap.add_argument("--file", required=True)
ap.add_argument("--item", required=True)
ap.add_argument("--fe", choices=["0", "1"], required=True)
ap.add_argument("--us", choices=["0", "1"], required=True)
ap.add_argument("--type", choices=TYPES, required=True)
ap.add_argument("--why", default="annotation rule v2")
a = ap.parse_args()
if (a.fe == "0" and a.us == "0") != (a.type == "none"):
    raise SystemExit("Inconsistent: error_type must be 'none' exactly when factual_error=0 and unsupported_claim=0.")

p = Path(a.file)
with open(p, encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    fields, rows = reader.fieldnames, list(reader)
pre = "final_" if "final_factual_error" in fields else ""
cols = [pre + "factual_error", pre + "unsupported_claim", pre + "error_type"]
hit = [r for r in rows if r["item_id"] == a.item]
if len(hit) != 1:
    raise SystemExit(f"Item {a.item} found {len(hit)} times in {p.name}; nothing changed.")
r = hit[0]
old = [r[c] for c in cols]
new = [a.fe, a.us, a.type]
if old == new:
    raise SystemExit("Already has these labels; nothing changed.")
bak = p.with_suffix(p.suffix + ".bak")
if not bak.exists():
    shutil.copy(p, bak)
for c, v in zip(cols, new):
    r[c] = v
with open(p, "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
log = p.parent / "relabel_log.csv"
new_log = not log.exists()
with open(log, "a", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    if new_log:
        w.writerow(["time", "file", "item_id", "old(fe,us,type)", "new(fe,us,type)", "why"])
    w.writerow([datetime.now().isoformat(timespec="seconds"), p.name, a.item, "/".join(old), "/".join(new), a.why])
print(f"{p.name}: {a.item}  {'/'.join(old) or '(empty)'}  ->  {'/'.join(new)}")
