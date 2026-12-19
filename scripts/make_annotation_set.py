"""Create the annotation question set (once, from test seed 0) and the blinded annotator sheets.

Usage:
  python scripts/make_annotation_set.py --kind closed     # needs results/samples_test_seed0.jsonl complete
  python scripts/make_annotation_set.py --kind open       # needs results/open_test_seed0.jsonl
Outputs: data/splits/annotation_ids.json (committed), annotation/{kind}_annotator_{A,B}.csv
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.annotation import ALLOCATION, choose_ids, sheet_rows, split_order, write_sheet

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--kind", choices=["closed", "open"], required=True)
args = ap.parse_args()

ids_path = ROOT / "data" / "splits" / "annotation_ids.json"
src = ROOT / "results" / ("samples_test_seed0.jsonl" if args.kind == "closed" else "open_test_seed0.jsonl")
recs = [json.loads(l) for l in open(src, encoding="utf-8")]
by_id = {r["id"]: r for r in recs}

if ids_path.exists():
    meta = json.loads(ids_path.read_text())
else:
    assert args.kind == "closed", "create the id set from the closed run first"
    assert len(recs) == 400, f"test seed 0 is incomplete: {len(recs)}/400"
    ids, order = choose_ids(recs)
    meta = {"split_seed": 42, "source": "samples_test_seed0.jsonl", "allocation": ALLOCATION, "ids": ids, "order": order}
    ids_path.write_text(json.dumps(meta, indent=1))
    print("created", ids_path, f"({len(ids)} questions)")

missing = [i for i in meta["ids"] if i not in by_id]
assert not missing, f"{len(missing)} annotation questions missing from {src.name}"
(ROOT / "annotation").mkdir(exist_ok=True)
for who, ids in split_order(meta["order"]).items():
    out = ROOT / "annotation" / f"{args.kind}_annotator_{who}.csv"
    write_sheet(out, sheet_rows(by_id, ids, args.kind))
    print(f"wrote {out.name}: {len(ids)} items")
