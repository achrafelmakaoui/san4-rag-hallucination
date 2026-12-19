"""Open-question study on the 120 annotation questions (seed 0). Resumable.
Run AFTER make_annotation_set.py and when the test sampling has finished.

Usage: python scripts/sample_open.py [--limit 3]
Output: results/open_test_seed0.jsonl
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.open_sampling import run_open_question
from src.rag import ROOT, Retriever, load_questions

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--n-samples", type=int, default=10)
args = ap.parse_args()

ids = json.loads((ROOT / "data" / "splits" / "annotation_ids.json").read_text())["ids"]
if args.limit:
    ids = ids[: args.limit]
out = ROOT / "results" / "open_test_seed0.jsonl"
done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")} if out.exists() else set()
todo = [i for i in ids if i not in done]
print(f"open study: {len(done)} done, {len(todo)} to do")

rows, ret, t0 = load_questions(), Retriever(), time.time()
with open(out, "a", encoding="utf-8") as f:
    for k, qid in enumerate(todo, 1):
        rec = run_open_question(qid, rows, ret, seed=0, n_samples=args.n_samples)
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        el = time.time() - t0
        print(f"[{k}/{len(todo)}] {qid} cond={rec['condition']:16s} eta {el / k * (len(todo) - k) / 60:.1f} min")
