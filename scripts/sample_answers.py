"""Generate the reference answer + N samples per question under the evidence conditions.
Resumable: re-running skips questions already in the output file.

Usage:
  python scripts/sample_answers.py --split dev --seed 0 --n-samples 10 --limit 5     # quick test
  python scripts/sample_answers.py --split dev --seed 0 --n-samples 10               # full dev
  python scripts/sample_answers.py --split test --seed 0 --n-samples 10              # test: final runs only
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rag import ROOT, Retriever, load_questions
from src.sampling import run_question

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="dev", choices=["dev", "test", "reserve"])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--n-samples", type=int, default=10)
ap.add_argument("--limit", type=int, default=None)
args = ap.parse_args()

rows = load_questions()
ids = json.loads((ROOT / "data" / "splits" / f"{args.split}_ids.json").read_text())
if args.limit:
    ids = ids[: args.limit]

out = ROOT / "results" / f"samples_{args.split}_seed{args.seed}.jsonl"
out.parent.mkdir(exist_ok=True)
done = set()
if out.exists():
    done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")}
todo = [i for i in ids if i not in done]
print(f"{args.split} seed={args.seed}: {len(done)} done, {len(todo)} to do -> {out.name}")

ret = Retriever()
t0 = time.time()
with open(out, "a", encoding="utf-8") as f:
    for k, qid in enumerate(todo, 1):
        rec = run_question(qid, rows, ret, args.seed, args.n_samples)
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        el = time.time() - t0
        print(f"[{k}/{len(todo)}] {qid} cond={rec['condition']:16s} ref={rec['ref']['pred']} gold={rec['gold']}"
              f"  elapsed {el / 60:.1f} min, eta {el / k * (len(todo) - k) / 60:.1f} min")
print("Done.")
