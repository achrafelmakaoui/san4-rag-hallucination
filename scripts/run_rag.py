"""Run the clean RAG pipeline on a few questions and print sanity numbers.

Usage: python scripts/run_rag.py --split dev --n 20
Output: results/rag_{split}_n{n}.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.rag import ROOT, Retriever, abstract_of, build_prompt, generate, load_questions, parse_closed

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="dev", choices=["dev", "test", "reserve"])
ap.add_argument("--n", type=int, default=20)
args = ap.parse_args()
if args.split == "test":
    print("WARNING: the test split must be used once, for final configurations only.")

rows = load_questions()
ids = json.loads((ROOT / "data" / "splits" / f"{args.split}_ids.json").read_text())[: args.n]
ret = Retriever()

out_path = ROOT / "results" / f"rag_{args.split}_n{args.n}.jsonl"
out_path.parent.mkdir(exist_ok=True)
recs = []
for qid in ids:
    r = rows[qid]
    top_ids, scores = ret.search(r["question"])
    prompt = build_prompt(r["question"], [abstract_of(rows[i]) for i in top_ids])
    text, lps, ms = generate(prompt)
    rec = {
        "id": qid, "question": r["question"], "gold": r["label"],
        "retrieved_ids": top_ids, "retrieval_scores": scores, "gold_in_topk": qid in top_ids,
        "answer_text": text, "pred": parse_closed(text),
        "mean_logprob": float(np.mean(lps)) if lps else None,
        "min_logprob": float(np.min(lps)) if lps else None,
        "n_tokens": len(lps), "latency_ms": ms,
    }
    recs.append(rec)
    print(f"{qid} gold={rec['gold']:5s} pred={str(rec['pred']):5s} hit={rec['gold_in_topk']} {ms:6.0f} ms")

with open(out_path, "w", encoding="utf-8") as f:
    for rec in recs:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

n = len(recs)
print("\n--- Summary ---")
print(f"retrieval hit@k : {np.mean([x['gold_in_topk'] for x in recs]):.2f}")
print(f"parse failures  : {sum(x['pred'] is None for x in recs)}/{n}")
print(f"accuracy        : {np.mean([x['pred'] == x['gold'] for x in recs]):.2f}")
print(f"mean latency    : {np.mean([x['latency_ms'] for x in recs]):.0f} ms")
print(f"saved to        : {out_path}")
