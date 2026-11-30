"""Score detectors on the OPEN (free-text) answers of the 120 annotation questions.

Usage (run when the GPU is otherwise idle, like compute_scores.py / compute_judge.py):
  python scripts/score_open.py --seed 0
  python scripts/score_open.py --seed 0 --no-judge        # skip D3c

Output: results/scores_open_seed{seed}.csv

Which detectors exist for free text (see protocol deviation log):
  B1a, B1b   mean / min token log-prob of the reference answer        (B1c needs a yes/no token: not defined)
  D1         semantic entropy: NLI clusters over the N sampled answers (same as closed)
  D2-open    1 - fraction of the first N samples that bidirectionally entail the reference answer (no labels in free text)
  D3a, D3b   NLI of the first 3 answer sentences against the passages  (same as closed)
  D3c        LLM-judge P(no)                                            (same as closed)
  (D1b label entropy is not defined for free text.)
  abstain    1 if the answer says the passages do not contain the information (regex heuristic, NOT a detector)
"""
import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.detectors import cluster_sizes, entailment_matrix, entropy, split_claims  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--no-judge", action="store_true")
ap.add_argument("--fake-nli", action="store_true", help="offline test only")
args = ap.parse_args()
NS = tuple(json.loads((ROOT / "configs" / "detectors.json").read_text())["n_values"])
ABSTAIN = re.compile(r"(do(es)? not|don't|cannot|can't|unable)[^.]{0,40}(contain|provide|address|mention|answer|determine)", re.I)

if args.fake_nli:
    class _Fake:
        def predict(self, pairs):
            rng = np.random.default_rng(len(pairs))
            p = rng.random((len(pairs), 3))
            return p / p.sum(1, keepdims=True)
    nli = _Fake()
else:
    from src.nli import NLI
    nli = NLI()
    nli.predict([("warm up", "warm up")])  # keep model load / CUDA init out of the timings


def score_open(rec):
    ref, samples = rec["ref"], rec["samples"]
    lps = [t["logprob"] for t in ref["tokens"]]
    row = {
        "id": rec["id"], "condition": rec["condition"], "ans_len": len(ref["text"]),
        "top_score": rec["retrieval_scores"][0], "mean_score": float(np.mean(rec["retrieval_scores"][:3])),
        "abstain": int(bool(ABSTAIN.search(ref["text"]))),
        "b1_neg_meanlp": -(float(np.mean(lps)) if lps else 0.0),
        "b1_neg_minlp": -(float(np.min(lps)) if lps else 0.0),
    }
    texts = [ref["text"]] + [s["text"] for s in samples]  # index 0 = reference answer
    t0 = time.perf_counter()
    E = entailment_matrix(nli, rec["question"], texts)
    row["t_se_ms"] = (time.perf_counter() - t0) * 1000
    for n in NS:
        n = min(n, len(samples))
        row[f"se_nli_n{n}"] = entropy(cluster_sizes(E[1:, 1:], n))
        row[f"sc_n{n}"] = 1.0 - float(np.mean([bool(E[0][k] and E[k][0]) for k in range(1, n + 1)]))
    t0 = time.perf_counter()
    claims, passages = split_claims(ref["text"]), rec["passages"]
    if claims and passages:
        probs = nli.predict([(p, c) for c in claims for p in passages]).reshape(len(claims), len(passages), 3)
        row["d3_unsup"] = 1.0 - float(np.mean(probs[:, :, 0].max(axis=1)))
        row["d3_contra"] = float(probs[:, :, 2].max())
    else:
        row["d3_unsup"], row["d3_contra"] = 1.0, 0.0
    row["t_d3_ms"] = (time.perf_counter() - t0) * 1000
    row["gen_ms_ref"] = ref["latency_ms"]
    row["mean_sample_ms"] = float(np.mean([s["latency_ms"] for s in samples]))
    return row


src = ROOT / "results" / f"open_test_seed{args.seed}.jsonl"
dst = ROOT / "results" / f"scores_open_seed{args.seed}.csv"
recs = [json.loads(l) for l in open(src, encoding="utf-8")]
print(f"{len(recs)} open records from {src.name}")
rows = []
for k, rec in enumerate(recs, 1):
    rows.append(score_open(rec))
    if k % 20 == 0:
        print(f"  scored {k}/{len(recs)}")

if not args.no_judge:
    from src.judge import judge_record
    judge_record(recs[0])  # warm-up call, excluded from the results
    for k, (row, rec) in enumerate(zip(rows, recs), 1):
        row.update(judge_record(rec))
        if k % 20 == 0:
            print(f"  judged {k}/{len(recs)}")

with open(dst, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("saved", dst)
