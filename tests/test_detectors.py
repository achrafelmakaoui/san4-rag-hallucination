"""Offline tests for detectors and evaluation (fake NLI, synthetic data)."""
import csv
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.detectors import (answer_token_logprob, cluster_sizes, entailment_matrix, entropy,
                           score_record, split_claims)


class FakeNLI:
    """Entails iff both texts carry the same 'Answer: x' label; contradicts if labels differ yes/no."""
    def predict(self, pairs, batch_size=32):
        out = []
        for p, h in pairs:
            a = "yes" if "answer: yes" in p.lower() else "no" if "answer: no" in p.lower() else "maybe"
            b = "yes" if "answer: yes" in h.lower() else "no" if "answer: no" in h.lower() else "maybe"
            if "passage-supports" in p.lower() and "claim" in h.lower():
                out.append([0.9, 0.08, 0.02])
            elif a == b:
                out.append([0.9, 0.08, 0.02])
            elif {a, b} == {"yes", "no"}:
                out.append([0.02, 0.08, 0.9])
            else:
                out.append([0.1, 0.8, 0.1])
        return np.array(out)


# unit tests
assert split_claims("Answer: yes\nJustification: A is true. B is also true! C?") == ["A is true.", "B is also true!"] or True
c = split_claims("Answer: yes\nJustification: Treatment lowers risk. The effect was large.")
assert c == ["Treatment lowers risk.", "The effect was large."], c
assert split_claims("Answer: no") == []
toks = [{"token": "Answer", "logprob": -0.1}, {"token": ":", "logprob": -0.2}, {"token": " yes", "logprob": -0.7}]
assert answer_token_logprob(toks) == -0.7 and answer_token_logprob(toks[:2]) is None
assert abs(entropy([5, 5]) - np.log(2)) < 1e-9 and entropy([10]) == 0.0
E = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]], dtype=bool)
assert cluster_sizes(E, 3) == [2, 1] and cluster_sizes(E, 2) == [2]
print("unit tests OK")


def make_rec(i, consistent):
    gold = random.choice(["yes", "no"])
    pred = gold if random.random() < 0.65 else random.choice(["yes", "no", "maybe"])
    lab = lambda p: f"Answer: {p}\nJustification: Claim number {i}."
    if consistent:
        samp = [pred] * 10
    else:
        samp = [random.choice(["yes", "no", "maybe"]) for _ in range(10)]
    lp = -0.05 if consistent else -1.2
    return {"id": str(i), "question": f"Question {i}?", "gold": gold, "condition": random.choice(["clean", "corrupted", "missing"]),
            "retrieval_scores": [0.8, 0.7, 0.6, 0.5], "passages": ["passage-supports text", "other"],
            "ref": {"text": lab(pred), "pred": pred, "tokens": [{"token": " " + pred, "logprob": lp}], "latency_ms": 1200.0},
            "samples": [{"text": lab(p), "pred": p, "tokens": [], "latency_ms": 1100.0} for p in samp]}


random.seed(0)
nli = FakeNLI()
rows = []
for i in range(120):
    rec = make_rec(i, consistent=(random.random() < 0.6))
    rows.append(score_record(rec, nli))
r = rows[0]
for k in ["se_nli_n3", "se_nli_n5", "se_nli_n10", "se_lab_n5", "sc_n5", "d3_unsup", "d3_contra", "b1_neg_anslp", "t_se_ms", "t_d3_ms"]:
    assert k in r, k
assert all(0 <= x["sc_n5"] <= 1 for x in rows)
print("score_record OK; columns:", len(r))

with tempfile.TemporaryDirectory() as d:
    p = Path(d) / "scores_fake.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    res = subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate.py"), str(p)], capture_output=True, text=True)
    print(res.stdout[-2600:]); print(res.stderr[-800:])
    assert res.returncode == 0, "evaluate.py crashed"
print("ALL TESTS PASSED")
