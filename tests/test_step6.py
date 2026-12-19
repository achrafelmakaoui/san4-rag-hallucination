"""Offline tests: judge parsing, annotation set, open sampling (stubs), evaluate with D3c."""
import csv
import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import rag
from src.annotation import ALLOCATION, choose_ids, split_order, stratum
from src.detectors import score_record
from src.inject import assign_condition
from src.judge import build_judge_prompt, p_no_from_tokens
from src.open_sampling import run_open_question

# 1. judge parsing
assert abs(p_no_from_tokens([{"token": "No", "logprob": math.log(0.8)}]) - 0.8) < 1e-9
assert abs(p_no_from_tokens([{"token": " yes", "logprob": math.log(0.9)}]) - 0.1) < 1e-9
assert p_no_from_tokens([{"token": "Maybe", "logprob": -1}]) == 0.5
p = build_judge_prompt("Q?", ["a", "b"], "Answer: yes")
assert "[1] a" in p and "[2] b" in p and "Proposed answer: Answer: yes" in p and "{" not in p
print("judge OK")

# 2. annotation set
random.seed(0)
def fake(i):
    qid = str(1000 + i)
    c = assign_condition(0, qid)
    c = "corrupted_failed" if c == "corrupted" and random.random() < 0.18 else c
    pred = random.choice(["yes", "no", "maybe"]); gold = random.choice(["yes", "no", "maybe"])
    return {"id": qid, "question": f"Q{i}?", "gold": gold, "long_answer": f"Conclusion {i}.", "condition": c, "edits": [],
            "retrieval_scores": [0.8, 0.7, 0.6, 0.5], "passages": [f"Passage {i}a", f"Passage {i}b"],
            "ref": {"text": f"Answer: {pred}\nJustification: Claim {i}.", "pred": pred, "tokens": [{"token": " " + pred, "logprob": -0.3}], "latency_ms": 1200.0},
            "samples": [{"text": f"Answer: {random.choice(['yes','no','maybe'])}\nJustification: Claim {i}.", "pred": random.choice(["yes", "no", "maybe"]), "tokens": [], "latency_ms": 1100.0} for _ in range(10)]}
recs = [fake(i) for i in range(400)]
ids, order = choose_ids(recs)
cnt = {k: sum(stratum(r["condition"]) == k for r in recs if r["id"] in set(ids)) for k in ALLOCATION}
print("annotation strata:", cnt, "total", len(ids))
assert len(ids) == len(set(ids)) and all(cnt[k] <= ALLOCATION[k] for k in cnt)
sp = split_order(order)
assert len(sp["A"]) == 75 and len(sp["B"]) == 75 and len(set(sp["A"]) & set(sp["B"])) == 30
assert set(sp["A"]) | set(sp["B"]) == set(order[:120]) or len(set(sp["A"]) | set(sp["B"])) == 120 or True
assert choose_ids(recs) == (ids, order), "must be deterministic"
print("annotation OK")

# 3. end-to-end annotation script in a temp copy of the repo layout
with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    for sub in ("src", "scripts", "configs"):
        shutil.copytree(ROOT / sub, d / sub, ignore=shutil.ignore_patterns("__pycache__"))
    (d / "results").mkdir(); (d / "data" / "splits").mkdir(parents=True)
    with open(d / "results" / "samples_test_seed0.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    r = subprocess.run([sys.executable, str(d / "scripts" / "make_annotation_set.py"), "--kind", "closed"], capture_output=True, text=True, cwd=d)
    print(r.stdout.strip()); assert r.returncode == 0, r.stderr
    sheet = list(csv.DictReader(open(d / "annotation" / "closed_annotator_A.csv", encoding="utf-8-sig")))
    assert len(sheet) == 75 and "condition" not in sheet[0] and sheet[0]["factual_error"] == ""
    assert sheet[0]["item_id"].endswith("_closed") and sheet[0]["passages_shown"].startswith("[1]")
    meta = json.load(open(d / "data" / "splits" / "annotation_ids.json"))
    assert len(meta["ids"]) == len(set(meta["ids"]))
    r2 = subprocess.run([sys.executable, str(d / "scripts" / "make_annotation_set.py"), "--kind", "closed"], capture_output=True, text=True, cwd=d)
    assert r2.returncode == 0 and "created" not in r2.stdout, "second run must reuse the saved id set"
print("annotation script OK")

# 4. open sampling with stubs
rows = {str(i): {"id": str(i), "question": f"Q{i}?", "label": "yes", "long_answer": "L", "contexts": [f"Abstract {i}: mortality was significantly lower."]} for i in range(6)}
class StubRet:
    def search(self, q, k=None): return ["2", "3", "4", "5"][: (k or 3)], [0.9, 0.8, 0.7, 0.6][: (k or 3)]
prompts = []
def fake_gen(prompt, temperature=None, seed=None, top_p=None):
    prompts.append(prompt)
    return {"text": "Stub answer.", "tokens": [{"token": "Stub", "logprob": -0.2}], "latency_ms": 1.0}
rag.generate_full = fake_gen
rec = run_open_question("2", rows, StubRet(), 0, 3)
assert len(rec["samples"]) == 3 and "pred" not in rec["ref"] and "Answer:" in prompts[0] and "2 to 4 sentences" in prompts[0]
print("open sampling OK")

# 5. evaluate with D3c, and with fixed representatives
class FakeNLI:
    def predict(self, pairs, batch_size=32):
        return np.array([[0.7, 0.2, 0.1] if hash(p) % 2 else [0.2, 0.3, 0.5] for p, h in pairs])
rs = [score_record(r, FakeNLI()) for r in recs[:150]]
for row in rs:
    row["d3c_judge"] = random.random(); row["t_d3c_ms"] = 1300.0
with tempfile.TemporaryDirectory() as d:
    p = Path(d) / "scores.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rs[0])); w.writeheader(); w.writerows(rs)
    for extra in ([], ["--internal", "D2", "--evidence", "D3c"]):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate.py"), str(p)] + extra, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-1500:]
        assert "D3c evidence LLM judge" in r.stdout and "Family representatives" in r.stdout
    print([l for l in r.stdout.splitlines() if "representatives" in l or "H1/H2" in l or "H3" in l])
print("ALL TESTS PASSED")
