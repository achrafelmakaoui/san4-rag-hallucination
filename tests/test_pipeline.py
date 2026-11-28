"""Offline tests (no Ollama, no GPU): injection rules, condition assignment, sampling logic with stubs."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import rag
from src.inject import assign_condition, corrupt_text
from src.sampling import make_passages, run_question

# 1. Injection rules
t = "Mortality was significantly lower in the treated group, and the rate increased from 12% to 30%."
print("EDIT 1:", corrupt_text(t))
t = "Smoking was associated with higher risk. No significant difference was found."
print("EDIT 2:", corrupt_text(t))
t = "Patients received 20 mg daily and 40% responded."
e, a = corrupt_text(t); print("EDIT 3:", e, a)
t = "The cohort was described."
assert corrupt_text(t) == (t, []), "no-edit case must return unchanged text"
t = "Treatment was not associated with outcome."
e, a = corrupt_text(t); print("EDIT 4:", e, a); assert "not associated" not in e
t = "No significant difference was found."
e, a = corrupt_text(t); print("EDIT 5:", e, a); assert e.startswith("A significant")
t = "The rate decreased and the score increased."
e, a = corrupt_text(t); print("EDIT 6:", e, a); assert e == "The rate increased and the score decreased."

# 2. Condition assignment: deterministic and calibrated
c1 = [assign_condition(0, str(i)) for i in range(5000)]
assert c1 == [assign_condition(0, str(i)) for i in range(5000)], "must be deterministic"
cnt = Counter(c1); print("COND dist:", {k: round(v / 5000, 3) for k, v in cnt.items()})
assert abs(cnt["corrupted"] / 5000 - 0.2) < 0.03 and abs(cnt["missing"] / 5000 - 0.1) < 0.03
assert c1 != [assign_condition(1, str(i)) for i in range(5000)], "seed must change assignment"

# 3. make_passages + run_question with stubs
rows = {str(i): {"id": str(i), "question": f"Q{i}?", "label": "yes",
                 "contexts": [f"Abstract {i}: mortality was significantly lower."]} for i in range(6)}
top = ["2", "3", "4", "5"]  # gold "2" retrieved first
p, c, ed = make_passages("2", rows, top, "missing")
assert "Abstract 2" not in " ".join(p) and len(p) == 3 and c == "missing"
p, c, ed = make_passages("2", rows, top, "corrupted")
assert c == "corrupted" and "higher" in p[0] and "lower" not in p[0], p
p, c, ed = make_passages("9", {**rows, "9": rows["2"]}, top, "clean"); assert c == "clean" and len(p) == 3


class StubRet:
    def search(self, q, k=None): return top[: (k or 3)], [0.9, 0.8, 0.7, 0.6][: (k or 3)]


calls = []
def fake_generate(prompt, temperature=None, seed=None, top_p=None):
    calls.append((temperature, seed, top_p))
    return {"text": "Answer: yes\nJustification: stub.", "tokens": [{"token": "Answer", "logprob": -0.1}], "latency_ms": 1.0}
rag.generate_full = fake_generate

rec = run_question("2", rows, StubRet(), seed=1, n_samples=4)
assert len(rec["samples"]) == 4 and rec["ref"]["pred"] == "yes"
assert calls[0][0] is None and [c[1] for c in calls[1:]] == [1000, 1001, 1002, 1003]
assert all(c[0] == 0.7 and c[2] == 0.95 for c in calls[1:])
print("RECORD keys:", sorted(rec))
print("ALL TESTS PASSED")
