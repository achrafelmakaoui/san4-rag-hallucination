"""Smoke test: is the local model reachable, on GPU, and does it return token log-probs?

Usage:  python scripts/smoke_test_llm.py [model_tag]
Default model tag: qwen2.5:7b-instruct  (check yours with `ollama list`)
"""
import sys

import requests

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5:7b-instruct"
URL = "http://localhost:11434/api/chat"

payload = {
    "model": MODEL,
    "messages": [
        {"role": "user",
         "content": "Answer yes or no, then give one sentence: is hypertension a risk factor for stroke?"}
    ],
    "stream": False,
    "logprobs": True,
    "options": {"temperature": 0, "seed": 0, "num_predict": 48},
}

r = requests.post(URL, json=payload, timeout=300)
r.raise_for_status()
out = r.json()

print("ANSWER:", out["message"]["content"].strip())

n_tok = out.get("eval_count", 0)
secs = out.get("eval_duration", 1) / 1e9
print(f"SPEED : {n_tok} tokens in {secs:.1f}s -> {n_tok / secs:.1f} tokens/s")

lps = out.get("logprobs")
if lps:
    print(f"LOGPROBS: OK, {len(lps)} tokens returned. First 3:")
    for item in lps[:3]:
        print("   ", {k: item[k] for k in ("token", "logprob") if k in item})
else:
    print("LOGPROBS: MISSING. Update Ollama (`ollama --version`), or tell Claude to switch to llama.cpp.")
