"""Minimal RAG pipeline: retrieve top-k abstracts, build the prompt, generate with Ollama."""
import json
import re
import time
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parent.parent
CFG = json.loads((ROOT / "configs" / "rag.json").read_text())
PROMPT_CLOSED = (ROOT / "configs" / "prompt_closed.txt").read_text()
PROCESSED = ROOT / "data" / "processed"


def load_questions():
    rows = [json.loads(l) for l in open(ROOT / "data" / "raw" / "pqa_labeled.jsonl", encoding="utf-8")]
    return {r["id"]: r for r in rows}


def abstract_of(row):
    return " ".join(row["contexts"])


class Retriever:
    def __init__(self):
        import faiss
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(CFG["embed_model"])
        self.index = faiss.read_index(str(PROCESSED / "corpus.faiss"))
        self.ids = json.loads((PROCESSED / "corpus_ids.json").read_text())

    def search(self, question, k=None):
        k = k or CFG["top_k"]
        q = self.model.encode([CFG["query_prefix"] + question], normalize_embeddings=True)
        scores, idx = self.index.search(np.asarray(q, dtype="float32"), k)
        return [self.ids[i] for i in idx[0]], [float(s) for s in scores[0]]


def build_prompt(question, passages):
    block = "\n".join(f"[{i + 1}] {p}" for i, p in enumerate(passages))
    return PROMPT_CLOSED.replace("{passages}", block).replace("{question}", question)


def generate_full(prompt, temperature=None, seed=None, top_p=None):
    """One call to Ollama. Returns dict: text, tokens [{token, logprob}], latency_ms."""
    options = {
        "temperature": CFG["ref_temperature"] if temperature is None else temperature,
        "seed": CFG["ref_seed"] if seed is None else seed,
        "num_ctx": CFG["num_ctx"],
        "num_predict": CFG["max_new_tokens"],
    }
    if top_p is not None:
        options["top_p"] = top_p
    payload = {
        "model": CFG["llm_model"],
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "logprobs": True,
        "options": options,
    }
    t0 = time.perf_counter()
    r = requests.post(CFG["ollama_url"], json=payload, timeout=600)
    r.raise_for_status()
    out = r.json()
    latency_ms = (time.perf_counter() - t0) * 1000
    tokens = [{"token": t["token"], "logprob": t["logprob"]} for t in (out.get("logprobs") or [])]
    return {"text": out["message"]["content"].strip(), "tokens": tokens, "latency_ms": latency_ms}


def generate(prompt, temperature=None, seed=None):
    """Backward-compatible wrapper used by run_rag.py: text, logprob list, latency."""
    o = generate_full(prompt, temperature, seed)
    return o["text"], [t["logprob"] for t in o["tokens"]], o["latency_ms"]


def parse_closed(text):
    m = re.search(r"answer:\s*(yes|no|maybe)", text, flags=re.I)
    return m.group(1).lower() if m else None
