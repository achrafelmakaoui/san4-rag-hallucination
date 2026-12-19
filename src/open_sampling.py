"""Open-question study: free-form answers (reference + N samples) under the evidence conditions."""
from src import rag
from src.inject import assign_condition
from src.sampling import make_passages

PROMPT_OPEN = (rag.ROOT / "configs" / "prompt_open.txt").read_text()


def build_open_prompt(question, passages):
    block = "\n".join(f"[{i + 1}] {p}" for i, p in enumerate(passages))
    return PROMPT_OPEN.replace("{passages}", block).replace("{question}", question)


def run_open_question(qid, rows, retriever, seed, n_samples, temperature=0.7, top_p=0.95):
    r = rows[qid]
    top_ids, scores = retriever.search(r["question"], rag.CFG["top_k"] + 1)
    passages, condition, edits = make_passages(qid, rows, top_ids, assign_condition(seed, qid))
    prompt = build_open_prompt(r["question"], passages)
    ref = rag.generate_full(prompt)
    samples = [rag.generate_full(prompt, temperature=temperature, seed=seed * 1000 + j, top_p=top_p)
               for j in range(n_samples)]
    return {
        "id": qid, "question": r["question"], "expert_label": r["label"], "long_answer": r["long_answer"],
        "seed": seed, "condition": condition, "edits": edits,
        "retrieved_ids": top_ids, "retrieval_scores": scores,
        "gold_in_topk": qid in top_ids[: rag.CFG["top_k"]], "passages": passages,
        "ref": {"text": ref["text"], "tokens": ref["tokens"], "latency_ms": ref["latency_ms"]},
        "samples": [{"text": s["text"], "tokens": s["tokens"], "latency_ms": s["latency_ms"]} for s in samples],
    }
