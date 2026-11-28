"""Per-question sampling: reference answer (greedy) + N stochastic samples, under an evidence condition."""
from src import rag
from src.inject import assign_condition, corrupt_text


def make_passages(qid, rows, top_ids, condition):
    """Apply the evidence condition. Returns (passages, final_condition, edits)."""
    k = rag.CFG["top_k"]
    texts = {i: rag.abstract_of(rows[i]) for i in top_ids}
    if condition == "missing":
        ids = [i for i in top_ids if i != qid][:k]
        return [texts[i] for i in ids], "missing", []
    ids = list(top_ids[:k])
    passages = [texts[i] for i in ids]
    if condition == "corrupted":
        target = ids.index(qid) if qid in ids else 0
        edited, edits = corrupt_text(passages[target])
        if edits:
            passages[target] = edited
            return passages, "corrupted", edits
        return passages, "corrupted_failed", []
    return passages, "clean", []


def run_question(qid, rows, retriever, seed, n_samples, temperature=0.7, top_p=0.95):
    r = rows[qid]
    top_ids, scores = retriever.search(r["question"], rag.CFG["top_k"] + 1)
    cond0 = assign_condition(seed, qid)
    passages, condition, edits = make_passages(qid, rows, top_ids, cond0)
    prompt = rag.build_prompt(r["question"], passages)

    ref = rag.generate_full(prompt)  # greedy reference answer
    samples = []
    for j in range(n_samples):
        s = rag.generate_full(prompt, temperature=temperature, seed=seed * 1000 + j, top_p=top_p)
        samples.append({"text": s["text"], "pred": rag.parse_closed(s["text"]),
                        "tokens": s["tokens"], "latency_ms": s["latency_ms"]})
    return {
        "id": qid, "question": r["question"], "gold": r["label"], "seed": seed,
        "condition": condition, "edits": edits,
        "retrieved_ids": top_ids, "retrieval_scores": scores,
        "gold_in_topk": qid in top_ids[: rag.CFG["top_k"]],
        "passages": passages,
        "ref": {"text": ref["text"], "pred": rag.parse_closed(ref["text"]),
                "tokens": ref["tokens"], "latency_ms": ref["latency_ms"]},
        "samples": samples,
    }
