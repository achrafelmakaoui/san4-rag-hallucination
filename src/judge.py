"""D3c: LLM-judge evidence verification. One extra Qwen call: 'do the passages support this answer?'"""
import math

from src import rag

PROMPT_JUDGE = (rag.ROOT / "configs" / "prompt_judge.txt").read_text()


def build_judge_prompt(question, passages, answer):
    block = "\n".join(f"[{i + 1}] {p}" for i, p in enumerate(passages))
    return (PROMPT_JUDGE.replace("{passages}", block)
            .replace("{question}", question).replace("{answer}", answer))


def p_no_from_tokens(tokens):
    """Score = P(no): exp(lp) if the first yes/no token is 'no', else 1 - exp(lp). 0.5 if no yes/no token."""
    for t in tokens:
        w = t["token"].strip().lower()
        if w in ("yes", "no"):
            p = math.exp(t["logprob"])
            return p if w == "no" else 1.0 - p
    return 0.5


def judge_record(rec):
    out = rag.generate_full(build_judge_prompt(rec["question"], rec["passages"], rec["ref"]["text"]),
                            temperature=0.0, seed=0)
    return {"d3c_judge": p_no_from_tokens(out["tokens"]), "t_d3c_ms": out["latency_ms"]}
