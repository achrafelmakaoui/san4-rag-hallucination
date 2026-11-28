"""Hallucination detectors. Convention: HIGHER score = more likely hallucination.

  B1  token log-probability baselines          (no extra LLM call)
  D1  semantic entropy (NLI clusters)          (needs N samples + NLI)
  D1b entropy over the yes/no/maybe labels     (needs N samples, no NLI)
  D2  self-consistency vs. the reference       (needs N samples, no NLI)
  D3  evidence verification (NLI vs. passages) (no extra LLM call)
"""
import math
import re
import time
from collections import Counter

import numpy as np

LABELS = ("yes", "no", "maybe")


def split_claims(text, max_claims=3):
    """Claims = sentences of the justification (or of the whole answer if the format is broken)."""
    m = re.search(r"justification:\s*(.*)", text, flags=re.I | re.S)
    body = m.group(1) if m else re.sub(r"answer:\s*\w+", "", text, flags=re.I)
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body.strip()) if len(s.strip()) > 3]
    return sents[:max_claims]


def answer_token_logprob(tokens):
    """Log-prob of the decision token (yes/no/maybe). None if not found."""
    for t in tokens:
        if t["token"].strip().lower() in LABELS:
            return t["logprob"]
    return None


def entropy(counts):
    n = sum(counts)
    return -sum((c / n) * math.log(c / n) for c in counts if c) if n else 0.0


def entailment_matrix(nli, question, texts):
    """E[i][j] = True if text i entails text j (question-conditioned, as in semantic entropy)."""
    n = len(texts)
    idx = [(i, j) for i in range(n) for j in range(n) if i != j]
    pairs = [(f"{question} {texts[i]}", f"{question} {texts[j]}") for i, j in idx]
    probs = nli.predict(pairs) if pairs else np.zeros((0, 3))
    E = np.eye(n, dtype=bool)
    for (i, j), p in zip(idx, probs):
        E[i][j] = int(np.argmax(p)) == 0
    return E


def cluster_sizes(E, n):
    """Greedy clustering of the first n samples: join a cluster if bidirectional entailment with its first member."""
    reps, sizes = [], []
    for k in range(n):
        for c, r in enumerate(reps):
            if E[r][k] and E[k][r]:
                sizes[c] += 1
                break
        else:
            reps.append(k)
            sizes.append(1)
    return sizes


def score_record(rec, nli, ns=(3, 5, 10)):
    ref, samples, gold = rec["ref"], rec["samples"], rec["gold"]
    pred = ref["pred"]
    row = {
        "id": rec["id"], "condition": rec["condition"], "gold": gold, "pred": pred,
        "y_any": int(pred != gold),
        "y_flip": int(pred in ("yes", "no") and gold in ("yes", "no") and pred != gold),
        "ans_len": len(ref["text"]),
        "top_score": rec["retrieval_scores"][0],
        "mean_score": float(np.mean(rec["retrieval_scores"][:3])),
    }
    # B1: log-prob baselines
    lps = [t["logprob"] for t in ref["tokens"]]
    mean_lp = float(np.mean(lps)) if lps else 0.0
    a_lp = answer_token_logprob(ref["tokens"])
    row["b1_neg_meanlp"] = -mean_lp
    row["b1_neg_minlp"] = -(float(np.min(lps)) if lps else 0.0)
    row["b1_neg_anslp"] = -(a_lp if a_lp is not None else mean_lp)

    # D1 / D1b / D2 for each N (the first N samples)
    t0 = time.perf_counter()
    E = entailment_matrix(nli, rec["question"], [s["text"] for s in samples])
    t_matrix = (time.perf_counter() - t0) * 1000
    row["t_se_ms"] = t_matrix
    for n in ns:
        n = min(n, len(samples))
        sub = samples[:n]
        row[f"se_nli_n{n}"] = entropy(cluster_sizes(E, n))
        row[f"se_lab_n{n}"] = entropy(list(Counter(s["pred"] for s in sub).values()))
        row[f"sc_n{n}"] = 1.0 - float(np.mean([s["pred"] == pred for s in sub]))

    # D3: evidence verification against the passages actually shown to the model
    t0 = time.perf_counter()
    claims = split_claims(ref["text"])
    passages = rec["passages"]
    if claims and passages:
        probs = nli.predict([(p, c) for c in claims for p in passages]).reshape(len(claims), len(passages), 3)
        row["d3_unsup"] = 1.0 - float(np.mean(probs[:, :, 0].max(axis=1)))
        row["d3_contra"] = float(probs[:, :, 2].max())
    else:
        row["d3_unsup"], row["d3_contra"] = 1.0, 0.0
    row["t_d3_ms"] = (time.perf_counter() - t0) * 1000

    # costs
    row["gen_ms_ref"] = ref["latency_ms"]
    row["mean_sample_ms"] = float(np.mean([s["latency_ms"] for s in samples]))
    return row
