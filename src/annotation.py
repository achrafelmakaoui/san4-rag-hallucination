"""Annotation set selection and blinded sheets (no condition, no detector scores shown)."""
import csv
import random

ALLOCATION = {"clean": 50, "corrupted": 40, "missing": 30}  # 120 questions
N_DOUBLE, N_EACH = 30, 45  # per answer kind: 30 double-annotated + 45 single for A + 45 single for B
COLUMNS = ["item_id", "question", "expert_label", "expert_conclusion", "passages_shown", "model_answer",
           "factual_error", "unsupported_claim", "error_type", "comment"]


def stratum(condition):
    return "clean" if condition in ("clean", "corrupted_failed") else condition


def choose_ids(records, split_seed=42, allocation=ALLOCATION):
    rng = random.Random(split_seed)
    by = {k: sorted(r["id"] for r in records if stratum(r["condition"]) == k) for k in allocation}
    ids = []
    for k, n in allocation.items():
        ids += rng.sample(by[k], min(n, len(by[k])))
    order = ids[:]
    rng.shuffle(order)
    return sorted(ids), order


def split_order(order):
    """First 30 -> both annotators; next 45 -> A only; next 45 -> B only."""
    return {"A": order[:N_DOUBLE] + order[N_DOUBLE:N_DOUBLE + N_EACH],
            "B": order[:N_DOUBLE] + order[N_DOUBLE + N_EACH:N_DOUBLE + 2 * N_EACH]}


def sheet_rows(recs_by_id, ids, kind):
    rows = []
    for qid in ids:
        r = recs_by_id[qid]
        passages = "\n\n".join(f"[{i + 1}] {p}" for i, p in enumerate(r["passages"]))
        rows.append({"item_id": f"{qid}_{kind}", "question": r["question"],
                     "expert_label": r.get("gold", r.get("expert_label")),
                     "expert_conclusion": r.get("long_answer", ""),
                     "passages_shown": passages, "model_answer": r["ref"]["text"],
                     "factual_error": "", "unsupported_claim": "", "error_type": "", "comment": ""})
    return rows


def write_sheet(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
