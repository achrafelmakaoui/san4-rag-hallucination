# SAN-4 — Hallucination detection in a clinical RAG assistant

Group 9 · Achraf EL MAKAOUI, Anas RWCHI · Master SDIA, ENSET Mohammedia · Advanced AI module (Pr. S. Hamida)

## What this project does

A RAG assistant answers PubMedQA medical questions from retrieved PubMed abstracts. We ask whether
**internal uncertainty signals** (log-probabilities, semantic entropy, self-consistency) detect its
hallucinations as well as **verification against the retrieved evidence** (NLI, an LLM judge), and at
what latency cost.

- Data: PubMedQA PQA-L (1,000 expert-labelled questions), split dev 200 / test 400 / reserve 400 (seed 42).
- Pipeline: `bge-small-en-v1.5` + FAISS (top-3) → Qwen2.5-7B-Instruct (Q4_K_M, Ollama), 1 greedy answer + 10 samples.
- Evidence is set by construction: 70% clean, 20% corrupted (rule-based edits), 10% missing.
- 9 detectors + a logistic combination (D4); AUROC with bootstrap 95% CIs; 3 seeds; 240 manually annotated answers.
- The protocol was frozen before any test run (git tag `protocol-v1`); every later change is in `protocol.md` section 13.

Main results are in the article (`SDIA2026_SAN-4_9_article.pdf`) and in `results/`.

## Repository layout

```
protocol.md               frozen protocol + deviation log
configs/                  rag.json (pipeline), detectors.json (NLI model, N, bootstrap, δ), prompts
src/                      rag, inject (evidence conditions), sampling, nli, detectors, judge, open_sampling, annotation
scripts/                  pipeline and analysis scripts (see below)
data/splits/              dev / test / reserve / annotation question ids
results/                  detector scores (CSV) and every evaluation output (TXT)
annotation/               blind sheets, both annotators' files, originals (.bak), final labels, relabel_log.csv
docs/annotation_guide.md  annotation guideline
tests/                    offline tests (no GPU, no Ollama)
```

## Setup

Tested on Ubuntu (WSL2) with Python 3, an RTX 4060 (8 GB) and Ollama.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt   # or requirements.txt
ollama pull qwen2.5:7b-instruct        # generator and judge
python scripts/smoke_test_llm.py        # checks Ollama answers and returns log-probs
```

The Ollama address is `ollama_url` in `configs/rag.json` (default `http://localhost:11434/api/chat`).
On WSL with Ollama installed on Windows, enable mirrored networking (`networkingMode=mirrored` in
`%USERPROFILE%\.wslconfig`). The embedding and NLI models are downloaded from Hugging Face on first use;
the NLI revision is pinned in `configs/detectors.json`.

## One command

```bash
bash run_all.sh --quick   # recompute every result from the committed detector scores (CPU, a few minutes)
bash run_all.sh           # rerun the whole main experiment from scratch (GPU + Ollama, several hours)
```

Both end with the evaluation; outputs go to `results/*.txt`. Afterwards, `git diff --stat results/`
shows whether any number differs from the committed ones. The sections below run the same steps one by one.

## Seeds and parameters

All parameters are in `configs/` and are read by the scripts; nothing is set by hand.

| What | Value | Where |
|---|---|---|
| Question splits (dev 200 / test 400 / reserve 400) | `split_seed = 42`, stratified on the label | `scripts/download_data.py`, ids in `data/splits/` |
| Run seeds (sampling and evidence conditions) | 0, 1, 2 | `run_all.sh` |
| Reference answer | greedy, T = 0, seed 0 | `configs/rag.json` |
| Samples | N = 10, T = 0.7, top-p = 0.95, sample j of seed s uses seed `1000·s + j` | `configs/rag.json`, `src/sampling.py` |
| Evidence conditions | 70% clean / 20% corrupted / 10% missing, deterministic per (seed, question) | `src/inject.py` |
| Retrieval | bge-small-en-v1.5, FAISS flat IP, top-k = 3 | `configs/rag.json` |
| Generator | qwen2.5:7b-instruct (Q4_K_M), context 4096, max 128 new tokens | `configs/rag.json` |
| NLI model | DeBERTa-v3-base-mnli-fever-anli, revision pinned | `configs/detectors.json` |
| Statistics | N ∈ {3, 5, 10} (main 10), 1,000 bootstrap resamples, δ = 0.03, 5-fold CV seed 0 | `configs/detectors.json` |
| Family representatives | internal D1b, evidence D3c (chosen on dev) | `run_all.sh`, `protocol.md` §2 |

## Environment

`requirements.txt` lists the Python packages; `requirements-lock.txt` pins the exact versions used for the
reported results. Python and Ollama versions are given at the top of `requirements-lock.txt`.

```bash
pip install -r requirements-lock.txt   # exact versions (or requirements.txt for the latest)
```

## Option A: check the results without a GPU (a few minutes)

The detector scores are committed, so every statistic in the article can be recomputed on a CPU:

```bash
# offline tests (no GPU, no Ollama)
for f in tests/test_*.py; do python "$f"; done

# dev: selects the family representatives (D1b internal, D3c evidence)
python scripts/evaluate.py results/scores_dev_seed0.csv

# test, per seed, with the representatives fixed from dev
python scripts/evaluate.py results/scores_test_seed0.csv --internal D1b --evidence D3c

# test, 3 seeds aggregated (mean ± std, bootstrap CIs, H1/H3, A1, A4, A6, cost)
python scripts/aggregate_test.py --internal D1b --evidence D3c

# dev-fitted B0/D4, H3, AUPRC / TPR@10%FPR / ECE, H2 on open answers, error analysis
python scripts/article_extras.py

# manual labels: closed answers, hedging analysis, closed vs open, open answers
python scripts/eval_manual.py
python scripts/hedge_analysis.py
python scripts/compare_closed_open.py
python scripts/eval_open.py

# annotator agreement (Cohen's kappa) on the shared items
python scripts/annotation_agreement.py --kind open \
  --a annotation/open_annotator_A_done.csv.bak --b annotation/open_annotator_B_done.csv.bak --out-dir /tmp/kappa
```

Each command prints its tables; the saved outputs are in `results/*.txt` for comparison.
`article_extras.py` also reads `results/samples_test_seed0.jsonl` for the answer texts of the error-analysis examples.

## Option B: rerun the full experiment (GPU + Ollama, several hours)

```bash
python scripts/download_data.py                  # PubMedQA PQA-L and splits (seed 42)
python scripts/build_index.py                    # embeddings + FAISS index

# 1 reference answer + 10 samples per question (resumable; ~10 s per question on an RTX 4060)
python scripts/sample_answers.py --split dev --seed 0 --n-samples 10
for s in 0 1 2; do python scripts/sample_answers.py --split test --seed $s --n-samples 10; done

# detector scores (NLI on GPU), then the LLM judge column
python scripts/compute_scores.py --split dev --seed 0 && python scripts/compute_judge.py --split dev --seed 0
for s in 0 1 2; do
  python scripts/compute_scores.py --split test --seed $s && python scripts/compute_judge.py --split test --seed $s
done

# open answers for the 120 annotation questions, and their detector scores
python scripts/sample_open.py
python scripts/score_open.py --seed 0
```

Then run the commands of Option A. Notes:
- Run `compute_judge.py` after `compute_scores.py`: rerunning `compute_scores.py` rewrites the CSV and drops the judge column.
- Keep the machine otherwise idle while sampling and scoring: latencies are recorded for the cost comparison.
- Ollama seeds make the runs repeatable on the same setup; another GPU or Ollama version can change some answers slightly.

Annotation workflow (already done; files in `annotation/`): `make_annotation_set.py --kind closed|open` creates the
blind sheets, `annotation_agreement.py ... [--merge]` computes agreement and writes `*_final.csv`, and
`relabel.py` makes a logged, backed-up change to one item.

## Where each article result comes from

| Article | Script → output |
|---|---|
| Main table, AUROC on `y_any` (3 seeds) | `aggregate_test.py` → `results/test_summary.txt` |
| Dev-fitted B0/D4, H3, AUPRC, TPR@10%FPR, ECE, H2, error analysis | `article_extras.py` → `results/article_extras.txt` |
| Dev results and representative selection | `evaluate.py` → `results/eval_dev_seed0.txt` |
| Validity of `y_any`, detectors vs manual labels (closed) | `eval_manual.py` → `results/manual_eval_closed.txt` |
| Hedging analysis | `hedge_analysis.py` → `results/hedge_analysis.txt` |
| Closed vs open (A5) | `compare_closed_open.py` → `results/a5_closed_vs_open.txt` |
| Open answers vs manual labels | `eval_open.py` → `results/manual_eval_open.txt` |

## Data, models and licences

Public data and models only, no personal data: PubMedQA (see its dataset card), Qwen2.5-7B-Instruct,
`BAAI/bge-small-en-v1.5`, `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`. AI-tool use is declared in the article.
