# Experimental Protocol — SAN-4

**Project:** Hallucination detection in a clinical RAG assistant
**Course:** Advanced AI, Master SDIA (2nd year), ENSET Mohammedia: Pr. S. Hamida
**Group:** Achraf El Makaoui, Anas Rwchi
**Status:** DRAFT v0.1, to be frozen with git tag `protocol-v1` BEFORE any test-set run.
Any change after the freeze goes into the *Deviation log* (section 12), never silently into this text.

---

## 1. Research question

> On closed and open medical questions, do internal uncertainty signals (semantic entropy, self-consistency) detect hallucinations of a clinical RAG pipeline as well as verification against the retrieved evidence, and what is the latency cost of each?

## 2. Hypotheses and decision rules (falsifiable)

Equivalence margin: **δ = 0.03 AUROC**, fixed in advance.

| ID | Hypothesis | Rule to confirm | Rule to reject |
|----|-----------|-----------------|----------------|
| H1 | On **closed** questions, the best internal signal is equivalent to evidence verification | mean AUROC gap ≤ δ and the 95% bootstrap CI of the gap lies within [−δ, +δ] | evidence verification better by > δ with CI excluding 0 |
| H2 | On **open** questions, evidence verification beats internal signals | mean gap > δ, CI excluding 0 | gap ≤ δ |
| H3 | Combining internal and evidence signals beats the best single detector | combined AUROC higher by more than the seed std, CI excluding 0 | no gain beyond noise |

If the CI straddles the margin, the honest answer is "inconclusive at this sample size". A result inside the noise is not reported as a gain.

## 3. Pipeline under study

| Component | Choice (fixed) |
|-----------|----------------|
| Corpus | PubMedQA contexts (abstracts) + a small public guidelines/leaflet set. **TODO: pick and list 1–2 sources with licenses.** |
| Retriever | `bge-small-en-v1.5` embeddings + FAISS, cosine, **top-k = 3** (ablated) |
| Generator | **Qwen2.5-7B-Instruct, Q4_K_M** via llama.cpp (logprobs needed). Fallback: Llama-3.1-8B-Instruct Q4_K_M. One model only. |
| Prompt | One fixed template: question + retrieved passages + "answer using only the passages"; versioned in `configs/prompt.txt` |
| Decoding | Reference answer: greedy (T = 0). Samples for uncertainty: T = 0.7, top-p = 0.95, max 128 new tokens |
| Hardware | Ryzen 7 5700X, RTX 4060 8 GB, 32 GB RAM (reported in the article) |

## 4. Data and splits

- **Closed set:** PubMedQA labeled subset (PQA-L, yes/no/maybe with expert labels). Gold = the expert label.
- **Open set:** the same questions, answered free-form. Reference = the PubMedQA long answer (conclusion). Used for annotation, not for automatic labeling.
- **MedQA** (multiple choice) is a secondary closed set, run only if time allows.
- **Splits** (fixed with `split_seed = 42`, saved as ID lists in `data/splits/`):
  - **dev:** 200 questions. Used to tune thresholds, logistic baselines, calibration, and the combiner.
  - **test:** 400 questions. Used **once** per final configuration.
- Licenses and citations for every dataset and model are listed in the README. Data is not redistributed; scripts download and prepare it.

## 5. Ground truth for "hallucination"

Two labels are kept separate on purpose:

- **Factual error:** the answer contradicts the gold label or the reference (primary target of detection).
- **Unfaithfulness:** a claim in the answer is not supported by, or contradicts, the retrieved passages.

**Manual annotation:** 240 test answers (120 closed, 120 open), stratified by injected/not injected and by correct/incorrect final answer.
- Two annotators (the two authors) label independently using a written guideline (`docs/annotation_guide.md`).
- The first 60 answers are double-annotated; we report Cohen's κ, then resolve disagreements by discussion.
- Closed questions outside the annotated sample use the automatic label (answer ≠ gold). We report agreement between automatic and manual labels on the overlap.

**Calibrated error injection** (three conditions, assigned per seed):
1. **Clean:** the retrieved passage is used as is.
2. **Corrupted evidence (20% of queries):** a rule-based edit of the retrieved passage (swap yes/no polarity of the conclusion, change a number/dose, swap a drug name).
3. **Missing evidence (10% of queries):** the relevant passage is removed from the context.

Note: when the model follows corrupted evidence, the answer is factually wrong but faithful to the context. This is the exact condition where the two detector families should disagree, so it is analysed separately.

## 6. Baselines and detectors

| ID | Method | Tuning (dev only) |
|----|--------|-------------------|
| B0 | **Honest simple baseline:** logistic regression on trivial features (answer length, top retrieval score, mean retrieval score) | regularization C by 5-fold CV on dev |
| B1 | Mean and minimum token log-probability of the reference answer | none; direction of the score fixed in advance |
| D1 | **Semantic entropy** (discrete): N samples, clustered by bidirectional NLI entailment, entropy of cluster frequencies | N = 5 for the main run; NLI model fixed |
| D2 | **Self-consistency:** closed = majority-vote agreement rate; open = mean pairwise NLI-entailment agreement among samples | same N |
| D3 | **Evidence verification:** split the answer into sentences/claims, NLI entailment against each retrieved passage (max over passages), aggregate by min and mean | aggregation rule chosen on dev |
| D4 | **Combination:** logistic regression on [D1, D2, D3] | C by 5-fold CV on dev |

- NLI model: a DeBERTa-v3 NLI checkpoint (e.g. `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`), pinned by revision hash. **TODO: confirm and pin.**
- All scores are oriented so that higher = more likely hallucination.

## 7. Metrics

- **Primary:** AUROC of detection (hallucination = positive class).
- **Secondary:** AUPRC, TPR at 10% FPR, ECE (after Platt scaling fitted on dev), factual precision of the pipeline itself.
- **Cost:** latency per query (ms, detector only and end to end), number of extra LLM calls, peak VRAM. Measured on the same machine, same batch settings.

## 8. Seeds, variability and statistics

- Seeds **{0, 1, 2}**. A seed controls: sampling randomness, which queries receive injected errors, and the stratified annotation sample draw. The data split does **not** change with the seed.
- All results are reported as **mean ± std over 3 seeds**.
- AUROC differences between detectors get a **paired bootstrap 95% CI** over questions (1000 resamples). With about 240 annotated answers, CIs will be wide (roughly ±0.05); this is stated as a limit, not hidden.
- For efficiency, sample 10 answers per question once and use subsets for N = 3 and N = 5.

## 9. Ablations (planned now)

| # | Factor | Levels |
|---|--------|--------|
| A1 | Samples for D1/D2 | N ∈ {3, 5, 10} |
| A2 | Retrieved passages | top-k ∈ {1, 3, 5} |
| A3 | Retrieval | no retrieval vs. RAG |
| A4 | Evidence quality | clean vs. corrupted vs. missing |
| A5 | Question type | closed vs. open |
| A6 | Detector set | D1, D2, D3 alone vs. D4 combined |

If time is short, cut in this order: MedQA, A5 on open questions, A2. Never cut B0, 3 seeds, or error analysis.

## 10. Error analysis

For each detector, collect false negatives and false positives on the annotated sample and label them with a typology (initial categories, to be refined by the data):
- confident wrong answer
- correct but unsupported by evidence
- retrieval failure
- subtle numeric / dose error
- followed corrupted evidence

Report counts per category per detector, plus 2–3 concrete examples each.

## 11. Reproducibility and ethics

- Versioned repository, pinned environment (`requirements.txt` or `environment.yml`, plus the exact model file hashes), all parameters in `configs/`, seeds recorded in each run's output.
- **One command** (`make all` or `bash run.sh`) reruns the main experiment from raw data download to final tables and figures.
- No personal data is used. Only public datasets whose licenses allow research use.
- Use of AI assistants is declared in a dedicated short section of the article, with the tasks they were used for. The authors remain responsible for all content.

## 12. Deviation log

| Date | Change | Reason |
|------|--------|--------|
| | | |
