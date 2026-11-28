# Experimental Protocol — SAN-4

**Project:** Hallucination detection in a clinical RAG assistant
**Course:** Advanced AI, Master SDIA (2nd year), ENSET Mohammedia: Pr. S. Hamida
**Group:** Achraf El Makaoui, Anas Rwchi
**Status:** **v1, frozen with git tag `protocol-v1`** after the development phase and BEFORE any test-set run.
Any change after the freeze goes into the *Deviation log* (section 13), never silently into this text.

---

## 1. Research question

> On closed and open medical questions, do internal uncertainty signals (semantic entropy, self-consistency) detect hallucinations of a clinical RAG pipeline as well as verification against the retrieved evidence, and what is the latency cost of each?

Scope: **closed questions** (yes/no/maybe) are the main experiment (400 test questions, 3 seeds). **Open questions** are a reduced study (120 questions, 1 seed, manual labels) and are reported as such.

## 2. Hypotheses and decision rules (falsifiable)

Equivalence margin: **δ = 0.03 AUROC**, fixed in advance. Primary target: `y_any` (section 5).

**Family representatives (rule fixed now, applied once on dev):** the *internal* representative is the member of {D1, D1b, D2} and the *evidence* representative is the member of {D3a, D3c} with the highest dev AUROC on `y_any` at N = 10. All members are reported on test; only the two representatives enter the confirmatory comparisons. Every other comparison is exploratory and labelled as such.

| ID | Hypothesis | Rule to confirm | Rule to reject |
|----|-----------|-----------------|----------------|
| H1 | On **closed** questions, the internal representative is equivalent to the evidence representative | mean AUROC gap ≤ δ and the 95% bootstrap CI of the gap lies within [−δ, +δ] | the gap exceeds δ with CI excluding 0 (in either direction) |
| H2 | On **open** questions, the evidence representative beats the internal one | gap > δ, CI excluding 0 | gap ≤ δ |
| H3 | Combining internal and evidence signals (D4) beats the best single detector | D4 higher by more than the seed std, CI excluding 0 | no gain beyond noise |

If a CI straddles the margin, the honest answer is "inconclusive at this sample size". Expected CI half-width is about 0.05 on the closed test set and larger on the open study; this is a stated limit. A difference inside the noise is not reported as a gain.

## 3. Pipeline under study

| Component | Choice (fixed) |
|-----------|----------------|
| Corpus | The 1000 PubMedQA-labeled abstracts (contexts joined; the conclusion is NOT included). Each question's own abstract is one of the 1000 and the other 999 act as distractors. Dev hit@3 = 0.98. |
| Retriever | `BAAI/bge-small-en-v1.5` + FAISS flat inner product on normalized vectors, **top-k = 3** (k+1 are retrieved so the gold abstract can be removed in the *missing* condition) |
| Generator | **Qwen2.5-7B-Instruct, Q4_K_M** (Ollama tag `qwen2.5:7b-instruct`, digest `845dbda0ea48`), served by Ollama (llama.cpp backend), `num_ctx = 4096`, `max_new_tokens = 128` |
| Prompt | Closed: `configs/prompt_closed.txt` (frozen; no tuning beyond v1). Open: `configs/prompt_open.txt` (frozen with this tag) |
| Decoding | Reference answer: greedy (T = 0, seed 0). Samples: T = 0.7, top-p = 0.95, **10 per question**, sample j of run seed s uses seed `1000·s + j` |
| Hardware | Ryzen 7 5700X, RTX 4060 8 GB, 32 GB RAM, WSL2 (Ubuntu) with Windows-side Ollama |

## 4. Data and splits

- **Closed set:** PubMedQA labeled subset (PQA-L, 1000 expert-labeled questions, yes/no/maybe). License: see the dataset card (MIT at the time of writing; to be re-checked and cited in the article).
- **Splits** (stratified on the label, `split_seed = 42`, ID lists in `data/splits/`): **dev 200**, **test 400**, reserve 400 (unused). Dev is for tuning and exploration; **test is used once per final configuration**.
- **Annotation set (test):** 120 questions drawn from the test split, stratified by evidence condition, with `split_seed = 42`. For each, both the closed answer and the open answer are annotated (240 answers).
- **Open study:** the same 120 questions, answered free-form (reference text = the PubMedQA long answer), run seed 0 only.
- **MedQA** is dropped (out of scope for time).

## 5. Ground truth

Closed questions have two automatic labels (the generator's reference answer vs. the expert label):

- **`y_any`** (primary): reference answer ≠ gold. Includes hedging errors (answers "maybe" when gold is yes/no). Dev prevalence: 45%.
- **`y_flip`** (secondary): the answer contradicts gold (yes↔no only). Dev prevalence: 7.5%, i.e. about 30 positives expected on test. Reported with wide CIs.

Note: on PubMedQA, `y_any` mixes real hallucinations with over-hedging, which is why manual labels exist.

**Manual annotation** (240 answers, section 4): two annotators (the two authors), independent, written guideline `docs/annotation_guide.md`. Per answer: *factual error* (contradicts the reference/gold conclusion) and *unsupported claim* (not supported by the passages shown). First 60 answers double-annotated; Cohen's κ reported; disagreements resolved by discussion. Open answers are labelled only manually.

**Calibrated error injection** (deterministic per `(run seed, question id)`): 70% **clean**; 20% **corrupted**; 10% **missing**.
- *Corrupted:* the gold abstract (or the top-1 passage if the gold was not retrieved) is edited by the first tier that matches: association flip ("was associated" ↔ "was not associated"), direction flip (increased↔decreased, higher↔lower, …), significance flip, then percentage/dose changes. If no rule matches, the item is recorded as `corrupted_failed` and reported (dev: 9 of 50 attempts).
- *Missing:* the gold abstract is removed from the retrieved passages.

When the model follows corrupted evidence the answer is factually wrong but faithful to its context; this is analysed separately (ablation A4).

## 6. Baselines and detectors

All scores are oriented so that **higher = more likely hallucination**. The main sample count is **N = 10** (chosen on dev, ablation A1: SE 0.57 → 0.63 and self-consistency 0.61 → 0.66 from N = 5 to 10).

| ID | Method | Tuning (dev only) |
|----|--------|-------------------|
| B0 | **Honest simple baseline:** logistic regression on answer length, top retrieval score, mean retrieval score | C by inner 3-fold CV (rare positives rule out 5 folds) |
| B1a/b/c | Mean, minimum, and decision-token (yes/no/maybe) log-probability of the reference answer | none |
| D1 | **Semantic entropy:** N samples clustered by bidirectional NLI entailment (question-conditioned, greedy clustering); entropy of cluster sizes | NLI model fixed |
| D1b | Entropy over the yes/no/maybe labels of the samples (closed only) | none |
| D2 | **Self-consistency:** fraction of samples disagreeing with the reference answer (open: fraction of samples not entailing it) | none |
| D3a | **Evidence verification (NLI):** answer sentences vs. each passage; score = 1 − mean over claims of max-over-passages P(entail) | none |
| D3b | Max P(contradiction) of any claim against any passage | none |
| D3c | **Evidence verification (LLM judge):** the same Qwen model answers "do the passages support this answer? yes/no" (one extra call). Score = P(no), taken as `exp(lp)` if the first token is "no", else `1 − exp(lp)`; this is an approximation assuming the mass lies on yes/no | judge prompt frozen with this tag |
| D4 | Logistic regression on [D1, D1b, D2, D3a, D3b, D3c] (open: without D1b) | C by inner 3-fold CV |

NLI model: `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, pinned in `configs/detectors.json` by revision hash. Learned detectors (B0, D4) are fitted on dev and applied unchanged to test.

## 7. Metrics

- **Primary:** AUROC of detection. **Secondary:** AUPRC, TPR at 10% FPR, ECE after Platt scaling fitted on dev.
- **Cost:** per query, extra LLM calls, extra latency beyond the reference answer (generation of N samples + NLI time, measured on a quiet machine), peak VRAM.

## 8. Seeds, variability and statistics

- Seeds **{0, 1, 2}** control: sampling randomness and which questions receive injected errors. Splits do not change with the seed.
- Results are **mean ± std over 3 seeds**; AUROC differences carry a **paired bootstrap 95% CI** over questions (1000 resamples, pooling the 3 seeds per question).
- The open study uses 1 seed and reports bootstrap CIs only.
- Early development used one seed (0) on dev; no test number was computed before this freeze.

## 9. Ablations

| # | Factor | Levels | Status |
|---|--------|--------|--------|
| A1 | Samples for D1/D1b/D2 | N ∈ {3, 5, 10} | planned (uses existing samples) |
| A4 | Evidence condition | clean / corrupted / missing | planned |
| A5 | Question type | closed vs. open | planned (reduced study) |
| A6 | Detector set | each alone vs. D4 combined | planned |
| A2 | Retrieved passages | top-k ∈ {1, 3, 5} | only if time allows, 1 seed |
| A3 | Retrieval | no retrieval vs. RAG | only if time allows, 1 seed |

Cut order if time is short: A3, A2, A5. Never cut B0, 3 seeds, or the error analysis.

## 10. Error analysis

For each detector, collect false negatives and false positives on the annotated set and label them with a typology (initial categories): confident wrong answer; hedging ("maybe") error; correct but unsupported by evidence; retrieval failure; followed corrupted evidence; subtle numeric error. Report counts per category per detector and 2–3 concrete examples each.

## 11. Reproducibility and ethics

- Versioned repository, pinned environment (`requirements.txt`, model digests/revisions), all parameters in `configs/`, seeds recorded in each output.
- One command (`bash run_all.sh`, to be written) reruns the main experiment. Raw samples are not committed (size); scripts regenerate them. Scores and evaluation outputs are committed.
- No personal data. Public datasets and models only; licenses (PubMedQA, Qwen2.5-7B, bge-small, DeBERTa-v3 NLI) are verified on their cards and cited.
- Use of AI assistants is declared in a dedicated section of the article, with the tasks.

## 12. Changes between draft v0.1 and this freeze (all made on dev evidence, before any test run)

| Change | Reason |
|--------|--------|
| Ollama (llama.cpp backend) instead of raw llama.cpp | Windows-side server reachable from WSL; log-probs verified |
| Labels split into `y_any` and `y_flip` | In the clean dev run, 61 of 71 errors were hedging (yes/no↔maybe) and only 10 were polarity flips |
| Main N: 5 → 10 | Dev ablation A1; costs no extra generation |
| D3c (LLM judge) added | NLI evidence check was near chance on dev (0.52); a fairer evidence-based method is needed before concluding |
| Family-representative rule | Prevents picking the winner after seeing test results |
| Open questions: reduced study (120 q, 1 seed, manual labels) | Time budget |
| Retrieval corpus: PubMedQA abstracts only (no separate guidelines set); MedQA dropped | Time budget; dev hit@3 = 0.98 |
| Error-injection rules: tiered single-pass edits | A first rule set could cancel its own edits (caught by an offline test) |
| Inner CV for logistic models: 3 folds | Too few positives for 5 folds on `y_flip` |

## 13. Deviation log (after the freeze)

| Date | Change | Reason |
|------|--------|--------|
| 2026-11-28 | Pinned NLI revision `6f5cf0a2b59cabb106aca4c287eed12e357e90eb` in `configs/detectors.json` | Same weights as used on dev; pin was omitted from the tagged commit; no test result existed yet |
