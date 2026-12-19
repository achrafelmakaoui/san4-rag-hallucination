#!/usr/bin/env bash
# One command for the main experiment of SAN-4 (group 9).
#
#   bash run_all.sh          full run: data, index, sampling (dev + test seeds 0-2), detector scores,
#                            LLM judge, open answers, then every evaluation.  Needs a GPU + Ollama (several hours).
#   bash run_all.sh --quick  evaluation only, from the committed detector scores.  CPU only, a few minutes.
#
# Every output is written to results/*.txt; after a run, `git diff --stat results/` shows whether
# anything differs from the committed numbers.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs results

MODE="${1:-full}"
REP="--internal D1b --evidence D3c"   # family representatives, fixed on dev by the protocol rule
SEEDS="0 1 2"

if [ "$MODE" != "--quick" ]; then
  echo "== [1/5] check Ollama, data, index"
  python scripts/smoke_test_llm.py
  python scripts/download_data.py
  python scripts/build_index.py

  echo "== [2/5] dev: sampling, scores, judge"
  python scripts/sample_answers.py --split dev --seed 0 --n-samples 10
  python scripts/compute_scores.py --split dev --seed 0
  python scripts/compute_judge.py  --split dev --seed 0

  echo "== [3/5] test: sampling, scores, judge for seeds $SEEDS"
  for s in $SEEDS; do
    python scripts/sample_answers.py --split test --seed "$s" --n-samples 10
    python scripts/compute_scores.py --split test --seed "$s"
    python scripts/compute_judge.py  --split test --seed "$s"
  done

  echo "== [4/5] open answers for the 120 annotated questions"
  python scripts/sample_open.py
  python scripts/score_open.py --seed 0
fi

echo "== [5/5] evaluation"
python scripts/evaluate.py results/scores_dev_seed0.csv | tee results/eval_dev_seed0.txt
for s in $SEEDS; do
  python scripts/evaluate.py "results/scores_test_seed$s.csv" $REP | tee "results/eval_test_seed$s.txt"
done
python scripts/aggregate_test.py $REP | tee results/test_summary.txt
python scripts/eval_manual.py         | tee results/manual_eval_closed.txt
python scripts/hedge_analysis.py      | tee results/hedge_analysis.txt
python scripts/compare_closed_open.py | tee results/a5_closed_vs_open.txt
python scripts/eval_open.py           | tee results/manual_eval_open.txt
if [ -f results/samples_test_seed0.jsonl ]; then
  python scripts/article_extras.py    | tee results/article_extras.txt
else
  echo "skip article_extras.py: results/samples_test_seed0.jsonl is missing (created by the full run)"
fi

echo "== done. Compare with the committed outputs: git diff --stat results/"
