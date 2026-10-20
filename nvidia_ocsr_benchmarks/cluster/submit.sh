#!/usr/bin/env bash
# Usage, from the repo root: bash nvidia_ocsr_benchmarks/cluster/submit.sh [variant ...]
# Submits one prep job for all variants, then per variant a training run (one node) followed by its eval.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source nvidia_ocsr_benchmarks/cluster/env.sh
logs="$GLYPH_DATA_ROOT/logs"
d=nvidia_ocsr_benchmarks/cluster
mkdir -p "$logs"
if (( $# )); then variants=("$@"); else variants=(control sft_real sft_real_wildmol full); fi

prep=$(sbatch --parsable --export=ALL,VARIANTS="${variants[*]}" --output="$logs/prep-%j.log" "$d/prep.sbatch")
echo "prep $prep"
for v in "${variants[@]}"; do
  train=$(sbatch --parsable --dependency=afterok:"$prep" --export=ALL,VARIANT="$v" --job-name="ocsr-r3-train-$v" \
    --output="$logs/train-$v-%j.log" "$d/train.sbatch")
  eval=$(sbatch --parsable --dependency=afterok:"$train" --export=ALL,VARIANT="$v" \
    --output="$logs/eval-$v-%j.log" "$d/eval.sbatch")
  echo "train $v $train -> eval $eval"
done
