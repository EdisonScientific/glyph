#!/usr/bin/env bash
# Submit the whole experiment from the repo root:  bash nvidia_ocsr_benchmarks/cluster/submit.sh
# prep -> {eval released} + 3 x (train -> eval), one node per training run.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source nvidia_ocsr_benchmarks/cluster/env.sh
LOGS="$GLYPH_DATA_ROOT/logs"
mkdir -p "$LOGS"
D=nvidia_ocsr_benchmarks/cluster
prep=$(sbatch --parsable --output="$LOGS/prep-%j.log" "$D/prep.sbatch")
echo "prep $prep"
ev=$(sbatch --parsable --dependency=afterok:"$prep" --export=ALL,VARIANT=released \
  --output="$LOGS/eval-released-%j.log" "$D/eval.sbatch")
echo "eval released $ev"
for v in control sft_real sft_real_wildmol; do
  tr=$(sbatch --parsable --dependency=afterok:"$prep" --export=ALL,VARIANT="$v" \
    --job-name="ocsr-r3-train-$v" --output="$LOGS/train-$v-%j.log" "$D/train.sbatch")
  ev=$(sbatch --parsable --dependency=afterok:"$tr" --export=ALL,VARIANT="$v" \
    --output="$LOGS/eval-$v-%j.log" "$D/eval.sbatch")
  echo "train $v $tr -> eval $ev"
done
