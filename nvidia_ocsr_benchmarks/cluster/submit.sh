#!/usr/bin/env bash
# Submit the experiment from the repo root:  bash nvidia_ocsr_benchmarks/cluster/submit.sh [variant ...]
# prep -> (train -> eval) per variant, one node per training run; `full` also waits on prep_full.
# Variants default to: control sft_real sft_real_wildmol full.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source nvidia_ocsr_benchmarks/cluster/env.sh
LOGS="$GLYPH_DATA_ROOT/logs"
mkdir -p "$LOGS"
D=nvidia_ocsr_benchmarks/cluster
if (( $# )); then variants=("$@"); else variants=(control sft_real sft_real_wildmol full); fi
prep=$(sbatch --parsable --output="$LOGS/prep-%j.log" "$D/prep.sbatch")
echo "prep $prep"
for v in "${variants[@]}"; do
  dep="afterok:$prep"
  if [[ "$v" == full ]]; then
    full=$(sbatch --parsable --dependency="$dep" --output="$LOGS/prep-full-%j.log" "$D/prep_full.sbatch")
    echo "prep_full $full"
    dep="$dep:$full"
  fi
  tr=$(sbatch --parsable --dependency="$dep" --export=ALL,VARIANT="$v" \
    --job-name="ocsr-r3-train-$v" --output="$LOGS/train-$RUN_PREFIX-$v-%j.log" "$D/train.sbatch")
  ev=$(sbatch --parsable --dependency=afterok:"$tr" --export=ALL,VARIANT="$v" \
    --output="$LOGS/eval-$RUN_PREFIX-$v-%j.log" "$D/eval.sbatch")
  echo "train $v $tr -> eval $ev"
done
