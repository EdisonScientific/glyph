#!/usr/bin/env bash
#SBATCH --job-name=ocsr-r3-eval
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
# R1-R3 (NVIDIA scoring) and USPTO-5719 for one checkpoint. VARIANT=released scores the published weights.
set -euo pipefail
source nvidia_ocsr_benchmarks/cluster/env.sh
: "${VARIANT:?set VARIANT=released|control|sft_real|sft_real_wildmol|full}"
if [[ "$VARIANT" == released ]]; then
  NAME=released CKPT=EdisonScientific/OCSRGlyph
else
  NAME="${RUN_PREFIX}-${VARIANT}" CKPT="$GLYPH_DATA_ROOT/checkpoints/ocsr/${RUN_PREFIX}-${VARIANT}/step100000.pth"
fi
OUT="$GLYPH_DATA_ROOT/eval_out/$NAME"
mkdir -p "$OUT"
date -u; hostname; git rev-parse HEAD; echo "checkpoint=$CKPT"
.venv/bin/python nvidia_ocsr_benchmarks/eval_ocsrglyph.py --checkpoint "$CKPT" --name "$NAME" --data "$BENCH_DIR" \
  | tee "$OUT/r1_r3.txt"
.venv/bin/glyph ocsr eval --checkpoint "$CKPT" --batch-size 64 \
  --per-row-out "$OUT/uspto5719_perrow.jsonl" --output "$OUT/uspto5719.json"
date -u; echo OCSR_R3_EVAL_COMPLETE
