#!/usr/bin/env bash
#SBATCH --job-name=ocsr-r3-eval
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
set -euo pipefail
source nvidia_ocsr_benchmarks/cluster/env.sh
hostname; git rev-parse HEAD

# The checkpoint to score: the published weights for VARIANT=released, else the run's final step
if [[ "$VARIANT" == released ]]; then
  name=released ckpt=EdisonScientific/OCSRGlyph
else
  name="$RUN_PREFIX-$VARIANT" ckpt="$GLYPH_DATA_ROOT/checkpoints/ocsr/$RUN_PREFIX-$VARIANT/step100000.pth"
fi
out="$GLYPH_DATA_ROOT/eval_out/$name"
mkdir -p "$out"

# R1-R3 with NVIDIA's scoring, then USPTO-5719 with the repo's evaluator
.venv/bin/python nvidia_ocsr_benchmarks/eval_ocsrglyph.py --checkpoint "$ckpt" --name "$name" --data "$BENCH_DIR" \
  | tee "$out/r1_r3.txt"
.venv/bin/glyph ocsr eval --checkpoint "$ckpt" --batch-size 64 \
  --per-row-out "$out/uspto5719_perrow.jsonl" --output "$out/uspto5719.json"
