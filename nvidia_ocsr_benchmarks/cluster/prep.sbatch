#!/usr/bin/env bash
#SBATCH --job-name=ocsr-r3-prep
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=12:00:00
# OCSRGlyph training sources and their R3-free copies, the two smaller MolParser variants, and R1-R3.
set -euo pipefail
source nvidia_ocsr_benchmarks/cluster/env.sh
date -u; hostname; git rev-parse HEAD
uv sync --locked --python 3.11 --extra ocsr --extra train
step "$OCSR_DIR/stereo_200k_white/train.csv" .venv/bin/glyph data prepare --ocsr --allow-large
step "$BENCH_DIR/r3/benchmark.jsonl" uv run nvidia_ocsr_benchmarks/build.py --out "$BENCH_DIR"
step "$OCSR_DIR/r3_clean/manifest.json" uv run nvidia_ocsr_benchmarks/decontaminate.py
for v in sft_real sft_real_wildmol; do
  step "$OCSR_DIR/molparser_$v/manifest.json" uv run nvidia_ocsr_benchmarks/prepare_molparser_train.py --variant "$v"
done
date -u; echo OCSR_R3_PREP_COMPLETE
