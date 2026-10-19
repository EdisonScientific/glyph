#!/usr/bin/env bash
#SBATCH --job-name=ocsr-r3-prep
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=12:00:00
# OCSRGlyph training sources, the two MolParser variants, and the R1-R3 benchmarks.
set -euo pipefail
source nvidia_ocsr_benchmarks/cluster/env.sh
date -u; hostname; git rev-parse HEAD
uv sync --locked --python 3.11 --extra ocsr --extra train
.venv/bin/glyph data prepare --ocsr --allow-large
uv run nvidia_ocsr_benchmarks/build.py --out "$BENCH_DIR"
uv run nvidia_ocsr_benchmarks/prepare_molparser_train.py --variant sft_real
uv run nvidia_ocsr_benchmarks/prepare_molparser_train.py --variant sft_real_wildmol
date -u; echo OCSR_R3_PREP_COMPLETE
