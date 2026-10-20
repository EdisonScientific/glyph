#!/usr/bin/env bash
#SBATCH --job-name=ocsr-r3-prep
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
set -euo pipefail
source nvidia_ocsr_benchmarks/cluster/env.sh
hostname; git rev-parse HEAD

# Environment, OCSRGlyph's training sources, R1-R3, then the training data of the given variants
uv sync --locked --python 3.11 --extra ocsr --extra train
.venv/bin/glyph data prepare --ocsr --allow-large
uv run nvidia_ocsr_benchmarks/build_benchmarks.py
uv run nvidia_ocsr_benchmarks/prepare_data.py --variants $VARIANTS
