#!/usr/bin/env bash
#SBATCH --job-name=ocsr-r3-prep-full
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
set -euo pipefail
source nvidia_ocsr_benchmarks/cluster/env.sh
hostname; git rev-parse HEAD

# The `full` MolParser variant, which downloads pretrain_synthetic_7M (~122 GB); runs after prep.sbatch
step "$OCSR_DIR/molparser_full/manifest.json" uv run nvidia_ocsr_benchmarks/prepare_molparser_train.py --variant full
