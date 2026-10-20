#!/usr/bin/env bash
#SBATCH --job-name=ocsr-r3-prep-full
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
# The `full` MolParser variant: downloads pretrain_synthetic_7M (~122 GB). Runs after prep.sbatch.
set -euo pipefail
source nvidia_ocsr_benchmarks/cluster/env.sh
date -u; hostname; git rev-parse HEAD
step "$OCSR_DIR/molparser_full/manifest.json" uv run nvidia_ocsr_benchmarks/prepare_molparser_train.py --variant full
date -u; echo OCSR_R3_PREP_FULL_COMPLETE
