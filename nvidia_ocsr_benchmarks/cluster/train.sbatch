#!/usr/bin/env bash
#SBATCH --job-name=ocsr-r3-train
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --time=7-00:00:00
set -euo pipefail
source nvidia_ocsr_benchmarks/cluster/env.sh
hostname; git rev-parse HEAD
.venv/bin/python nvidia_ocsr_benchmarks/train.py --variant "$VARIANT"
