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
.venv/bin/python nvidia_ocsr_benchmarks/eval.py --variant "$VARIANT"
