#!/usr/bin/env bash
#SBATCH --job-name=ocsr-r3-train
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --time=7-00:00:00
# The published OCSRGlyph recipe on one 8-GPU node. VARIANT=control adds nothing; sft_real and
# sft_real_wildmol add the matching MolParser source at repeat 1.
set -euo pipefail
source nvidia_ocsr_benchmarks/cluster/env.sh
: "${VARIANT:?set VARIANT=control|sft_real|sft_real_wildmol}"
case "$VARIANT" in
  control) unset REALIMG_CSV ;;
  sft_real|sft_real_wildmol) export REALIMG_CSV="datasets/ocsr/molparser_${VARIANT}/train.csv" ;;
  *) echo "unknown VARIANT=$VARIANT" >&2; exit 2 ;;
esac
export NUM_GPUS=8 RUN_NAME="ocsrglyph-r3-${VARIANT}"
date -u; hostname; git rev-parse HEAD
PATH="$PWD/.venv/bin:$PATH" bash scripts/train_ocsrglyph.sh
date -u; echo OCSR_R3_TRAIN_COMPLETE
