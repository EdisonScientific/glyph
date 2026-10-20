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

# The MolParser source of $VARIANT; control adds none
case "$VARIANT" in
  control) extra=() ;;
  sft_real | sft_real_wildmol | full)
    extra=(--realimg_csv "datasets/ocsr/molparser_$VARIANT/train.csv" --realimg_image_root "datasets/ocsr/molparser_$VARIANT") ;;
esac

# The published OCSRGlyph recipe (scripts/train_ocsrglyph.sh, configs/ocsr/ocsrglyph-stereo-enriched.yaml)
# on one 8-GPU node, reading the R3-free copies of its four sources
.venv/bin/torchrun --standalone --nproc_per_node=8 --master_port $((29500 + RANDOM % 2000)) -m glyph.ocsr.train \
  --encoder_name swin_base_patch4_window12_384 --input_size 384 --backbone_pretrained \
  --batch_size 32 --max_steps 100000 --num_workers 8 \
  --encoder_lr 4e-4 --decoder_lr 4e-4 --label_smoothing 0.1 --cosine_lr --bf16_amp \
  --pubchem_csv datasets/ocsr/r3_clean/pubchem_1m.csv \
  --uspto_csv datasets/ocsr/r3_clean/uspto_680k.csv --uspto_image_root datasets/ocsr/uspto_680k/images \
  --uspto_path_strip_prefix uspto_mol/ \
  --stereo_csv datasets/ocsr/r3_clean/stereo_200k_white.csv --stereo_image_root datasets/ocsr/stereo_200k_white \
  --stereo_repeat 2 \
  --extra_pubchem_csv datasets/ocsr/r3_clean/adjacent_ring.csv --extra_pubchem_repeat 2 \
  "${extra[@]}" \
  --output_dir "$GLYPH_DATA_ROOT/checkpoints/ocsr/$RUN_PREFIX-$VARIANT" --write_checkpoint \
  --checkpoint_every_steps 10000 --eval_every_steps 1000 \
  --run_name "$RUN_PREFIX-$VARIANT" --git_commit "$(git rev-parse --short HEAD)"
