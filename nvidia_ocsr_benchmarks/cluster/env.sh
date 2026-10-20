# Shared environment for the powerline jobs. Override any of these before submitting.
export GLYPH_DATA_ROOT="${GLYPH_DATA_ROOT:-/data/abou/glyph/ocsr-r3}"
export HF_HOME="${HF_HOME:-$GLYPH_DATA_ROOT/hf_home}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/data/abou/glyph/cache_uv}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export PATH="$HOME/.local/bin:$PATH"
export HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1 UV_LINK_MODE=copy UV_NO_PROGRESS=1
BENCH_DIR="$GLYPH_DATA_ROOT/nvidia_bench"
RUN_PREFIX="${RUN_PREFIX:-ocsrglyph-r3clean}"
OCSR_DIR="$GLYPH_DATA_ROOT/datasets/ocsr"

# Run "$@" unless its output marker $1 already exists, so finished prep steps are not redone.
step() {
  local marker="$1"; shift
  if [[ -e "$marker" ]]; then echo "skip (done): $*"; else "$@"; fi
}
