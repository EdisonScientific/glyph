# NVIDIA R1-R3 OCSR benchmarks

Rebuilds NVIDIA's R1-R3 benchmarks, scores OCSRGlyph on them, and retrains OCSRGlyph with MolParser-7M data.
Settings live in `config.toml`; `nvidia/` holds NVIDIA's files, unmodified.

    export GLYPH_DATA_ROOT=/path/to/data      # every path in config.toml resolves under it

    uv run nvidia_ocsr_benchmarks/build_benchmarks.py                            # R1-R3
    uv run nvidia_ocsr_benchmarks/prepare_data.py --variants control sft_real    # training data
    uv run --extra ocsr python nvidia_ocsr_benchmarks/train.py --variant sft_real
    uv run --extra ocsr python nvidia_ocsr_benchmarks/eval.py --variant sft_real   # or --variant released
    uv run --extra ocsr python nvidia_ocsr_benchmarks/eval.py --variant sft_real --checkpoint step100000.pth

On powerline, from the repo root (one node per training run):

    bash nvidia_ocsr_benchmarks/cluster/submit.sh                    # all variants
    bash nvidia_ocsr_benchmarks/cluster/submit.sh control sft_real   # a subset

R3 and the MolParser data are CC-BY-NC-SA-4.0 (non-commercial); nothing under `$GLYPH_DATA_ROOT` is committed.
