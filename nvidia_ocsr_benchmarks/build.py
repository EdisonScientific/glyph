# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "rdkit==2025.9.1",
#     "pyarrow",
#     "pillow",
#     "huggingface_hub",
# ]
# ///
"""Rebuild NVIDIA's R1-R3 OCSR benchmarks and check them against the shared row selections.

The builders in ``upstream/`` are NVIDIA's scripts, copied unmodified. This wrapper runs them with the
RDKit version NVIDIA used, fetches the R2/R3 sources, and verifies that the result matches what NVIDIA
shipped (R1 checksums, R2 data rows, R3 parquet rows). Nothing it writes is committed: R3 is
CC-BY-NC-SA-4.0 MolParser-7M data.

    uv run nvidia_ocsr_benchmarks/build.py                 # all three rounds
    uv run nvidia_ocsr_benchmarks/build.py --rounds r3
"""

import argparse
import hashlib
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE / "upstream"

KERMT_URL = (
    "https://raw.githubusercontent.com/NVIDIA-BioNeMo/KERMT/main/tests/data/pretrain/train.csv"
)
KERMT_MD5 = "9efea4e3b78ca55d9a3458148520e026"

# Checksums of the R1 directory NVIDIA shipped (ocsr_benchmark_share/r1, 2026-10-16). Images are compared
# on decoded pixels: Cairo's PNG encoder output varies by platform, the pixels do not.
R1_JSONL_SHA256 = "417c2dbf8352bc25027b98d9ae259b7263a4baa710999bf4bcadcc45e3a2ad1c"
R1_PIXELS_SHA256 = "226401845ba756bcfd0991b83053d6a1854b39e17c218ee8e3b154aed5121d37"


def run(*args: str) -> None:
    subprocess.run([sys.executable, *args], check=True)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pixels_digest(root: Path) -> str:
    """sha256 over each image's file name and decoded RGBA bytes, in name order."""
    from PIL import Image

    h = hashlib.sha256()
    for p in sorted((root / "images").glob("*.png")):
        h.update(p.name.encode())
        h.update(Image.open(p).convert("RGBA").tobytes())
    return h.hexdigest()


def records(root: Path) -> list[dict]:
    return [json.loads(line) for line in (root / "benchmark.jsonl").read_text().splitlines()]


def build_r1(out: Path) -> None:
    run(
        str(UPSTREAM / "make_r1_r2.py"),
        "--out",
        str(out),
        "--source",
        "curated",
        "--n",
        "50",
        "--min-heavy",
        "5",
        "--max-heavy",
        "45",
        "--max-mw",
        "650",
    )
    assert sha256(out / "benchmark.jsonl") == R1_JSONL_SHA256, (
        "R1 benchmark.jsonl differs from NVIDIA's"
    )
    assert pixels_digest(out) == R1_PIXELS_SHA256, (
        "R1 images differ from NVIDIA's (RDKit/Cairo version?)"
    )
    print("r1: labels and image pixels match NVIDIA's shipped files")


def build_r2(out: Path, cache: Path) -> None:
    csv = cache / "kermt_train.csv"
    if not csv.exists():
        cache.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(KERMT_URL, csv)
    md5 = hashlib.md5(csv.read_bytes()).hexdigest()
    assert md5 == KERMT_MD5, f"KERMT train.csv md5 {md5} != {KERMT_MD5}; upstream file changed"
    run(
        str(UPSTREAM / "make_r1_r2.py"),
        "--out",
        str(out),
        "--source",
        str(csv),
        "--n",
        "200",
        "--seed",
        "42",
        "--min-heavy",
        "12",
        "--max-heavy",
        "50",
        "--min-mw",
        "200",
        "--max-mw",
        "700",
    )
    got = [int(r["name"].removeprefix("src_")) for r in records(out)]
    want = json.loads((UPSTREAM / "r2_indices.json").read_text())["data_rows"]
    assert got == want, "R2 rows differ from r2_indices.json"
    print(f"r2: {len(got)} rows match r2_indices.json")


def build_r3(out: Path) -> None:
    run(str(UPSTREAM / "make_r3.py"), "--out", str(out))
    got = [r["parquet_row"] for r in records(out)]
    want = json.loads((UPSTREAM / "r3_indices.json").read_text())["parquet_rows"]
    assert got == want, "R3 rows differ from r3_indices.json"
    print(f"r3: {len(got)} rows match r3_indices.json")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", type=Path, default=HERE / "data")
    ap.add_argument("--rounds", nargs="+", choices=["r1", "r2", "r3"], default=["r1", "r2", "r3"])
    a = ap.parse_args()
    if "r1" in a.rounds:
        build_r1(a.out / "r1")
    if "r2" in a.rounds:
        build_r2(a.out / "r2", a.out / "_cache")
    if "r3" in a.rounds:
        build_r3(a.out / "r3")


if __name__ == "__main__":
    main()
