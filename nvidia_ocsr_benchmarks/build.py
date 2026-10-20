# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "rdkit==2025.9.1",
#     "pyarrow",
#     "pillow",
#     "huggingface_hub",
# ]
# ///
import argparse
import hashlib
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE / "upstream"
KERMT_URL = (
    "https://raw.githubusercontent.com/NVIDIA-BioNeMo/KERMT/main/tests/data/pretrain/train.csv"
)
KERMT_MD5 = "9efea4e3b78ca55d9a3458148520e026"
# NVIDIA's shipped R1 (2026-10-16): sha256 of benchmark.jsonl, and of the decoded image pixels
# (Cairo's PNG encoding differs across platforms, the pixels do not)
R1_JSONL_SHA256 = "417c2dbf8352bc25027b98d9ae259b7263a4baa710999bf4bcadcc45e3a2ad1c"
R1_PIXELS_SHA256 = "226401845ba756bcfd0991b83053d6a1854b39e17c218ee8e3b154aed5121d37"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE / "data")
    ap.add_argument("--rounds", nargs="+", choices=["r1", "r2", "r3"], default=["r1", "r2", "r3"])
    a = ap.parse_args()

    # R1: NVIDIA's curated list, checked against their shipped labels and image pixels
    if "r1" in a.rounds:
        out = a.out / "r1"
        subprocess.run(
            [sys.executable, UPSTREAM / "make_r1_r2.py", "--out", out, "--source", "curated",
             "--n", "50", "--min-heavy", "5", "--max-heavy", "45", "--max-mw", "650"],
            check=True,
        )  # fmt: skip
        assert hashlib.sha256((out / "benchmark.jsonl").read_bytes()).hexdigest() == R1_JSONL_SHA256
        pixels = hashlib.sha256()
        for p in sorted((out / "images").glob("*.png")):
            pixels.update(p.name.encode())
            pixels.update(Image.open(p).convert("RGBA").tobytes())
        assert pixels.hexdigest() == R1_PIXELS_SHA256
        print("r1: labels and image pixels match NVIDIA's")

    # R2: seeded sample of KERMT's train.csv, checked against NVIDIA's row selection
    if "r2" in a.rounds:
        out = a.out / "r2"
        source = a.out / "kermt_train.csv"
        source.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(KERMT_URL, source)
        assert hashlib.md5(source.read_bytes()).hexdigest() == KERMT_MD5
        subprocess.run(
            [sys.executable, UPSTREAM / "make_r1_r2.py", "--out", out, "--source", source, "--n", "200",
             "--seed", "42", "--min-heavy", "12", "--max-heavy", "50", "--min-mw", "200", "--max-mw", "700"],
            check=True,
        )  # fmt: skip
        rows = [
            int(json.loads(line)["name"].removeprefix("src_"))
            for line in (out / "benchmark.jsonl").open()
        ]
        assert rows == json.loads((UPSTREAM / "r2_indices.json").read_text())["data_rows"]
        print(f"r2: {len(rows)} rows match r2_indices.json")

    # R3: NVIDIA's selection rule over WildMol-10k, checked against their row selection
    if "r3" in a.rounds:
        out = a.out / "r3"
        subprocess.run([sys.executable, UPSTREAM / "make_r3.py", "--out", out], check=True)
        rows = [json.loads(line)["parquet_row"] for line in (out / "benchmark.jsonl").open()]
        assert rows == json.loads((UPSTREAM / "r3_indices.json").read_text())["parquet_rows"]
        print(f"r3: {len(rows)} rows match r3_indices.json")


if __name__ == "__main__":
    main()
