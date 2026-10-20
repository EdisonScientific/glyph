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
import os
import subprocess
import sys
import tomllib
import urllib.request
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
NVIDIA = HERE / "nvidia"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", nargs="+", choices=["r1", "r2", "r3"], default=["r1", "r2", "r3"])
    ap.add_argument("--config", type=Path, default=HERE / "config.toml")
    a = ap.parse_args()
    cfg = tomllib.loads(a.config.read_text())["benchmarks"]
    bench = Path(os.environ["GLYPH_DATA_ROOT"]) / cfg["dir"]

    # R1: NVIDIA's curated list, checked against their shipped labels and image pixels
    if "r1" in a.rounds:
        out = bench / "r1"
        subprocess.run(
            [sys.executable, NVIDIA / "make_r1_r2.py", "--out", out, "--source", "curated",
             "--n", "50", "--min-heavy", "5", "--max-heavy", "45", "--max-mw", "650"],
            check=True,
        )  # fmt: skip
        assert (
            hashlib.sha256((out / "benchmark.jsonl").read_bytes()).hexdigest()
            == cfg["r1_jsonl_sha256"]
        )
        pixels = hashlib.sha256()
        for p in sorted((out / "images").glob("*.png")):
            pixels.update(p.name.encode())
            pixels.update(Image.open(p).convert("RGBA").tobytes())
        assert pixels.hexdigest() == cfg["r1_pixels_sha256"]
        print("r1: labels and image pixels match NVIDIA's")

    # R2: seeded sample of KERMT's train.csv, checked against NVIDIA's row selection
    if "r2" in a.rounds:
        out = bench / "r2"
        source = bench / "kermt_train.csv"
        source.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(cfg["kermt_url"], source)
        assert hashlib.md5(source.read_bytes()).hexdigest() == cfg["kermt_md5"]
        subprocess.run(
            [sys.executable, NVIDIA / "make_r1_r2.py", "--out", out, "--source", source, "--n", "200",
             "--seed", "42", "--min-heavy", "12", "--max-heavy", "50", "--min-mw", "200", "--max-mw", "700"],
            check=True,
        )  # fmt: skip
        rows = [
            int(json.loads(line)["name"].removeprefix("src_"))
            for line in (out / "benchmark.jsonl").open()
        ]
        assert rows == json.loads((NVIDIA / "r2_indices.json").read_text())["data_rows"]
        print(f"r2: {len(rows)} rows match r2_indices.json")

    # R3: NVIDIA's selection rule over WildMol-10k, checked against their row selection
    if "r3" in a.rounds:
        out = bench / "r3"
        subprocess.run([sys.executable, NVIDIA / "make_r3.py", "--out", out], check=True)
        rows = [json.loads(line)["parquet_row"] for line in (out / "benchmark.jsonl").open()]
        assert rows == json.loads((NVIDIA / "r3_indices.json").read_text())["parquet_rows"]
        print(f"r3: {len(rows)} rows match r3_indices.json")


if __name__ == "__main__":
    main()
