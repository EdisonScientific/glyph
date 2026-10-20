import argparse
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

from PIL import Image

from glyph.ocsr import OCSRPredictor

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, help="`released` or a variant in config.toml")
    ap.add_argument(
        "--checkpoint", help="default: the published weights, or the variant's final checkpoint"
    )
    ap.add_argument("--benchmarks", nargs="+", default=["r1", "r2", "r3", "uspto5719"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--config", type=Path, default=HERE / "config.toml")
    a = ap.parse_args()
    cfg = tomllib.loads(a.config.read_text())
    root = Path(os.environ["GLYPH_DATA_ROOT"])

    # Checkpoint and output directory of the variant
    train = cfg["train"]
    name = "released" if a.variant == "released" else f"{train['run_prefix']}-{a.variant}"
    checkpoint = a.checkpoint or (
        cfg["eval"]["released_checkpoint"]
        if a.variant == "released"
        else str(root / train["checkpoint_dir"] / name / f"step{train['args']['max_steps']}.pth")
    )
    out = root / cfg["eval"]["out_dir"] / name
    out.mkdir(parents=True, exist_ok=True)
    print(f"{name}: {checkpoint}")

    # NVIDIA rounds: predict every image, then score with NVIDIA's score.py
    rounds = [b for b in a.benchmarks if b in ("r1", "r2", "r3")]
    if rounds:
        predictor = OCSRPredictor(checkpoint, device=a.device)
        bench_dir = root / cfg["benchmarks"]["dir"]
        for rnd in rounds:
            bench = bench_dir / rnd / "benchmark.jsonl"
            records = [json.loads(line) for line in bench.open()]
            images = [Image.open(bench_dir / rnd / r["image_path"]).convert("RGB") for r in records]
            smiles = predictor.predict_batch(images, batch_size=16)
            preds = out / f"{rnd}_preds.jsonl"
            preds.write_text(
                "".join(
                    json.dumps({"id": r["id"], "smiles": s}) + "\n"
                    for r, s in zip(records, smiles, strict=True)
                )
            )
            score = subprocess.run(
                [sys.executable, HERE / "nvidia" / "score.py", "--bench", bench, "--pred", preds],
                check=True, capture_output=True, text=True,
            ).stdout  # fmt: skip
            (out / f"{rnd}_score.txt").write_text(score)
            print(f"{rnd} {score}", end="", flush=True)

    # USPTO-5719 with the repo's evaluator
    if "uspto5719" in a.benchmarks:
        subprocess.run(
            [Path(sys.executable).parent / "glyph", "ocsr", "eval", "--checkpoint", checkpoint,
             "--batch-size", str(cfg["eval"]["uspto_batch_size"]),
             "--per-row-out", out / "uspto5719_perrow.jsonl", "--output", out / "uspto5719.json"]
            + (["--device", a.device] if a.device else []),
            check=True,
        )  # fmt: skip


if __name__ == "__main__":
    main()
