"""Run OCSRGlyph on the rebuilt R1-R3 benchmarks and score with NVIDIA's ``upstream/score.py``.

Uses the repo's ``glyph`` package, so run it from the repo environment:

    uv run --extra ocsr python nvidia_ocsr_benchmarks/eval_ocsrglyph.py --rounds r3
    uv run --extra ocsr python nvidia_ocsr_benchmarks/eval_ocsrglyph.py --rounds r3 --pad-square

``--pad-square`` pads each image with white to a square before the predictor's resize, instead of
letting the predictor stretch it to 384x384. Predictions go to ``data/preds/<name>_<round>_<variant>.jsonl``.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

from glyph.ocsr import OCSRPredictor

HERE = Path(__file__).resolve().parent


def pad_square(img: Image.Image) -> Image.Image:
    w, h = img.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), "white")
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    return canvas


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--data", type=Path, default=HERE / "data")
    ap.add_argument("--rounds", nargs="+", choices=["r1", "r2", "r3"], default=["r1", "r2", "r3"])
    ap.add_argument("--checkpoint", default="EdisonScientific/OCSRGlyph")
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--pad-square", action="store_true")
    ap.add_argument("--no-postprocess", action="store_true")
    ap.add_argument("--name", default="ocsrglyph", help="prefix of the predictions files")
    a = ap.parse_args()

    predictor = OCSRPredictor(a.checkpoint, device=a.device)
    variant = ("pad" if a.pad_square else "stretch") + ("_raw" if a.no_postprocess else "")
    (a.data / "preds").mkdir(parents=True, exist_ok=True)
    for rnd in a.rounds:
        root = a.data / rnd
        bench = root / "benchmark.jsonl"
        recs = [json.loads(line) for line in bench.read_text().splitlines()]
        images = [Image.open(root / r["image_path"]).convert("RGB") for r in recs]
        if a.pad_square:
            images = [pad_square(im) for im in images]
        smiles = predictor.predict_batch(
            images, batch_size=a.batch_size, postprocess=not a.no_postprocess
        )
        out = a.data / "preds" / f"{a.name}_{rnd}_{variant}.jsonl"
        out.write_text(
            "".join(
                json.dumps({"id": r["id"], "smiles": s}) + "\n"
                for r, s in zip(recs, smiles, strict=False)
            )
        )
        print(f"{a.name} {rnd} [{variant}] ", end="", flush=True)
        subprocess.run(
            [
                sys.executable,
                str(HERE / "upstream" / "score.py"),
                "--bench",
                str(bench),
                "--pred",
                str(out),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
