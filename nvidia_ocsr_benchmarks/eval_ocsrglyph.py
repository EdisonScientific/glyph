import argparse
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

from glyph.ocsr import OCSRPredictor

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=HERE / "data")
    ap.add_argument("--rounds", nargs="+", choices=["r1", "r2", "r3"], default=["r1", "r2", "r3"])
    ap.add_argument("--checkpoint", default="EdisonScientific/OCSRGlyph")
    ap.add_argument("--name", default="released", help="prefix of the prediction files")
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    a = ap.parse_args()

    predictor = OCSRPredictor(a.checkpoint, device=a.device)
    (a.data / "preds").mkdir(exist_ok=True)

    # Predict every image of each round, then score with NVIDIA's score.py
    for rnd in a.rounds:
        bench = a.data / rnd / "benchmark.jsonl"
        records = [json.loads(line) for line in bench.open()]
        images = [Image.open(a.data / rnd / r["image_path"]).convert("RGB") for r in records]
        smiles = predictor.predict_batch(images, batch_size=a.batch_size)
        preds = a.data / "preds" / f"{a.name}_{rnd}.jsonl"
        preds.write_text(
            "".join(
                json.dumps({"id": r["id"], "smiles": s}) + "\n"
                for r, s in zip(records, smiles, strict=True)
            )
        )
        print(f"{a.name} {rnd} ", end="", flush=True)
        subprocess.run(
            [sys.executable, HERE / "upstream" / "score.py", "--bench", bench, "--pred", preds],
            check=True,
        )


if __name__ == "__main__":
    main()
