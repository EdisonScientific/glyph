# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "rdkit==2025.9.1",
#     "pyarrow",
#     "huggingface_hub",
# ]
# ///
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import pyarrow.parquet as pq
from holdout import MOLPARSER_REPO, MOLPARSER_REVISION, held_out, r3_rows, wildmol_rows
from huggingface_hub import snapshot_download
from rdkit import Chem

MAX_SMILES_CHARS = 254  # 256-token decoder minus <sos>/<eos>
# variant -> ({MolParser split: times each kept row is written}, hold-out set). In `full` the real
# splits are written 3 times so each real image is seen about as often as in sft_real_wildmol.
VARIANTS = {
    "sft_real": ({"sft_real": 1}, "wildmol"),
    "sft_real_wildmol": ({"sft_real": 1, "test_simple_10k": 1}, "r3"),
    "full": ({"sft_real": 3, "test_simple_10k": 3, "valid": 3, "pretrain_synthetic_7M": 1}, "r3"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=list(VARIANTS))
    a = ap.parse_args()
    out = Path(os.environ["GLYPH_DATA_ROOT"]) / "datasets/ocsr" / f"molparser_{a.variant}"
    (out / "images").mkdir(parents=True, exist_ok=True)

    splits, holdout = VARIANTS[a.variant]
    snapshot = Path(
        snapshot_download(
            MOLPARSER_REPO,
            repo_type="dataset",
            revision=MOLPARSER_REVISION,
            allow_patterns=[f"{s}/*" for s in splits],
        )
    )
    excl_mols, excl_images = held_out(wildmol_rows() if holdout == "wildmol" else r3_rows())

    counts = {}
    with (out / "train.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["SMILES", "file_path"])
        for split, repeat in splits.items():
            c = counts[split] = dict.fromkeys(
                [
                    "rows",
                    "markush_or_unparseable",
                    "too_long",
                    "held_out_molecule",
                    "held_out_image",
                    "kept",
                ],
                0,
            )
            c["repeat"] = repeat
            rows = (
                (img["bytes"], esmiles)
                for f in sorted((snapshot / split).glob("*.parquet"))
                for batch in pq.ParquetFile(f).iter_batches(batch_size=4096, columns=["image", "SMILES"])
                for img, esmiles in zip(batch.column("image").to_pylist(), batch.column("SMILES").to_pylist(), strict=True)
            )  # fmt: skip
            for i, (img, esmiles) in enumerate(rows):
                c["rows"] += 1

                # Keep plain molecules: no Markush markers, nothing after <sep>, parseable, short enough
                core, _, tail = esmiles.partition("<sep>")
                core = core.strip()
                mol = (
                    Chem.MolFromSmiles(core)
                    if core and not tail.strip() and not any(t in core for t in "*<>")
                    else None
                )
                if mol is None:
                    c["markush_or_unparseable"] += 1
                    continue
                smiles = Chem.MolToSmiles(mol)
                if len(smiles) > MAX_SMILES_CHARS:
                    c["too_long"] += 1
                    continue

                # Drop held-out molecules (stereo ignored) and images
                if Chem.MolToSmiles(mol, isomericSmiles=False) in excl_mols:
                    c["held_out_molecule"] += 1
                    continue
                if hashlib.md5(img).hexdigest() in excl_images:
                    c["held_out_image"] += 1
                    continue

                # Write the image once (reused if an earlier run already wrote it) and its row `repeat` times
                rel = f"images/{split}_{i:07d}.png"
                if not (out / rel).exists():
                    (out / f"{rel}.tmp").write_bytes(img)
                    (out / f"{rel}.tmp").replace(out / rel)
                w.writerows([[smiles, rel]] * repeat)
                c["kept"] += 1
            print(split, c, flush=True)

    manifest = {
        "dataset": MOLPARSER_REPO,
        "revision": MOLPARSER_REVISION,
        "variant": a.variant,
        "held_out": "test_simple_10k" if holdout == "wildmol" else "R3 (r3_indices.json)",
        "counts": counts,
        "total": sum(c["kept"] * c["repeat"] for c in counts.values()),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
