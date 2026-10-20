# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "rdkit==2025.9.1",
#     "pyarrow",
#     "huggingface_hub",
# ]
# ///
"""Write copies of OCSRGlyph's four training CSVs with R3's molecules removed.

    $GLYPH_DATA_ROOT/datasets/ocsr/r3_clean/{pubchem_1m,uspto_680k,stereo_200k_white,adjacent_ring}.csv

Rows keep every column, and image paths stay relative to the original image roots, so a training run only
swaps the CSV paths (``PUBCHEM_CSV``, ``USPTO_CSV``, ``STEREO_CSV``, ``ADJACENT_RING_CSV``). A row is
dropped when any of its SMILES columns matches an R3 molecule without stereochemistry.

    uv run nvidia_ocsr_benchmarks/decontaminate.py
"""

import csv
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

from holdout import flat_smiles, held_out, r3_rows
from huggingface_hub import hf_hub_download

csv.field_size_limit(sys.maxsize)

SMILES_COLUMNS = ("SMILES", "raw_SMILES")
GLYPH_DATASETS_REPO, GLYPH_DATASETS_REVISION = (
    "EdisonScientific/glyph-datasets",
    "86f8e17d75699d8ed0799eb6d100ceba3faac56e",
)


def sources(root: Path) -> dict[str, Path]:
    adjacent_ring = hf_hub_download(
        GLYPH_DATASETS_REPO,
        "ocsr/adjacent_ring.csv",
        repo_type="dataset",
        revision=GLYPH_DATASETS_REVISION,
    )
    return {
        "pubchem_1m": root / "datasets/ocsr/pubchem_1m/pubchem_1m.csv",
        "uspto_680k": root / "datasets/ocsr/uspto_680k/train.csv",
        "stereo_200k_white": root / "datasets/ocsr/stereo_200k_white/train.csv",
        "adjacent_ring": Path(adjacent_ring),
    }


def main() -> None:
    root = Path(os.environ.get("GLYPH_DATA_ROOT", "data"))
    out = root / "datasets/ocsr/r3_clean"
    out.mkdir(parents=True, exist_ok=True)
    r3_mols, _ = held_out(r3_rows())

    counts = {}
    with Pool() as pool:
        for name, path in sources(root).items():
            with path.open(newline="") as fh:
                reader = csv.DictReader(fh)
                fields, rows = reader.fieldnames, list(reader)
            cols = [c for c in SMILES_COLUMNS if c in fields]
            flats = [pool.map(flat_smiles, [r[c] for r in rows], chunksize=2000) for c in cols]
            keep = [
                r for r, *fs in zip(rows, *flats, strict=False) if not any(f in r3_mols for f in fs)
            ]
            with (out / f"{name}.csv").open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=fields)
                w.writeheader()
                w.writerows(keep)
            counts[name] = {"rows": len(rows), "dropped": len(rows) - len(keep), "kept": len(keep)}
            print(name, counts[name], flush=True)

    (out / "manifest.json").write_text(
        json.dumps({"held_out": "R3 molecules (r3_indices.json)", "counts": counts}, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
