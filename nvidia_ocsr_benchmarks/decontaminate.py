# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "rdkit==2025.9.1",
#     "pyarrow",
#     "huggingface_hub",
# ]
# ///
import csv
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

from holdout import flat_smiles, held_out, r3_rows
from huggingface_hub import hf_hub_download

csv.field_size_limit(sys.maxsize)


def main() -> None:
    root = Path(os.environ["GLYPH_DATA_ROOT"])
    out = root / "datasets/ocsr/r3_clean"
    out.mkdir(parents=True, exist_ok=True)
    r3_mols, _ = held_out(r3_rows())
    adjacent_ring = hf_hub_download(
        "EdisonScientific/glyph-datasets",
        "ocsr/adjacent_ring.csv",
        repo_type="dataset",
        revision="86f8e17d75699d8ed0799eb6d100ceba3faac56e",
    )
    sources = {
        "pubchem_1m": root / "datasets/ocsr/pubchem_1m/pubchem_1m.csv",
        "uspto_680k": root / "datasets/ocsr/uspto_680k/train.csv",
        "stereo_200k_white": root / "datasets/ocsr/stereo_200k_white/train.csv",
        "adjacent_ring": Path(adjacent_ring),
    }

    # Copy each source without the rows whose SMILES or raw_SMILES is an R3 molecule (stereo ignored)
    counts = {}
    with Pool() as pool:
        for name, path in sources.items():
            with path.open(newline="") as fh:
                reader = csv.DictReader(fh)
                fields, rows = reader.fieldnames, list(reader)
            cols = [c for c in ("SMILES", "raw_SMILES") if c in fields]
            flats = [pool.map(flat_smiles, [r[c] for r in rows], chunksize=2000) for c in cols]
            keep = [r for r, *fs in zip(rows, *flats, strict=True) if not r3_mols.intersection(fs)]
            with (out / f"{name}.csv").open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=fields)
                w.writeheader()
                w.writerows(keep)
            counts[name] = {"rows": len(rows), "dropped": len(rows) - len(keep), "kept": len(keep)}
            print(name, counts[name], flush=True)

    manifest = {"held_out": "R3 molecules (r3_indices.json)", "counts": counts}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
