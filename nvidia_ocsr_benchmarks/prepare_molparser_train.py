# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "rdkit==2025.9.1",
#     "pyarrow",
#     "huggingface_hub",
# ]
# ///
"""Write MolParser-7M images as an extra OCSRGlyph training source, with R3 held out.

Output is the (SMILES, file_path) CSV + image directory that ``glyph.ocsr.train --realimg_csv`` reads,
the same format as USPTO-680K and Stereo-200K:

    $GLYPH_DATA_ROOT/datasets/ocsr/molparser_<variant>/{train.csv, images/, manifest.json}

Variants (MolParser splits used; what is held out):
  sft_real          sft_real; every molecule and image in WildMol-10k (test_simple_10k), so R3 and the
                    full WildMol-10k both stay clean.
  sft_real_wildmol  sft_real + test_simple_10k; R3's molecules and images.
  full              sft_real + test_simple_10k + valid (each written 3 times) + pretrain_synthetic_7M;
                    R3's molecules and images. The x3 keeps each real image seen about as often as in
                    sft_real_wildmol at the same 100k-step budget, despite the ~3.7M synthetic rows.

Row filters, applied to every row: cut the extended SMILES at ``<sep>``; drop it if the core is empty,
has ``*``, ``<`` or ``>`` (Markush), or anything follows ``<sep>`` (R-group annotations); drop it if
RDKit cannot parse it or its canonical SMILES does not fit the 256-token decoder. Labels are RDKit
canonical isomeric SMILES. Hold-out matching is defined in ``holdout.py``.

    uv run nvidia_ocsr_benchmarks/prepare_molparser_train.py --variant sft_real

MolParser-7M is CC-BY-NC-SA-4.0 (non-commercial use only).
"""

import argparse
import csv
import json
import os
from collections.abc import Iterator
from pathlib import Path

import pyarrow.parquet as pq
from holdout import MOLPARSER_REPO, MOLPARSER_REVISION, held_out, md5, r3_rows, wildmol_rows
from huggingface_hub import snapshot_download
from rdkit import Chem

MAX_SMILES_CHARS = 254  # 256-token decoder minus <sos>/<eos>
# variant -> ({split: times each kept row is written}, hold-out set)
VARIANTS = {
    "sft_real": ({"sft_real": 1}, "wildmol"),
    "sft_real_wildmol": ({"sft_real": 1, "test_simple_10k": 1}, "r3"),
    "full": ({"sft_real": 3, "test_simple_10k": 3, "valid": 3, "pretrain_synthetic_7M": 1}, "r3"),
}


def label(esmiles: str | None) -> Chem.Mol | None:
    core, _, tail = (esmiles or "").partition("<sep>")
    core = core.strip()
    if not core or tail.strip() or any(t in core for t in "*<>"):
        return None
    return Chem.MolFromSmiles(core)


def read(snapshot: Path, split: str) -> Iterator[tuple[int, bytes, str]]:
    """Stream (row, image bytes, E-SMILES) over a split's parquet files in order."""
    i = 0
    for f in sorted((snapshot / split).glob("*.parquet")):
        for batch in pq.ParquetFile(f).iter_batches(batch_size=4096, columns=["image", "SMILES"]):
            d = batch.to_pydict()
            for img, s in zip(d["image"], d["SMILES"], strict=False):
                yield i, img["bytes"], s
                i += 1


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--variant", required=True, choices=list(VARIANTS))
    ap.add_argument(
        "--out", type=Path, help="default: $GLYPH_DATA_ROOT/datasets/ocsr/molparser_<variant>"
    )
    a = ap.parse_args()
    out = (
        a.out
        or Path(os.environ.get("GLYPH_DATA_ROOT", "data"))
        / "datasets/ocsr"
        / f"molparser_{a.variant}"
    )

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

    (out / "images").mkdir(parents=True, exist_ok=True)
    counts: dict[str, dict[str, int]] = {}
    with (out / "train.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["SMILES", "file_path"])
        for split, repeat in splits.items():
            c = counts[split] = {
                "repeat": repeat,
                "rows": 0,
                "markush_or_unparseable": 0,
                "too_long": 0,
                "held_out_molecule": 0,
                "held_out_image": 0,
                "kept": 0,
            }
            for i, img, s in read(snapshot, split):
                c["rows"] += 1
                m = label(s)
                if m is None:
                    c["markush_or_unparseable"] += 1
                    continue
                smiles = Chem.MolToSmiles(m)
                if len(smiles) > MAX_SMILES_CHARS:
                    c["too_long"] += 1
                    continue
                if Chem.MolToSmiles(m, isomericSmiles=False) in excl_mols:
                    c["held_out_molecule"] += 1
                    continue
                if md5(img) in excl_images:
                    c["held_out_image"] += 1
                    continue
                rel = f"images/{split}_{i:07d}.png"
                if not (out / rel).exists():  # resumable: images from an interrupted run are reused
                    tmp = out / f"{rel}.tmp"
                    tmp.write_bytes(img)
                    tmp.replace(out / rel)
                w.writerows([[smiles, rel]] * repeat)
                c["kept"] += 1
            print(split, c, flush=True)

    manifest = {
        "dataset": MOLPARSER_REPO,
        "revision": MOLPARSER_REVISION,
        "variant": a.variant,
        "licence": "CC-BY-NC-SA-4.0",
        "held_out": "test_simple_10k" if holdout == "wildmol" else "R3 (r3_indices.json)",
        "counts": counts,
        "total": sum(c["kept"] * c["repeat"] for c in counts.values()),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
