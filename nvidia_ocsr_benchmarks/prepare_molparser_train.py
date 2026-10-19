# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "rdkit==2025.9.1",
#     "pyarrow",
#     "huggingface_hub",
# ]
# ///
"""Write MolParser-7M real-world images as an extra OCSRGlyph training source, with R3 held out.

Output is the (SMILES, file_path) CSV + image directory that ``glyph.ocsr.train --realimg_csv`` reads,
the same format as USPTO-680K and Stereo-200K:

    $GLYPH_DATA_ROOT/datasets/ocsr/molparser_<variant>/{train.csv, images/, manifest.json}

Variants:
  sft_real          MolParser's hand-labelled fine-tuning split. Every molecule and image that also
                    appears anywhere in test_simple_10k (WildMol-10k) is dropped, so R3 and the full
                    WildMol-10k both stay clean.
  sft_real_wildmol  sft_real plus test_simple_10k. Only R3's molecules and images are dropped.

Row filters, applied to every row: cut the extended SMILES at ``<sep>``; drop it if the core is empty,
has ``*``, ``<`` or ``>`` (Markush), or anything follows ``<sep>`` (R-group annotations); drop it if
RDKit cannot parse it or its canonical SMILES does not fit the 256-token decoder. Labels are RDKit
canonical isomeric SMILES. Held-out molecules are matched without stereochemistry, so a stereo variant
of an R3 molecule is also dropped; held-out images are matched by md5 of the image bytes.

    uv run nvidia_ocsr_benchmarks/prepare_molparser_train.py --variant sft_real
    uv run nvidia_ocsr_benchmarks/prepare_molparser_train.py --variant sft_real_wildmol

MolParser-7M is CC-BY-NC-SA-4.0 (non-commercial use only).
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
REPO, REVISION = "UniParser/MolParser-7M", "f37e164f179c7cd8470fc879422c29af2c47874c"
MAX_SMILES_CHARS = 254  # 256-token decoder minus <sos>/<eos>


def label(esmiles: str | None) -> Chem.Mol | None:
    core, _, tail = (esmiles or "").partition("<sep>")
    core = core.strip()
    if not core or tail.strip() or any(t in core for t in "*<>"):
        return None
    return Chem.MolFromSmiles(core)


def read(snapshot: Path, split: str) -> list[tuple[int, bytes, str]]:
    rows = []
    for f in sorted((snapshot / split).glob("*.parquet")):
        t = pq.read_table(f, columns=["image", "SMILES"]).to_pydict()
        rows += [(len(rows) + i, img["bytes"], s) for i, (img, s) in enumerate(zip(t["image"], t["SMILES"]))]
    return rows


def held_out(rows: list[tuple[int, bytes, str]]) -> tuple[set[str], set[str]]:
    """Stereo-free canonical SMILES and image md5s of ``rows``, including Markush rows' images."""
    mols, images = set(), set()
    for _, img, s in rows:
        images.add(hashlib.md5(img).hexdigest())
        core = (s or "").split("<sep>")[0].strip()
        m = Chem.MolFromSmiles(core) if core and not any(t in core for t in "*<>") else None
        if m is not None:
            mols.add(Chem.MolToSmiles(m, isomericSmiles=False))
    return mols, images


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", required=True, choices=["sft_real", "sft_real_wildmol"])
    ap.add_argument("--out", type=Path, help="default: $GLYPH_DATA_ROOT/datasets/ocsr/molparser_<variant>")
    a = ap.parse_args()
    out = a.out or Path(os.environ.get("GLYPH_DATA_ROOT", "data")) / "datasets/ocsr" / f"molparser_{a.variant}"

    snapshot = Path(snapshot_download(REPO, repo_type="dataset", revision=REVISION,
                                      allow_patterns=["sft_real/*", "test_simple_10k/*"]))
    wildmol = read(snapshot, "test_simple_10k")
    r3_rows = set(json.loads((HERE / "upstream" / "r3_indices.json").read_text())["parquet_rows"])
    r3 = [r for r in wildmol if r[0] in r3_rows]
    assert len(r3) == 250

    sources = [("sft_real", read(snapshot, "sft_real"))]
    if a.variant == "sft_real":
        excl_mols, excl_images = held_out(wildmol)
    else:
        excl_mols, excl_images = held_out(r3)
        sources.append(("test_simple_10k", wildmol))

    (out / "images").mkdir(parents=True, exist_ok=True)
    counts: dict[str, dict[str, int]] = {}
    with (out / "train.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["SMILES", "file_path"])
        for split, rows in sources:
            c = counts[split] = dict(rows=len(rows), markush_or_unparseable=0, too_long=0,
                                     held_out_molecule=0, held_out_image=0, kept=0)
            for i, img, s in rows:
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
                if hashlib.md5(img).hexdigest() in excl_images:
                    c["held_out_image"] += 1
                    continue
                rel = f"images/{split}_{i:06d}.png"
                (out / rel).write_bytes(img)
                w.writerow([smiles, rel])
                c["kept"] += 1

    manifest = dict(dataset=REPO, revision=REVISION, variant=a.variant, licence="CC-BY-NC-SA-4.0",
                    held_out="test_simple_10k" if a.variant == "sft_real" else "R3 (r3_indices.json)",
                    counts=counts, total=sum(c["kept"] for c in counts.values()))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
