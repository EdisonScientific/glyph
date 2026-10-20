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
import sys
import tomllib
from multiprocessing import Pool
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, snapshot_download
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
csv.field_size_limit(sys.maxsize)
HERE = Path(__file__).resolve().parent


def flat_smiles(smiles: str) -> str | None:
    """Canonical SMILES without stereochemistry, None if RDKit cannot parse it."""
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol, isomericSmiles=False) if mol is not None else None


def holdout(cfg: dict, name: str) -> tuple[set[str], set[str]]:
    """Stereo-free molecules and image md5s of R3 ("r3") or all of WildMol-10k ("wildmol")."""
    mp = cfg["molparser"]
    path = hf_hub_download(
        mp["repo"], mp["wildmol_file"], repo_type="dataset", revision=mp["revision"]
    )
    t = pq.read_table(path, columns=["image", "SMILES"]).to_pydict()
    rows = list(zip(t["image"], t["SMILES"], strict=True))
    if name == "r3":
        rows = [
            rows[i]
            for i in json.loads((HERE / "nvidia" / "r3_indices.json").read_text())["parquet_rows"]
        ]

    # Markush rows contribute only their image
    mols, images = set(), set()
    for img, esmiles in rows:
        images.add(hashlib.md5(img["bytes"]).hexdigest())
        core = esmiles.split("<sep>")[0].strip()
        if core and not any(t in core for t in "*<>"):
            mols.add(flat_smiles(core))
    mols.discard(None)
    return mols, images


def decontaminate(cfg: dict, root: Path) -> None:
    """Copy OCSRGlyph's training sources without the rows whose SMILES or raw_SMILES is an R3 molecule."""
    out = root / cfg["decontaminated"]["out_dir"]
    if (out / "manifest.json").exists():
        print(f"skip (done): {out}")
        return
    out.mkdir(parents=True, exist_ok=True)
    r3_mols, _ = holdout(cfg, "r3")
    gd = cfg["glyph_datasets"]

    counts = {}
    with Pool() as pool:
        for name, src in cfg["sources"].items():
            path = (
                Path(
                    hf_hub_download(
                        gd["repo"], src["hub_file"], repo_type="dataset", revision=gd["revision"]
                    )
                )
                if "hub_file" in src
                else root / src["csv"]
            )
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

    (out / "manifest.json").write_text(
        json.dumps({"held_out": "r3", "counts": counts}, indent=2) + "\n"
    )


def molparser(cfg: dict, root: Path, variant: str) -> None:
    """Write a variant's MolParser splits as a (SMILES, file_path) CSV plus images, its hold-out set removed."""
    mp, spec = cfg["molparser"], cfg["variants"][variant]
    out = root / mp["out_dir"].format(variant=variant)
    if (out / "manifest.json").exists():
        print(f"skip (done): {out}")
        return
    (out / "images").mkdir(parents=True, exist_ok=True)
    snapshot = Path(
        snapshot_download(
            mp["repo"],
            repo_type="dataset",
            revision=mp["revision"],
            allow_patterns=[f"{s}/*" for s in spec["splits"]],
        )
    )
    excl_mols, excl_images = holdout(cfg, spec["holdout"])

    counts = {}
    with (out / "train.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["SMILES", "file_path"])
        for split, repeat in spec["splits"].items():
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
                plain = core and not tail.strip() and not any(t in core for t in "*<>")
                mol = Chem.MolFromSmiles(core) if plain else None
                if mol is None:
                    c["markush_or_unparseable"] += 1
                    continue
                smiles = Chem.MolToSmiles(mol)
                if len(smiles) > mp["max_smiles_chars"]:
                    c["too_long"] += 1
                    continue

                # Drop held-out molecules (stereo ignored) and images
                if Chem.MolToSmiles(mol, isomericSmiles=False) in excl_mols:
                    c["held_out_molecule"] += 1
                    continue
                if hashlib.md5(img).hexdigest() in excl_images:
                    c["held_out_image"] += 1
                    continue

                # Write the image once (reused if an interrupted run already wrote it) and its row `repeat` times
                rel = f"images/{split}_{i:07d}.png"
                if not (out / rel).exists():
                    (out / f"{rel}.tmp").write_bytes(img)
                    (out / f"{rel}.tmp").replace(out / rel)
                w.writerows([[smiles, rel]] * repeat)
                c["kept"] += 1
            print(split, c, flush=True)

    total = sum(c["kept"] * c["repeat"] for c in counts.values())
    manifest = {"variant": variant, "held_out": spec["holdout"], "counts": counts, "total": total}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--config", type=Path, default=HERE / "config.toml")
    a = ap.parse_args()
    cfg = tomllib.loads(a.config.read_text())
    root = Path(os.environ["GLYPH_DATA_ROOT"])

    decontaminate(cfg, root)
    for v in a.variants:
        if cfg["variants"][v]["splits"]:
            molparser(cfg, root, v)


if __name__ == "__main__":
    main()
