"""Benchmark rows that OCSRGlyph training data must not contain: R3, and optionally all of WildMol-10k.

A training row is held out when its molecule (RDKit canonical SMILES without stereochemistry) or its image
bytes (md5) match a held-out row. Shared by ``decontaminate.py`` and ``prepare_molparser_train.py``.
"""

import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
MOLPARSER_REPO, MOLPARSER_REVISION = (
    "UniParser/MolParser-7M",
    "f37e164f179c7cd8470fc879422c29af2c47874c",
)
WILDMOL_FILE = "test_simple_10k/train-00000-of-00001.parquet"

Rows = list[tuple[int, bytes, str]]


def flat_smiles(smiles: str | None) -> str | None:
    """Canonical SMILES without stereochemistry, or None if RDKit cannot parse it."""
    m = Chem.MolFromSmiles(smiles) if smiles else None
    return Chem.MolToSmiles(m, isomericSmiles=False) if m is not None else None


def md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def wildmol_rows() -> Rows:
    """All 10,000 rows of WildMol-10k (MolParser-7M ``test_simple_10k``) as (row, image bytes, E-SMILES)."""
    path = hf_hub_download(
        MOLPARSER_REPO, WILDMOL_FILE, repo_type="dataset", revision=MOLPARSER_REVISION
    )
    t = pq.read_table(path, columns=["image", "SMILES"]).to_pydict()
    return [
        (i, img["bytes"], s)
        for i, (img, s) in enumerate(zip(t["image"], t["SMILES"], strict=False))
    ]


def r3_rows() -> Rows:
    keep = set(json.loads((HERE / "upstream" / "r3_indices.json").read_text())["parquet_rows"])
    rows = [r for r in wildmol_rows() if r[0] in keep]
    assert len(rows) == 250
    return rows


def held_out(rows: Rows) -> tuple[set[str], set[str]]:
    """Molecules and image md5s of ``rows``; Markush rows contribute their image only."""
    mols, images = set(), set()
    for _, img, s in rows:
        images.add(md5(img))
        core = (s or "").split("<sep>")[0].strip()
        mol = flat_smiles(core) if core and not any(t in core for t in "*<>") else None
        if mol:
            mols.add(mol)
    return mols, images
