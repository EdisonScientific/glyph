import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
MOLPARSER_REPO = "UniParser/MolParser-7M"
MOLPARSER_REVISION = "f37e164f179c7cd8470fc879422c29af2c47874c"


def flat_smiles(smiles: str) -> str | None:
    """Canonical SMILES without stereochemistry, None if RDKit cannot parse it."""
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol, isomericSmiles=False) if mol is not None else None


def wildmol_rows() -> list[tuple[int, bytes, str]]:
    """All rows of WildMol-10k (MolParser-7M test_simple_10k) as (row, image bytes, E-SMILES)."""
    path = hf_hub_download(
        MOLPARSER_REPO,
        "test_simple_10k/train-00000-of-00001.parquet",
        repo_type="dataset",
        revision=MOLPARSER_REVISION,
    )
    t = pq.read_table(path, columns=["image", "SMILES"]).to_pydict()
    return [
        (i, img["bytes"], s) for i, (img, s) in enumerate(zip(t["image"], t["SMILES"], strict=True))
    ]


def r3_rows() -> list[tuple[int, bytes, str]]:
    """The 250 WildMol-10k rows that make up R3."""
    keep = set(json.loads((HERE / "upstream" / "r3_indices.json").read_text())["parquet_rows"])
    return [r for r in wildmol_rows() if r[0] in keep]


def held_out(rows: list[tuple[int, bytes, str]]) -> tuple[set[str], set[str]]:
    """Stereo-free molecules and image md5s of rows; Markush rows contribute only their image."""
    mols, images = set(), set()
    for _, img, esmiles in rows:
        images.add(hashlib.md5(img).hexdigest())
        core = esmiles.split("<sep>")[0].strip()
        if core and not any(t in core for t in "*<>"):
            mols.add(flat_smiles(core))
    mols.discard(None)
    return mols, images
