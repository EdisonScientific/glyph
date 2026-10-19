#!/usr/bin/env python
"""Rebuild R3: 250 real-world molecule depictions from WildMol-10k.

WildMol-10k = the `test_simple_10k` split of MolParser-7M (Fang et al., ICCV 2025,
huggingface.co/datasets/UniParser/MolParser-7M). The dataset is licensed CC-BY-NC-SA-4.0: you download it
yourself and your use of it is governed by that licence. This script ships no data, only the selection.

The selection rule (no randomness, file order):
  walk the rows of test_simple_10k/train-00000-of-00001.parquet in order;
  take the SMILES column, cut at "<sep>" (MolParser's extended-SMILES markup follows it);
  skip the row if what is left is empty or still contains '*', '<' or '>' (Markush / markup);
  skip it if RDKit cannot parse it; canonicalise with RDKit (isomeric SMILES);
  skip it if that canonical SMILES was already taken; otherwise keep it, until 250 are kept.
The 250 kept rows are parquet rows 0..287 (r3_indices.json lists them). The image is the dataset's own image.

  python make_r3.py --out r3                       # apply the rule (downloads ~ the 10k split)
  python make_r3.py --out r3 --indices r3_indices.json
  python make_r3.py --out r3 --parquet /path/to/train-00000-of-00001.parquet

Output: <out>/benchmark.jsonl ({id, parquet_row, gold_smiles, image_path}) + <out>/images/mol_NNN.png.
Needs: rdkit, pyarrow, pillow, huggingface_hub (only for the download).
"""
import argparse, json
from pathlib import Path
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
REPO, REVISION = "UniParser/MolParser-7M", "f37e164f179c7cd8470fc879422c29af2c47874c"
FILE = "test_simple_10k/train-00000-of-00001.parquet"


def core(esmi):
    s = (esmi or "").split("<sep>")[0].strip()
    return None if (not s or any(t in s for t in "*<>")) else s


def canon(s):
    m = Chem.MolFromSmiles(s) if s else None
    return Chem.MolToSmiles(m) if m is not None else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--indices", help="json with {'parquet_rows': [...]}; skips the rule and takes those rows")
    ap.add_argument("--parquet", help="local copy of the parquet; otherwise downloaded at the pinned revision")
    a = ap.parse_args()

    path = a.parquet
    if not path:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(REPO, FILE, repo_type="dataset", revision=REVISION)
    t = pq.read_table(path, columns=["image", "SMILES"]).to_pydict()

    if a.indices:
        rows = json.load(open(a.indices))["parquet_rows"]
        picks = [(i, canon(core(t["SMILES"][i]))) for i in rows]
    else:
        picks, seen = [], set()
        for i, e in enumerate(t["SMILES"]):
            c = canon(core(e))
            if c is None or c in seen:
                continue
            seen.add(c)
            picks.append((i, c))
            if len(picks) >= a.n:
                break

    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    recs = []
    for k, (i, c) in enumerate(picks):
        rel = f"images/mol_{k:03d}.png"
        (out / rel).write_bytes(t["image"][i]["bytes"])
        recs.append({"id": f"mol_{k:03d}", "parquet_row": i, "gold_smiles": c, "image_path": rel})
    (out / "benchmark.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    print(f"wrote {len(recs)} molecules, parquet rows {picks[0][0]}..{picks[-1][0]}")


if __name__ == "__main__":
    main()
