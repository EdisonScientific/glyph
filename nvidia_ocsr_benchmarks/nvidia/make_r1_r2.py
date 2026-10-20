#!/usr/bin/env python
"""Build the clean-render OCSR benchmarks (R1 and R2) from a SMILES list.

R1: the curated list below (well-known small molecules), first 50 that pass the filters.
R2: a seeded random sample of a SMILES CSV, filtered to drug-like size.

Our R2 used the 9,000-molecule file tests/data/pretrain/train.csv of the public KERMT repo
(github.com/NVIDIA-BioNeMo/KERMT, Apache-2.0) with the settings below; point --source at any CSV
that has a `smiles` column (e.g. your own ZINC15 / ChEMBL subset) to get the same recipe.

  python make_r1_r2.py --out r1 --source curated  --n 50 --min-heavy 5  --max-heavy 45 --max-mw 650
  python make_r1_r2.py --out r2 --source train.csv --n 200 --seed 42 --min-heavy 12 --max-heavy 50 \
                       --min-mw 200 --max-mw 700

Steps, in order: read SMILES -> keep the largest fragment (strips salts) -> canonical SMILES ->
skip duplicates -> heavy-atom and MW filter -> stop at n. For a CSV the rows are shuffled with
random.Random(seed) first. Images are RDKit Cairo renders, 420x420, bondLineWidth 2, default 2D coords.
Output: <out>/benchmark.jsonl ({id, name, gold_smiles, image_path}) and <out>/images/mol_NNN.png.
`name` is `src_<row>` for a CSV: the 0-based data row (header excluded) in the source file.
Needs: rdkit, and nothing else. Reproduced with RDKit 2025.09.1.
"""
import argparse, csv, json, random, statistics as st
from pathlib import Path
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.DisableLog("rdApp.*")

CURATED = [
    ("aspirin", "CC(=O)Oc1ccccc1C(=O)O"), ("caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
    ("ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"), ("paracetamol", "CC(=O)Nc1ccc(O)cc1"),
    ("nicotine", "CN1CCC[C@H]1c1cccnc1"), ("naphthalene", "c1ccc2ccccc2c1"), ("pyridine", "c1ccncc1"),
    ("aniline", "Nc1ccccc1"), ("phenol", "Oc1ccccc1"), ("dopamine", "NCCc1ccc(O)c(O)c1"),
    ("serotonin", "NCCc1c[nH]c2ccc(O)cc12"), ("adrenaline", "CNC[C@H](O)c1ccc(O)c(O)c1"),
    ("metformin", "CN(C)C(=N)NC(=N)N"), ("fluoxetine", "CNCCC(Oc1ccc(C(F)(F)F)cc1)c1ccccc1"),
    ("diazepam", "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21"), ("warfarin", "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O"),
    ("sildenafil", "CCCc1nn(C)c2c1nc(-c1cc(S(=O)(=O)N3CCN(C)CC3)ccc1OCC)[nH]c2=O"),
    ("atorvastatin", "CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)c(-c2ccc(F)cc2)n1CC[C@@H](O)C[C@@H](O)CC(=O)O"),
    ("penicillinG", "CC1(C)S[C@@H]2[C@H](NC(=O)Cc3ccccc3)C(=O)N2[C@H]1C(=O)O"),
    ("ibuprofen_amide", "CC(C)Cc1ccc(C(C)C(N)=O)cc1"), ("glucose", "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O"),
    ("thymine", "Cc1c[nH]c(=O)[nH]c1=O"), ("adenine", "Nc1ncnc2[nH]cnc12"), ("uracil", "O=c1cc[nH]c(=O)[nH]1"),
    ("imidazole", "c1c[nH]cn1"), ("indole", "c1ccc2[nH]ccc2c1"), ("quinoline", "c1ccc2ncccc2c1"),
    ("furan", "c1ccoc1"), ("thiophene", "c1ccsc1"), ("benzoicacid", "O=C(O)c1ccccc1"),
    ("salicylicacid", "O=C(O)c1ccccc1O"), ("anisole", "COc1ccccc1"), ("nitrobenzene", "O=[N+]([O-])c1ccccc1"),
    ("styrene", "C=Cc1ccccc1"), ("biphenyl", "c1ccc(-c2ccccc2)cc1"), ("acetophenone", "CC(=O)c1ccccc1"),
    ("benzaldehyde", "O=Cc1ccccc1"), ("chlorobenzene", "Clc1ccccc1"), ("toluene", "Cc1ccccc1"),
    ("cyclohexane", "C1CCCCC1"), ("piperazine", "C1CNCCN1"), ("morpholine", "C1COCCN1"),
    ("ethylacetate", "CCOC(C)=O"), ("lacticacid", "CC(O)C(=O)O"), ("glycine", "NCC(=O)O"),
    ("alanine", "C[C@@H](N)C(=O)O"), ("phenylalanine", "N[C@@H](Cc1ccccc1)C(=O)O"),
    ("tryptophan", "N[C@@H](Cc1c[nH]c2ccccc12)C(=O)O"), ("histidine", "N[C@@H](Cc1c[nH]cn1)C(=O)O"),
    ("cytosine", "Nc1cc[nH]c(=O)n1"), ("guanine", "Nc1nc2[nH]cnc2c(=O)[nH]1"),
    ("cocaine", "COC(=O)[C@H]1[C@@H](OC(=O)c2ccccc2)C[C@@H]2CC[C@H]1N2C"),
    ("procaine", "CCN(CC)CCOC(=O)c1ccc(N)cc1"), ("lidocaine", "CCN(CC)CC(=O)Nc1c(C)cccc1C"),
    ("amphetamine", "CC(N)Cc1ccccc1"), ("theobromine", "Cn1cnc2c1c(=O)[nH]c(=O)n2C"),
]


def largest_fragment(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    if "." in smi:
        frags = Chem.GetMolFrags(m, asMols=True, sanitizeFrags=True)
        if not frags:
            return None
        m = max(frags, key=lambda x: x.GetNumHeavyAtoms())
    return m


def read_source(source):
    if source == "curated":
        return list(CURATED)
    with open(source) as f:
        r = csv.DictReader(f)
        col = "smiles" if "smiles" in (r.fieldnames or []) else (r.fieldnames or ["smiles"])[0]
        return [(f"src_{i}", row[col]) for i, row in enumerate(r)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--source", default="curated", help="'curated' (R1) or a CSV with a smiles column")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-heavy", type=int, default=5)
    ap.add_argument("--max-heavy", type=int, default=45)
    ap.add_argument("--min-mw", type=float, default=0)
    ap.add_argument("--max-mw", type=float, default=650)
    ap.add_argument("--img-px", type=int, default=420)
    a = ap.parse_args()

    rows = read_source(a.source)
    if a.source != "curated":
        random.Random(a.seed).shuffle(rows)

    out_dir = Path(a.out)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    seen, kept, mws, nas = set(), [], [], []
    for name, smi in rows:
        m = largest_fragment(smi)
        if m is None:
            continue
        try:
            can = Chem.MolToSmiles(m)
        except Exception:
            continue
        if can in seen:
            continue
        na, mw = m.GetNumHeavyAtoms(), Descriptors.MolWt(m)
        if not (a.min_heavy <= na <= a.max_heavy and a.min_mw <= mw <= a.max_mw):
            continue
        seen.add(can)
        kept.append((name, can))
        mws.append(mw)
        nas.append(na)
        if len(kept) >= a.n:
            break

    recs = []
    for i, (name, can) in enumerate(kept):
        m = Chem.MolFromSmiles(can)
        AllChem.Compute2DCoords(m)
        d = rdMolDraw2D.MolDraw2DCairo(a.img_px, a.img_px)
        d.drawOptions().bondLineWidth = 2
        rdMolDraw2D.PrepareAndDrawMolecule(d, m)
        d.FinishDrawing()
        rel = f"images/mol_{i:03d}.png"
        (out_dir / rel).write_bytes(d.GetDrawingText())
        recs.append({"id": f"mol_{i:03d}", "name": name, "gold_smiles": can, "image_path": rel})
    (out_dir / "benchmark.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    print(f"generated {len(recs)} molecules from {a.source}")
    if recs:
        print(f"  heavy atoms: min {min(nas)} / median {int(st.median(nas))} / max {max(nas)}")
        print(f"  MW: min {min(mws):.0f} / median {st.median(mws):.0f} / max {max(mws):.0f}")


if __name__ == "__main__":
    main()
