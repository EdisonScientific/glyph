#!/usr/bin/env python
"""Score predictions against a benchmark.jsonl.

  python score.py --bench r2/benchmark.jsonl --pred preds.jsonl
preds.jsonl: one {"id": "mol_000", "smiles": "..."} per line (a missing or unparsable SMILES counts as wrong).
Reports, as fractions of the benchmark size:
  exact  canonical isomeric SMILES equal to gold (primary metric)
  ikey   InChIKey equal (forgives notation differences such as a covalent vs ionic salt)
  graph  equal after dropping stereochemistry
  valid  RDKit can parse the prediction
"""
import argparse, json
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def canon(s, iso=True):
    m = Chem.MolFromSmiles(s) if s else None
    return Chem.MolToSmiles(m, isomericSmiles=iso) if m is not None else None


def ikey(s):
    m = Chem.MolFromSmiles(s) if s else None
    try:
        return Chem.MolToInchiKey(m) if m is not None else None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--pred", required=True)
    a = ap.parse_args()
    gold = {r["id"]: r["gold_smiles"] for r in map(json.loads, open(a.bench))}
    pred = {r["id"]: r.get("smiles") for r in map(json.loads, open(a.pred))}
    n = len(gold); c = dict(exact=0, ikey=0, graph=0, valid=0)
    for k, g in gold.items():
        p = pred.get(k)
        if canon(p) is None:
            continue
        c["valid"] += 1
        c["exact"] += canon(p) == canon(g)
        c["ikey"] += ikey(p) == ikey(g)
        c["graph"] += canon(p, False) == canon(g, False)
    print(f"n={n}  " + "  ".join(f"{k}={v / n:.3f}" for k, v in c.items()))


if __name__ == "__main__":
    main()
