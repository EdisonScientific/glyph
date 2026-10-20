# OCSR benchmark rounds R1-R3: how they were built

Three image -> SMILES test sets of increasing difficulty. Each is a list of molecules with a gold
canonical SMILES and one image per molecule. Scoring is on the canonical isomeric SMILES (`exact`),
with InChIKey match (`ikey`) and match without stereochemistry (`graph`) reported next to it.

| | R1 | R2 | R3 |
|---|---|---|---|
| n | 50 | 200 | 250 |
| molecules | 50 well-known small molecules (drugs, metabolites, amino acids, simple aromatics) | random drug-like molecules from a SMILES CSV | real depictions cropped from papers and patents (WildMol-10k) |
| images | rendered by us (RDKit, 420x420) | rendered by us (RDKit, 420x420) | the dataset's own images |
| what it tests | sanity check; recall of famous molecules inflates scores | clean-render recognition at drug-like size (median 24 heavy atoms, MW 344) | real-world recognition (median 28 heavy atoms) |
| shipped here | the data (`r1/`) | the recipe + row indices | the selection rule + row indices |

## Files

| file | purpose |
|---|---|
| `r1/` | R1 as built: `benchmark.jsonl` + 50 images. Gold SMILES are canonical RDKit isomeric SMILES. |
| `make_r1_r2.py` | builds R1 (curated list) and R2 (random sample of any SMILES CSV) with the same filters and rendering we used |
| `r2_indices.json` | which rows of the source CSV our R2 used, in order |
| `make_r3.py` | rebuilds R3 from the public MolParser-7M download |
| `r3_indices.json` | the 250 parquet rows R3 used, in order |
| `score.py` | exact / ikey / graph / valid scoring of a predictions file |

Dependencies: `rdkit`; `pyarrow`, `pillow` and `huggingface_hub` for R3. Our numbers used RDKit 2025.09.1.

## R1 - 50 well-known molecules

`python make_r1_r2.py --out r1 --source curated --n 50 --min-heavy 5 --max-heavy 45 --max-mw 650`
rebuilds `r1/` byte for byte (the curated list is inside the script). R1 is saturated for current frontier
models and specialists (several reach 1.00), because famous molecules are memorised; keep it as a smoke test.

## R2 - random drug-like molecules

Recipe: read a SMILES CSV with a `smiles` column, shuffle rows with `random.Random(42)`, keep the largest
fragment (strips salts), canonicalise, drop duplicates, keep 12-50 heavy atoms and MW 200-700, stop at 200.
Render with RDKit Cairo (420x420, bond line width 2, default 2D coordinates).

    python make_r1_r2.py --out r2 --source <your.csv> --n 200 --seed 42 \
        --min-heavy 12 --max-heavy 50 --min-mw 200 --max-mw 700

**Source dataset:** our R2 used the 9,000-molecule file `tests/data/pretrain/train.csv` of our public KERMT
repository, https://github.com/NVIDIA-BioNeMo/KERMT (Apache-2.0), direct link
https://github.com/NVIDIA-BioNeMo/KERMT/blob/main/tests/data/pretrain/train.csv. Download it and run the command
above with `--source train.csv` to reproduce our R2 exactly; `r2_indices.json` lists the 0-based data rows it picked (header
excluded). To get the same kind of benchmark from your own corpus (for example a ZINC15 or ChEMBL subset),
point `--source` at it. Use a corpus the model under test has not been trained on.

## R3 - real-world depictions

R3 is the first 250 usable rows of the `test_simple_10k` split of MolParser-7M (WildMol-10k;
huggingface.co/datasets/UniParser/MolParser-7M). Selection has no randomness: walk the rows in file order,
cut each SMILES at `<sep>`, skip rows that are empty or still carry `*`, `<` or `>` (Markush / markup), skip
rows RDKit cannot parse, skip a canonical SMILES already taken, stop at 250. That is parquet rows 0-287.

    python make_r3.py --out r3                                  # applies the rule
    python make_r3.py --out r3 --indices r3_indices.json        # or takes the listed rows

The script downloads the parquet itself at revision `f37e164f179c7cd8470fc879422c29af2c47874c`. The images it
writes are the dataset's own images.
**Licence:** MolParser-7M is CC-BY-NC-SA-4.0. We do not ship its data, only the row selection; your use of
the data you download is under that licence.

Caveat when reading R3 scores: the images, depiction style and gold labels come from MolParser's own
pipeline, so MolParser-family models have a home-field advantage. R2 is the cleaner cross-model comparison.

## Scoring

    python score.py --bench r2/benchmark.jsonl --pred preds.jsonl      # preds: {"id": "mol_000", "smiles": "..."}

`exact` is the primary metric. `ikey` also forgives notation differences, e.g. a sodium salt written as an ion
pair in the gold and covalently in the prediction. We report both.
