# NVIDIA R1-R3 OCSR benchmarks

NVIDIA scored OCSRGlyph on three image-to-SMILES test sets (R1 well-known molecules, R2 random drug-like
renders, R3 real-world crops from MolParser-7M's WildMol-10k). This folder rebuilds those sets, scores
OCSRGlyph on them, and holds the experiment that retrains OCSRGlyph with MolParser real-world data.

| file | purpose |
|---|---|
| `upstream/` | NVIDIA's builders, scorer, row selections and README, copied unmodified (2026-10-16) |
| `build.py` | rebuilds R1-R3 and checks them against NVIDIA's files and row selections |
| `eval_ocsrglyph.py` | runs an OCSRGlyph checkpoint on R1-R3, scored with `upstream/score.py` |
| `prepare_molparser_train.py` | writes MolParser real-world images as an extra OCSRGlyph training source, R3 held out |
| `holdout.py` | the R3 / WildMol-10k hold-out sets shared by the dataset builders |
| `decontaminate.py` | writes copies of OCSRGlyph's four training CSVs with R3's molecules removed |
| `cluster/` | powerline Slurm jobs: data prep, training runs, evaluation |

Nothing under `data/` is committed; R3 and the MolParser training sources are CC-BY-NC-SA-4.0.

## Rebuild and score

    uv run nvidia_ocsr_benchmarks/build.py
    uv run --extra ocsr python nvidia_ocsr_benchmarks/eval_ocsrglyph.py

The released OCSRGlyph reproduces NVIDIA's numbers:

| round | exact | ikey | graph | valid |
|---|---|---|---|---|
| R1 (50) | 1.000 | 1.000 | 1.000 | 1.000 |
| R2 (200) | 0.905 | 0.905 | 0.920 | 0.995 |
| R3 (250) | 0.528 | 0.540 | 0.596 | 0.928 |

R1 matches NVIDIA's shipped labels byte for byte and its images pixel for pixel (9 PNGs differ only in
encoding). Padding R3 images to square instead of stretching them lowers R3 exact to 0.500.

## Retraining with MolParser real-world data

OCSRGlyph's published recipe trains on PubChem-1M, USPTO-680K, Stereo-200K and `adjacent_ring`; it uses no
MolParser-7M data. MolParser's `sft_real` split holds 91,166 hand-labelled real crops, about half of them
ordinary molecules. It overlaps MolParser's own test split: 14 R3 images appear byte for byte in
`sft_real`, and 75 of R3's 250 molecules appear in it.

Everything else in the recipe is fixed (100k steps, effective batch 256, 8 GPUs). Each run adds one MolParser
source at repeat 1 through the trainer's existing `--realimg_csv` option, which `scripts/train_ocsrglyph.sh`
passes only when `REALIMG_CSV` is set:

| run | extra MolParser source | rows | held out |
|---|---|---|---|
| `control` | none (published recipe) | 0 | - |
| `sft_real` | `sft_real` | 39,998 | every molecule and image in `test_simple_10k` |
| `sft_real_wildmol` | `sft_real` + `test_simple_10k` | 50,992 | R3's molecules and images |
| `full` | `sft_real` + `test_simple_10k` + `valid` + `pretrain_synthetic_7M` | - | R3's molecules and images |

Held-out molecules are matched without stereochemistry, images by md5 (`holdout.py`). A separate check of the
first two sources against R3 found no shared molecules, no identical images and no perceptual-hash
near-duplicates.

**Round 1** (commit `3c76925`, checkpoints `ocsrglyph-r3-<run>`, scores `eval_out/<run>/`) trained the first
three runs on the original four sources, which share 15 of R3's 250 molecules (PubChem-1M 8, USPTO-680K 7,
Stereo-200K 4). Scores on the other 235 R3 molecules matched the full-set scores, so the overlap did not drive
the results:

| run | R1 | R2 | R3 exact / graph | USPTO-5719 A / C |
|---|---|---|---|---|
| released | 1.000 | 0.905 | 0.524 / 0.592 | 93.76 / 96.15 |
| `control` | 0.980 | 0.935 | 0.340 / 0.380 | 93.08 / 95.59 |
| `sft_real` | 1.000 | 0.965 | 0.800 / 0.892 | 93.53 / 95.96 |
| `sft_real_wildmol` | 0.980 | 0.970 | 0.796 / 0.888 | 93.57 / 95.75 |

**Round 2** (current scripts) removes those molecules: `decontaminate.py` writes R3-free copies of the four
original CSVs under `datasets/ocsr/r3_clean/`, and every training run reads them, so no run sees an R3 molecule.

## Running on powerline

From a checkout of this branch:

    bash nvidia_ocsr_benchmarks/cluster/submit.sh                      # all four runs
    bash nvidia_ocsr_benchmarks/cluster/submit.sh control sft_real     # a subset

This submits data prep (finished steps are skipped), then one training run per node with an eval job after
each; `full` also waits on `prep_full.sbatch`, which downloads `pretrain_synthetic_7M` (~122 GB). Outputs land
under `$GLYPH_DATA_ROOT` (default `/data/abou/glyph/ocsr-r3`): checkpoints in
`checkpoints/ocsr/ocsrglyph-r3clean-<run>/`, scores in `eval_out/ocsrglyph-r3clean-<run>/`, logs in `logs/`.
