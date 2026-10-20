# NVIDIA R1-R3 OCSR benchmarks

NVIDIA scored OCSRGlyph on three image-to-SMILES test sets: R1 (50 well-known molecules), R2 (200 random
drug-like RDKit renders) and R3 (250 real-world crops from MolParser-7M's WildMol-10k). This folder rebuilds
those sets, scores OCSRGlyph on them, and retrains OCSRGlyph with MolParser data. Everything for this work lives
here; the rest of the repo is unchanged.

| file | purpose |
|---|---|
| `upstream/` | NVIDIA's builders, scorer, row selections and README, copied unmodified (2026-10-16) |
| `build.py` | rebuilds R1-R3 and checks them against NVIDIA's files and row selections |
| `eval_ocsrglyph.py` | runs an OCSRGlyph checkpoint on R1-R3, scored with `upstream/score.py` |
| `holdout.py` | the R3 / WildMol-10k hold-out sets shared by the two dataset builders below |
| `decontaminate.py` | copies OCSRGlyph's four training CSVs without R3's molecules |
| `prepare_molparser_train.py` | writes MolParser images as an extra OCSRGlyph training source, R3 held out |
| `cluster/` | powerline Slurm jobs: data prep, training runs, evaluation |

Nothing under `data/` is committed; R3 and the MolParser sources are CC-BY-NC-SA-4.0.

## Rebuild and score

    uv run nvidia_ocsr_benchmarks/build.py                                  # R1-R3 into data/
    uv run --extra ocsr python nvidia_ocsr_benchmarks/eval_ocsrglyph.py     # released weights
    uv run --extra ocsr python nvidia_ocsr_benchmarks/eval_ocsrglyph.py --checkpoint step100000.pth --name mine

The released OCSRGlyph reproduces NVIDIA's numbers:

| round | exact | ikey | graph | valid |
|---|---|---|---|---|
| R1 (50) | 1.000 | 1.000 | 1.000 | 1.000 |
| R2 (200) | 0.905 | 0.905 | 0.920 | 0.995 |
| R3 (250) | 0.528 | 0.540 | 0.596 | 0.928 |

R1 matches NVIDIA's shipped labels byte for byte and its images pixel for pixel (9 PNGs differ only in
encoding). Padding R3 images to square instead of stretching them lowered R3 exact to 0.500.

## Training data

OCSRGlyph's published recipe trains on PubChem-1M, USPTO-680K, Stereo-200K and `adjacent_ring`, and uses no
MolParser-7M data. Each run below keeps the recipe fixed (100k steps, effective batch 256, 8 GPUs) and adds one
MolParser source through the trainer's `--realimg_csv` option:

| run | extra MolParser source | held out |
|---|---|---|
| `control` | none | - |
| `sft_real` | `sft_real` | every molecule and image in WildMol-10k |
| `sft_real_wildmol` | `sft_real` + `test_simple_10k` | R3's molecules and images |
| `full` | `sft_real` + `test_simple_10k` + `valid` (each x3) + `pretrain_synthetic_7M` | R3's molecules and images |

In `full` the real splits are written three times so each real image is seen about as often as in
`sft_real_wildmol` despite the added synthetic rows; `full` vs `sft_real_wildmol` isolates the synthetic data.

MolParser rows are kept when they are plain molecules: the extended SMILES is cut at `<sep>`, and rows with
`*`, `<`, `>`, anything after `<sep>`, an RDKit parse failure or a canonical SMILES over 254 characters are
dropped. Labels are RDKit canonical isomeric SMILES.

**Overlap with R3.** A training row overlaps R3 when its molecule matches an R3 molecule (canonical SMILES,
stereo ignored) or its image is byte-identical to an R3 image. `decontaminate.py` and
`prepare_molparser_train.py` remove every such row, so no run sees an R3 molecule in any drawing.

## Results

Round 1 (commit `3c76925`, checkpoints `ocsrglyph-r3-<run>`, scores `eval_out/<run>/`) trained on the original
four sources, which share molecules with R3, two of them as copies of the same USPTO-680K patent figure
(mol_242, mol_078). Scores on the R3 molecules absent from training matched the full-set scores:

| run | R1 | R2 | R3 exact / graph | USPTO-5719 A / C |
|---|---|---|---|---|
| released | 1.000 | 0.905 | 0.524 / 0.592 | 93.76 / 96.15 |
| `control` | 0.980 | 0.935 | 0.340 / 0.380 | 93.08 / 95.59 |
| `sft_real` | 1.000 | 0.965 | 0.800 / 0.892 | 93.53 / 95.96 |
| `sft_real_wildmol` | 0.980 | 0.970 | 0.796 / 0.888 | 93.57 / 95.75 |

Round 2 (current scripts, checkpoints `ocsrglyph-r3clean-<run>`) trains all four runs with R3's overlap removed.

## Running on powerline

From a checkout of this branch:

    bash nvidia_ocsr_benchmarks/cluster/submit.sh                      # all four runs
    bash nvidia_ocsr_benchmarks/cluster/submit.sh control sft_real     # a subset

This submits data prep (finished steps are skipped), then one training run per node with an eval job after
each; `full` also waits on `prep_full.sbatch`, which downloads `pretrain_synthetic_7M` (~122 GB). Outputs land
under `$GLYPH_DATA_ROOT` (default `/data/abou/glyph/ocsr-r3`): checkpoints in
`checkpoints/ocsr/ocsrglyph-r3clean-<run>/`, scores in `eval_out/ocsrglyph-r3clean-<run>/`, logs in `logs/`.
