# CASMI 2026 on Kaggle: 104th-place solution

This is the code behind our final submissions to the Kaggle competition
[Enveda CASMI 2026: molecule identification from mass spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra),
with a driver that rebuilds every model and Kaggle dataset from public inputs. Our final submission scored 0.400 on the
private leaderboard, 104th of 7,424 teams. [`docs/WRITEUP.md`](docs/WRITEUP.md) describes the method.

The repository holds no data and no model weights. "What is not here" below lists what to fetch.

## How a test molecule is ranked

```mermaid
flowchart TD
    Q["Test molecule: all of its spectra pooled into one query"] --> R["Retrieve candidates within ±10 ppm of its neutral mass"]
    DB[("Structure database: 90.4 M structures from PubChem, COCONUT and the training set")] --> R
    R --> F["Stage-1 features: our spectrum encoder, library matching, spectral analogs, DreaMS, popularity"]
    F --> S1["Stage-1 LambdaRank keeps the best 300"]
    S1 --> A["Stage A: LambdaRank with in-silico fragmentation features"]
    A --> G["Generate novel candidates: isomers, analog edits, edits of database parents"]
    A --> B["Stage B: LambdaRank with GLACIER forward-model features, mean of four models"]
    G --> B
    B --> P["Post-processing: per-source priors, library-familiarity prior"]
    P --> O["25 SMILES per molecule"]
```

## Layout

| Path | Contents |
|---|---|
| `repro/rebuild_all.sh` | The driver: 97 ordered steps from the raw inputs to the Kaggle dataset folders, each with its script, interpreter, inputs, outputs and expected time. `repro/STEPS.md` has the same list as a table |
| `repro/check_rebuild.py` | Checks the driver without running it: syntax, step order, undefined variables, kernel settings, and kernel md5s against `repro/manifests` |
| `repro/fetch_inputs.md` | Every raw input with its URL, version, size and md5, plus the download commands |
| `repro/env/` | Freeze files and `rebuild_env.sh` for the three Python environments |
| `repro/manifests/` | md5 of every file of the eight kernels from `sub_v13tan` on, and of every Kaggle dataset they mount |
| `repro/overlays/`, `repro/parent_rerank/` | Inference overlays and the parent re-rank model of the last kernels |
| `repro/licences/` | Third-party licence texts (credits and citations are in `NOTICE`) |
| `src*/` | Code trees, frozen as they ran (next table) |
| `kaggle/sub_*` | The nine submitted kernels of the final lineage (`sub.py` and `kernel-metadata.json`) |
| `kaggle/ds_*` | Code and metadata of the Kaggle datasets those kernels mount; the driver adds the model files |
| `ext/dgl_stub` | A minimal stand-in for DGL used by GLACIER; `ext/README.md` covers the third-party checkouts |
| `docs/` | The write-up, its charts (`docs/img/`) and the script that draws them (`docs/tools/charts.py`) |

The code trees are frozen copies. A later tree never changed an earlier one, so each model traces back to the exact code
that trained it. The driver uses them like this:

| Tree | Used for |
|---|---|
| `src` | Data preparation, splits, simulated queries, PubChem processing, the structure database and GLACIER training data (most of S01-S29) |
| `src_v7_bak_20261024` | The tree the structure database was built with; `repro/build_structdb2.sh` mounts it as `src` |
| `src_v8`, `src_v10` | Read by the provenance checks of two hash tables (`repro/prove_coc_hash.sh`, `repro/prep_coc_hash.py`) |
| `src_v10r` | Encoder, feature tables, stage 1, stage A and the first stage-B tables (S28, S42-S56) |
| `src_v11`, `src_v12` | GLACIER scoring of stage-B pairs, stage-B training, the v11 generator |
| `src_v13` | The v13 generator, the learned parent ranker and the stage-B blend models (S61-S64, S67-S69) |
| `src_v13t` | Packaging, and the inference code of the main Kaggle dataset (S73, S77) |
| `src_v13tp`, `src_v13tb` | Inference overlays: the parent re-rank (`casmi26-parentrr`) and the stage-B blend (`casmi26-v13tb`) |

Some research scripts in the `src_v13*` trees contain absolute paths from our machine. The driver does not run them. We
left every file byte-identical to what ran, so the md5 manifests still match.

## Final submissions

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/scores-dark.svg">
  <img alt="Dot plot of public and private leaderboard scores for ten kernels. Public scores sit between 0.455 and 0.475. Private scores sit between 0.387 and 0.405, except the rebuild of v13tabrfg with new seeds, which scored 0.428 private and 0.455 public. The two finals, v13tap and v13tabrfg, scored 0.400 and 0.398 private." src="docs/img/scores-light.svg">
</picture>

| Kernel | Public | Private |
|---|---:|---:|
| `kaggle/sub_v13tap` | 0.475 | 0.400 |
| `kaggle/sub_v13tabrfg` (recipe of record; the driver's default target) | 0.469 | 0.398 |

`sub_v13tabrfg` pins Kaggle's `torch 2.11.0+cu128` GPU image by digest and runs on a T4 without internet. `sub_v13tap`
has no pin. It ran on the same image when we submitted it, but Kaggle's default image has since moved to cu130, where our
`torch_scatter` wheel does not load and GLACIER falls back to stage A. To rerun it, copy `docker_image` and
`machine_shape` from `sub_v13tabrfg/kernel-metadata.json`.

## Reproducing

Our run used 16 CPUs, 60 GB of RAM and one GPU. With its steps run one after another, the driver takes about 60 hours.
The structure database build alone needs about 25 GB of free disk, and our whole working tree, experiments included, was
about 175 GB.

1. Download every input in `repro/fetch_inputs.md` and check the md5s. The competition data comes from the competition
   page and needs a Kaggle account that accepted the rules.
2. Clone ms-pred at the pinned commit and apply our patch, as `ext/README.md` shows. Put the GLACIER and DreaMS
   checkpoints in `ext/weights/`.
3. Build the Python environments with `repro/env/rebuild_env.sh .venv .venv`, then the same for `.venv_kg` and
   `.venv_msp`. This needs `uv`. `.venv` uses Python 3.12.3 and the other two use 3.13.17.
4. Run `python3 repro/check_rebuild.py --no-table`, which checks the driver without running anything. On a fresh tree it
   also lists every file that is not built yet; that is expected, and any other error is real. Then run
   `CASMI_ROOT=$PWD repro/rebuild_all.sh`. The driver never overwrites: it skips a step whose outputs exist and stops at
   a half-finished one. `FROM`, `TO` and `ONLY` select steps, and the header of `rebuild_all.sh` lists every option.
5. Steps S72-S84 and P01-P06 assemble the dataset folders under `kaggle/ds_*` and test each kernel locally with
   `repro/test_package.sh`. Upload the folders as Kaggle datasets under your account, change the dataset ids in the
   kernel's `kernel-metadata.json`, and push the kernel. The kernels also mount Kaggle's RDKit wheel dataset
   `metric/rdkit-2026-3-3-wheel`.

### What a rebuild reproduces

Many intermediate files rebuild byte for byte from the raw inputs, among them the query sets, the hash tables, both
slimmed checkpoints and the packaging of the main model dataset. Two inputs cannot be rebuilt from today's public
sources, so they ship as data.

The first is our PubChem snapshot of 2026-10-22. NCBI replaces its Extras files in place, and on 2026-11-01 three of the
live files already matched none of NCBI's archived versions. The encoder's hard-negative pool (`hn2_smiles.parquet`,
`hn2_cid_ik14.tsv`, `hn2_ik14_hash.npy`) depends on it.

The second is the structure database `structdb2`, published to Kaggle as `casmi26-structdb`. Its rows match the raw
sources, but 20 of its 23 files have a row order that changes from run to run (a polars `group_by` without
`maintain_order`), and which duplicate COCONUT row survives depends on the CPU's SIMD level. Feature tables store row
numbers into it, so our models work only with our table. `repro/structdb2.manifest.tsv` gives sha256 and row digests for
all 48 files.

Neither is public; we can share both with the competition hosts on request. With a fresh PubChem download and your own
table, the driver still runs end to end and gives equivalent models, though not identical ones.

Trained models differ in their bytes even when the inputs are identical. Some LightGBM fits ran without
`deterministic=true`, and the encoder and GLACIER trained on the GPU with fixed seeds, but we have not shown that a second
run repeats their bytes.

### Evidence that the recipe reproduces

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/rebuild-dark.svg">
  <img alt="Rebuild minus production on four measures. CV board view F: -0.0007, 95% CI -0.0039 to +0.0027. CV board view O: +0.0003, 95% CI -0.0027 to +0.0036. Public leaderboard: -0.014. Private leaderboard: +0.030." src="docs/img/rebuild-light.svg">
</picture>

We rebuilt the whole chain in a fresh root with new seeds for the encoder, the GLACIER fine-tunes and every ranker. On our
CV board, the rebuild minus production was −0.0007 (95% CI −0.0039 to +0.0027) on one view and +0.0003 (−0.0027 to
+0.0036) on the other. Its kernel scored 0.455 public and 0.428 private, against 0.469 and 0.398 for production.

## What is not here

- The competition data. It is CC BY-NC 4.0 and the rules forbid redistribution; download it from the competition page.
- PubChem, COCONUT, MassSpecGym, and the GLACIER and DreaMS checkpoints. Fetch them from their sources
  (`repro/fetch_inputs.md`).
- Our trained models and the built Kaggle datasets, which the driver rebuilds.
- The third-party wheels of the `casmi26-wheels` dataset. Their names and versions are in
  `repro/manifests/ds_wheels.tsv` and `NOTICE`.
- Our internal logs, notebooks and verification records.

## Licence

Our code is under the MIT licence (`LICENSE`). Third-party code, data and weights keep their own licences, listed in
`NOTICE`.
