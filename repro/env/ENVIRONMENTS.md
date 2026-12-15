# Environments

Three local Python environments and the Kaggle runtime produced the deployed models. Versions below are
read from the libraries (`versions.json`), and the Kaggle column is from
`work/kout/v13tan_check/casmi26-sub-v13tan.log`. `.venv_frigid` also exists, but no step here uses it.

| | `.venv` | `.venv_kg` | `.venv_msp` | Kaggle |
|---|---|---|---|---|
| Python | 3.12.3 (system) | 3.13.17 (uv-managed) | 3.13.17 (uv-managed) | 3.13.15 |
| torch | 2.14.1+cu130 | 2.11.0+cu128 | 2.11.0+cu128 | 2.11.0+cu128 |
| CUDA (torch build) | 13.0 | 12.8 | 12.8 | 12.8 (T4 GPU) |
| LightGBM | 4.7.0 | 4.6.0 | 4.6.0 | 4.6.0 |
| numpy | 2.5.4 | 2.1.3 | 2.1.3 | 2.1.3 |
| pandas | 3.1.0 | 2.3.3 | 2.3.3 | 2.3.3 |
| pyarrow | 26.0.0 | 23.0.1 | 23.0.1 | 23.0.1 |
| polars | 2.0.0 | 1.35.2 | 1.35.2 | not logged |
| scipy | 1.18.1 | 1.16.3 | 1.16.3 | 1.16.3 |
| scikit-learn | 1.9.1 | 1.6.1 | 1.6.1 | 1.6.1 |
| numba | 0.68.0 | 0.61.2 | 0.61.2 | 0.61.2 |
| llvmlite | 0.50.0 | 0.44.0 | 0.44.0 | 0.44.0 |
| threadpoolctl | 3.7.0 | 3.7.0 | 3.7.0 | 3.6.0 |
| RDKit | 2026.3.3 | 2026.3.3 | 2026.3.3 | 2026.03.3 |
| Packages | 156 | 90 | 125 | n/a |

`.venv_kg` and `.venv_msp` share 84 packages at identical versions, and `lib_lightgbm.so` has the same sha256 in
both. So the split between those two does not touch a LightGBM fit. `.venv` differs from them, and it fitted no
deployed LightGBM model.

Machine: Ubuntu 24.04.5, kernel 7.0.0-38-generic, AMD Ryzen 7 9800X3D (16 logical CPUs), 60.4 GiB RAM,
NVIDIA GeForce RTX 5090, driver 595.91.07. uv 0.13.5. GPU facts come from `/proc`; no GPU work was run.

## Which step ran where

`step_env.tsv` has 59 rows, each citing one line of evidence. `check_step_env.py` re-reads every citation.

| Part of the pipeline | Environment |
|---|---|
| Data preparation, splits, queries, library index | `.venv` |
| PubChem steps, `build_structdb2` | `.venv` |
| `precompute_maccs` | `.venv_kg` |
| `precompute_npl` | `.venv_msp` |
| Hard negatives (`prep_hardneg2`, `prep_hn_ik14`), `prep_db_target_fps` | `.venv` |
| `coc_ik14_hash` (inline) | `.venv_kg` |
| Encoder `enc_v6c` | `.venv_msp` |
| GLACIER data, MAGMa, FT, FT2, FT3, slim | `.venv_msp` |
| DreaMS embeddings and slim | `.venv_msp` |
| Window and feature tables (`run_features`) | `.venv_msp` |
| Stage 1 (`train_stage1`), stage A (`cv_ranker`) | `.venv_kg` |
| `fix_labels` | `.venv` |
| Stage B tables and fit, parent ranker, `parent_gl`, `fit.py` | `.venv_msp` |
| Packaging, wheels | `.venv_msp` |
| Visible-test scoring, Kaggle CLI | `.venv` |
| Paired comparisons (evaluation only) | `.venv_kg` |

Evidence is of three kinds: a driver line in `work/`, a command in the session transcript, or the writer stamp in a
parquet footer (`parquet_footers.tsv`). Most of the data layer has no driver script, so the transcript and footers
are its only record. pandas 3.1.0 with pyarrow 26.0.0, or Polars 2.0.0, exist only in `.venv`. pandas 2.3.3 with
pyarrow 23.0.1 means `.venv_kg` or `.venv_msp`, and a footer cannot tell those two apart.

### Corrections to other records

- `docs/SOLUTION.md:149-150` calls `.venv_kg` "evaluation tools" and `.venv` "Kaggle CLI, visible-test scoring". In
  fact `.venv_kg` trained stage 1 and stage A, and `.venv` ran data preparation, the database build and `fix_labels`.
- The same line says Python always runs with `-I`. Seven rows do not: MAGMa twice, FT, FT2, FT3, `run_glacier_sb` and
  the local `kaggle_infer` run. They need `PYTHONPATH`, which `-I` ignores.
- The audit's fix at `confirmed[20]` says to run the five orphan inputs under `.venv`. That holds for the four query
  tables, but `coc_ik14_hash.npy` ran under `.venv_kg` (transcript L31821).

### Settings a freeze does not carry

- ms-pred and the DGL stub are not installed in `.venv_msp`. They are found through `PYTHONPATH`, so neither is
  in a freeze. GLACIER and MAGMa run from `ext/ms-pred` with `PYTHONPATH=../dgl_stub:src`. Stage B runs from
  the project root with `PYTHONPATH=ext/dgl_stub:ext/ms-pred/src`.
- `TORCH_DISABLE_NATIVE_JIT=1` is set on the torch steps.
- `ext/dgl_stub` is our own code, and the ms-pred patch does not include it. The copy shipped in the models dataset
  is `kaggle/ds_models13_v13t/code/dgl`.

## Rebuilding

```
repro/env/rebuild_env.sh .venv_msp /path/to/target ROOT
```

A freeze alone is not enough, for three reasons, all handled in `rebuild_env.sh` and `indexes.sh`:

1. `torch` has a local version, which only the PyTorch index carries (`whl/cu128`, and `whl/cu130` for `.venv`).
2. `torch-scatter` comes from `https://data.pyg.org/whl/torch-2.11.0+cu128.html`. `pygmtools` is built from git at
   commit `5b7b3f84a34528e455a6df6404822c306aa45dc1`. This is the one row where the freeze differs from the audit's
   draft, which said `pygmtools==0.6.0`. That pin would install the PyPI wheel instead of this build. I did not test
   whether the two differ.
3. In `.venv_kg`, install order changes the files. See below.

`tree_manifest.sha256` holds the hash of the sha256 listing of every installed package file, so a rebuilt environment
can be checked against ours without access to ours. Run `tree_manifest.py` on the rebuild and compare hashes.
`rebuild_proof.sh` does this.

### NCCL overlap in `.venv_kg`

torch requires `nvidia-nccl-cu12==2.28.9`. xgboost, added on 2026-10-25 at 17:55Z, pulled in
`nvidia-nccl-cu13==2.32.3`. Both wheels write to `nvidia/nccl/`, on 45 shared paths. Since that install, 44 files
including `libnccl.so.2` hold the cu13 bytes and differ from the cu12 `RECORD`. The freeze cannot show this. A plain
`uv pip sync` gave an identical freeze with different `libnccl.so.2` bytes, so `rebuild_env.sh` installs cu13 last,
matching the original order.

The deployed `.venv_kg` steps after that time were `coc_ik14_hash`, stage 1 and stage A. `structdb.py` and `cv_ranker.py`
never import torch. `train_stage1.py` loads torch only through `featurize.py:3`, for a constant list, and `import torch`
does map `libnccl.so.2`. `lib_lightgbm.so` has no reference to NCCL, so the overlap cannot reach a LightGBM fit. That
is a reading of the code and the library. No model was refitted to test it.

### Proof, 2026-11-01

Each environment was rebuilt in a new directory from public downloads alone (`--no-cache`), then compared with the
live one. "Files" counts every package file named in a wheel `RECORD`, compared by sha256. Console scripts in `bin/`,
dist-info files written at install time and `__pycache__` are left out, because they vary by location or installer.

| Env | Pins found on public indexes, no cache | Freeze of the rebuild | Files byte-identical |
|---|---|---|---|
| `.venv` | 156 of 156 | byte-identical | 37,272 of 37,272 |
| `.venv_kg` | 90 of 90 | byte-identical | 29,222 of 29,222 |
| `.venv_msp` | 124 of 124, plus the `pygmtools` commit on GitHub | byte-identical | 35,066 of 35,066 |

Results are in `repro/_proof/envs/` (`RESULT.txt`, `REBUILD_RESULT.tsv`, `PINS_RESULT.tsv`). The file comparison also
shows that nothing in `.venv` or `.venv_msp` was edited in place: every file matches its wheel `RECORD`. In `.venv_kg`
the only 44 that do not are the NCCL files described above.

Limits: the rebuilds ran on this machine, so the OS, glibc, GPU driver and base Python install were the same. Nothing
was run or trained inside a rebuilt environment. No GPU was used.

## Install history

From `install_history.tsv` (dist-info times) and the session transcript. Nothing was installed after these.

| Env | Time (UTC) | Transcript | Installed |
|---|---|---|---|
| `.venv` | 10-23 01:17 | L110 | `uv venv --python 3.12`, kaggle |
| `.venv` | 10-23 01:23 | L442 | numpy pandas pyarrow polars rdkit==2026.3.3 scikit-learn lightgbm xgboost matplotlib tqdm ipykernel nbconvert jupyter numba |
| `.venv` | 10-23 01:24 | L454 | torch from `whl/cu130` |
| `.venv_kg` | 10-23 02:24 | L1707 | `uv venv --python 3.13`, numpy==2.1.3 pandas==2.3.3 polars==1.35.2 pyarrow==23.0.1 scipy==1.16.3 scikit-learn==1.6.1 lightgbm==4.6.0 numba==0.61.2 rdkit==2026.3.3, torch==2.11.0 from `whl/cu128` |
| `.venv_kg` | 10-23 08:38 | L4808 | pytorch-lightning==2.6.6 einops omegaconf h5py pathos tqdm pyyaml matplotlib seaborn platformdirs torchdata |
| `.venv_kg` | 10-25 17:55 | L30643 | catboost xgboost |
| `.venv_msp` | 10-23 02:28 | L1886 | `uv venv --python 3.13`, torch==2.11.0 from `whl/cu128`, torch_scatter from the PyG page, rdkit==2026.3.3 numpy==2.1.3 pandas==2.3.3 scikit-learn==1.6.1 pytorch-lightning einops omegaconf h5py pathos linsatnet tqdm pyyaml matplotlib platformdirs, pygmtools from git |
| `.venv_msp` | 10-23 02:30 | L1911 | seaborn cairosvg ipdb pubchempy torchdata, plus modules found missing by the import loop in that command |
| `.venv_msp` | 10-23 02:35 | L2052 | numba==0.61.2 polars==1.35.2 pyarrow==23.0.1 scipy==1.16.3 lightgbm==4.6.0 |
| `.venv_msp` | 10-23 02:46 | L2382 | tensorboard |
| `.venv_msp` | 10-23 02:53 | L2497 | pip |

So the freezes describe the environments as they were when the deployed steps ran, with one exception:
`precompute_maccs` (10-23 09:08Z) ran before the six packages of the 10-25 install existed in `.venv_kg`.

## Files

| File | What it is |
|---|---|
| `freeze_.venv.txt`, `freeze_.venv_kg.txt`, `freeze_.venv_msp.txt` | Raw `uv pip freeze` output |
| `versions.json` | Versions read from the libraries, machine facts, `uv pip check` results |
| `install_history.tsv` | Packages grouped by dist-info time |
| `step_env.tsv` | Step to environment, with evidence |
| `parquet_footers.tsv` | Writer stamps of 20 key tables |
| `ms_pred_patch_blobs.tsv` | Full git blob ids for `../ms-pred-casmi.patch` |
| `tree_manifest.sha256` | Hash of each environment's file listing |
| `freeze_envs.py`, `version_probe.py`, `parquet_footers.py` | Produce the records above |
| `export_ms_pred_patch.py`, `verify_ms_pred_patch.py` | Export and prove the patch |
| `rebuild_env.sh`, `indexes.sh`, `check_pins.sh`, `tree_manifest.py` | Rebuild, and check the public indexes and file trees |
| `check_step_env.py`, `proof_envs.sh`, `rebuild_proof.sh` | Rerun the proofs |

All scripts take the project root as an argument or from `CASMI_ROOT`, defaulting to the current directory.
