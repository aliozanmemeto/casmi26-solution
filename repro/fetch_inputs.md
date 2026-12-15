# Raw inputs of the rebuild

`repro/rebuild_all.sh` starts from the files below. All paths are from the project root. Step S00 (`repro/preflight.sh`) stops when one is missing. Nothing else from outside the repository enters the deployed models.

**The exact PubChem files can no longer be downloaded.** PubChem replaces its Extras files in place. On 2026-11-01 the live CID-Mass, CID-SMILES and CID-InChI-Key matched none of Extras, Monthly/2026-10-18, Weekly/2026-10-18 or Weekly/2026-10-25, and the Daily listing starts at 10-23 (audit gap 28). A fresh download gives a newer table, so everything derived from it will differ: the candidate database, the hard-negative pool, then every model. To rebuild the deployed bytes, use the snapshot of 2026-10-22. Since 2026-12-10 its only copy is the private Kaggle dataset `aliozanmemetoglu/casmi26-bak-pubchem-1022` (each data file stored as `<name>.bin` and NCBI's md5 files as `<name>.md5.txt`; every file matched on 2026-12-10). The restore commands are in REPRODUCE.md section 0. Never create a new version of that dataset or delete it.

## Downloads

| Input | Path | Source | Version | Bytes | md5 |
|---|---|---|---|---:|---|
| Competition train | `data/comp/train.parquet` | Kaggle competition `enveda-CASMI26-molecule-id-mass-spectra` | file dated 2026-09-15, downloaded 2026-10-23 | 3,033,286,496 | b18b53c84c3c6a5cc2604322e54b19f0 |
| Competition test | `data/comp/test.parquet` | same zip | same | 4,848,729 | 750cc26aa497c52a84fc16cb00ef1209 |
| Sample submission | `data/comp/sample_submission.csv` | same zip | same | 43,619 | 22f8a1e3f655d023797f29e6e829ab5a |
| CID-Mass | `data/external/pubchem/CID-Mass.gz` | https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-Mass.gz | server date 2026-10-22 | 1,393,448,659 | ba1e5de9b21d594714562c1403665183 |
| CID-SMILES | `data/external/pubchem/CID-SMILES.gz` | same folder | 2026-10-22 | 1,488,689,744 | 5281b7fe09230297c7d0064c740c9e5a |
| CID-InChI-Key | `data/external/pubchem/CID-InChI-Key.gz` | same folder | 2026-10-22 | 7,379,379,341 | f08f527a8ddc818bd78a44b14f5aab5b |
| CID-Parent | `data/external/pubchem/CID-Parent.gz` | same folder | 2026-10-22 | 545,904,289 | 45c759258314e2d16013674386752418 |
| CID-SID | `data/external/pubchem/CID-SID.gz` | same folder | 2026-10-22 | 2,035,098,777 | 390269507e58b213f383fa511582c09d |
| CID-PMID | `data/external/pubchem/CID-PMID.gz` | same folder | 2025-08-29, the latest on the server, still the live file on 2026-11-01 | 326,400,588 | ea46bb397c50f3ee3e00fbe711222805 |
| CID-Patent | `data/external/pubchem/CID-Patent.gz` | same folder | 2026-10-22 | 6,598,443,543 | b10431911b26907a3b772fb8c8fec59b |
| CID-Synonym-filtered | `data/external/pubchem/CID-Synonym-filtered.gz` | same folder | 2026-10-22 | 981,322,950 | aa2ea0a0f68159fa804fa8e9b2bb0189 |
| COCONUT | `data/external/coconut/coconut_csv-10-2026.csv` | https://coconut.s3.uni-jena.de/prod/downloads/2026-10/coconut_csv-10-2026.zip | October 2026 release; the URL still answered on 2026-11-01 with the same size and date | zip 247,959,854, csv 699,882,314 | zip c62fe20fd6e4f8dc7b75cedef7037268, csv 7f902219abfbe19faf6d0dcb06ae0485 |
| GLACIER base checkpoint | `ext/weights/glacier_msg/best.ckpt` | link at `ext/ms-pred/README.md:372`, folder fetched as a zip (commands below) | MassSpecGym checkpoint, no version on the link; downloaded 2026-10-23 | zip 181,602,669, ckpt 181,602,423 | zip 1671cd45044f33f52ddb9c77c645415b, ckpt d7d3e3ec8834b753f883a3eab8395eaa |
| DreaMS checkpoint | `ext/weights/dreams/embedding_model.ckpt` | https://zenodo.org/api/records/10997887/files/embedding_model.ckpt/content | Zenodo record 10997887, downloaded 2026-10-23 | 1,241,290,418 | 4f6913c242b219b75e667dd1ed5add59 |

The md5 of each PubChem file is the value in NCBI's own `.md5` file, kept beside the download. `repro/DATA_MANIFEST.partial.tsv` and its finished form add sha256, licences and host threads.

The Dropbox folder has no version. If it changes, the checkpoint can only be checked by its md5 above.

## Commands

```bash
# Competition data. Needs a Kaggle account that accepted the rules.
mkdir -p data/raw data/comp
kaggle competitions download -p data/raw enveda-CASMI26-molecule-id-mass-spectra
unzip -o -q data/raw/enveda-CASMI26-molecule-id-mass-spectra.zip -d data/comp

# PubChem Extras. Skip this and restore the snapshot instead (REPRODUCE.md section 0); a new download is a different table.
mkdir -p data/external/pubchem && cd data/external/pubchem
for f in CID-Mass.gz CID-SMILES.gz CID-InChI-Key.gz CID-Parent.gz CID-SID.gz CID-PMID.gz CID-Patent.gz CID-Synonym-filtered.gz; do
  wget -c https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/$f
  wget -c https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/$f.md5
  md5sum -c <(awk -v f=$f '{print $1"  "f}' $f.md5)
done
cd -

# COCONUT
mkdir -p data/external/coconut && cd data/external/coconut
wget https://coconut.s3.uni-jena.de/prod/downloads/2026-10/coconut_csv-10-2026.zip
unzip -o -q coconut_csv-10-2026.zip
cd -

# ms-pred at the pinned commit with our patch. A clean clone rejects --init-checkpoint.
git clone https://github.com/coleygroup/ms-pred.git ext/ms-pred
git -C ext/ms-pred checkout 708148c2a8eb0c32120644436fefd2fe90cd2214
git -C ext/ms-pred apply ../../repro/ms-pred-casmi.patch

# GLACIER base checkpoint
# Note (2026-11-04, trigger check wf_68d757cb-326): ms-pred's README now links a newer Dropbox folder
# (glacier_msg_simulation.zip, 181,594,930 bytes). It holds the SAME tensors as this checkpoint, with new metadata whose
# source_checkpoint_sha256 equals sha256(ext/weights/glacier_msg/best.ckpt) = 5a47cecc...7db11, but the zip md5 differs.
# Keep the link below (it still works). Verify by best.ckpt's sha256, not the zip's md5. Upstream ms-pred main now also
# rejects undeclared adducts and instruments; the pinned 708148c plus our patch is unaffected.
mkdir -p ext/weights/glacier_msg && cd ext/weights/glacier_msg
curl -sL -o glacier_msg.zip "https://www.dropbox.com/scl/fo/ta99j0mp1w7qzek5zvy3w/AFCLQNO8W2EP7ZDMOj9nxWI?rlkey=563zxtyvvhwfu1uyz6n10n2ui&st=k8km33p3&dl=1"
unzip -o -q glacier_msg.zip
cd -

# DreaMS checkpoint
mkdir -p ext/weights/dreams
curl -s -L -o ext/weights/dreams/embedding_model.ckpt https://zenodo.org/api/records/10997887/files/embedding_model.ckpt/content
```

`repro/env/verify_ms_pred_patch.py` proves the patch against the commit, byte for byte.

## Code and environments

| Input | Path | Source | Version |
|---|---|---|---|
| ms-pred | `ext/ms-pred` | https://github.com/coleygroup/ms-pred | commit 708148c2a8eb0c32120644436fefd2fe90cd2214 plus `repro/ms-pred-casmi.patch` (5 files, 85 added lines) |
| DGL stub | `ext/dgl_stub` | our code, ships with the repository | none |
| DreaMS code | `ext/DreaMS` | https://github.com/pluskal-lab/DreaMS | commit dbec3a0b514a99e5056cfccde4559fda8cfe8129. Reference only: the rebuild runs our port `dreams_lite.py`, not this checkout |
| Python environments | `.venv`, `.venv_kg`, `.venv_msp` | `repro/env/rebuild_env.sh`, `repro/env/freeze_*.txt` | Python 3.12.3 for `.venv`, 3.13.17 for the other two. Torch comes from the PyTorch cu128 and cu130 indexes, torch-scatter from https://data.pyg.org/whl/torch-2.11.0+cu128.html |

Which environment ran which step: `repro/env/step_env.tsv`.

## Inputs of the Kaggle notebooks only

These are not read during training. The md5 of every file of the submitted kernel kaggle/sub_v13tabra and of each dataset folder it mounts are in `repro/manifests` (`repro/recipe_manifest.sh check sub_v13tabra`).

| Input | Source | Version |
|---|---|---|
| RDKit wheel | Kaggle dataset `metric/rdkit-2026-3-3-wheel` | rdkit 2026.3.3 |
| `casmi26-wheels` (`kaggle/ds_wheels`) | PyPI, built by `repro/assemble_datasets.sh wheels` | appdirs 1.4.4, async-timeout 5.0.1, cairocffi 1.7.1, cairosvg 2.9.1, cssselect2 0.10.1, defusedxml 0.7.1, easydict 1.13, LinSATNet 0.1.3, pubchempy 1.0.5, tinycss2 1.5.1, webencodings 0.6.1, torch_scatter 2.1.2+pt211cu128 |
| pygmtools wheel | https://github.com/Thinklab-SJTU/pygmtools, built from the git head of 2026-10-23 | 0.6.0, cp313. The commit was not recorded, so the wheel in `kaggle/ds_wheels` is the reference, sha256 starts 9ded33457f4ef77f |
| Kaggle docker image (added 2026-11-06) | `kernel-metadata.json` key `docker_image` of every kernel since v13tabr, with `machine_shape` NvidiaTeslaT4 | gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435: Python 3.13.15, torch 2.11.0+cu128, numpy 2.1.3, pandas 2.3.3, pyarrow 23.0.1, scipy 1.16.3, scikit-learn 1.6.1, lightgbm 4.6.0, numba 0.61.2 (the v13tabra commit log, work/kout/v13tabra_v1). Kaggle's default image since 2026-11-03 has torch cu130, where the torch_scatter wheel of `casmi26-wheels` fails and GLACIER falls back to stage A. It is a Kaggle-private digest: if Kaggle retires it, a torch_scatter wheel for the new torch is needed |

## Downloaded but not read by the deployed chain

Leave these out of a release: `MassSpecGym.tsv` (`docs/SOLUTION.md:143` says it gave fold labels, but no code reads it), `CID-Date.gz`, `CID-Title.gz`, `ext/weights/dreams/ssl_model.ckpt`, `ext/weights/mist`, `ext/weights/frigid`, `ext/FRIGID`, and every other folder in `data/external`.
