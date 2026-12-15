# Third-party code and weights

Only `ext/dgl_stub` ships with this repository. It is our minimal stand-in for DGL: the GLACIER steps put it on
`PYTHONPATH`, and it is packaged as `kaggle/ds_models13_v13t/code/dgl`. The other folders under `ext/` hold third-party
code and weights. Fetch them as `repro/fetch_inputs.md` describes, at these pins:

| Folder | Source | Pin | Role |
|---|---|---|---|
| `ext/ms-pred` | https://github.com/coleygroup/ms-pred | commit `708148c2a8eb0c32120644436fefd2fe90cd2214`, then apply `repro/ms-pred-casmi.patch` (md5 `7d249c9c7e5a2196bd114bfec271321f`) | GLACIER fine-tune and inference code (driver steps S30-S39); its `src/ms_pred` is packaged into `kaggle/ds_models13_v13t/code/ms_pred` |
| `ext/DreaMS` | https://github.com/pluskal-lab/DreaMS | commit `dbec3a0b514a99e5056cfccde4559fda8cfe8129` | reference only: the pipeline runs our port `dreams_lite.py` |
| `ext/weights/glacier_msg/best.ckpt` | see `repro/fetch_inputs.md` | md5 `d7d3e3ec8834b753f883a3eab8395eaa` | GLACIER base checkpoint (S33 init) |
| `ext/weights/dreams/embedding_model.ckpt` | Zenodo record 10997887 | md5 `4f6913c242b219b75e667dd1ed5add59` | DreaMS checkpoint (S26, S27) |

To set up ms-pred with our patch, run these commands (also in `repro/fetch_inputs.md`) from the repository root:

```bash
git clone https://github.com/coleygroup/ms-pred.git ext/ms-pred
git -C ext/ms-pred checkout 708148c2a8eb0c32120644436fefd2fe90cd2214
git -C ext/ms-pred apply ../../repro/ms-pred-casmi.patch
```
