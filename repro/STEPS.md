# Rebuild steps

Written by repro/check_rebuild.py from repro/rebuild_all.sh; do not edit. 97 steps, 62 heavy (lock and memory check), 30 need the GPU. Required steps run for about 3608 minutes (60 hours) one after the other, using the times of the deployed run. E steps run only with RUN_EVAL=1. P steps build the overlays of the submitted kernels sub_v13tabrf (FPS, section 15, FPS_SHIPPED=1), sub_v13tabrfs (S1b, section 16, S1B_SHIPPED=1) and sub_v13tabrfg (L5p, section 17, L5P_SHIPPED=1), all on by default. GB is the MemAvailable a step asks for before it starts: measured peaks where the logs have them, otherwise estimates.

| ID | Step | Script | Interpreter | Min | GB | GPU |
|---|---|---|---|---:|---:|---|
| S00 | preflight | repro/preflight.sh | bash | 1 | 1 |  |
| S01 | eda_meta | src/eda_meta.py | .venv | 1 | 4 |  |
| S02 | prep_structures | src/prep_structures.py | .venv | 2 | 4 |  |
| S03 | prep_spectra | src/prep_spectra.py | .venv | 2 | 12 |  |
| S04 | prep_meta2 | src/prep_meta2.py | .venv | 1 | 4 |  |
| S05 | make_splits | src/make_splits.py | .venv | 1 | 4 |  |
| S06 | prep_train_fps | src/prep_train_fps.py | .venv | 1 | 4 |  |
| S07 | build_train_ds | src/build_train_ds.py | .venv | 1 | 8 |  |
| S08 | build_peaks128 | src/build_peaks128.py | .venv | 1 | 22 |  |
| S09 | make_queries | src/make_queries.py | .venv | 1 | 2 |  |
| S10 | prep_query_subsets | repro/prep_query_subsets.py | .venv | 1 | 1 |  |
| S11 | build_libindex | src/build_libindex.py | .venv | 1 | 5 |  |
| S12 | prep_cv_prec_noise | src/prep_cv_prec_noise.py | .venv | 1 | 2 |  |
| S13 | pubchem_filtered | repro/prep_pubchem_1_oldfilter.py | .venv | 2 | 35 |  |
| S14 | pubchem_filtered2 | src/prep_pubchem_1.py | .venv | 2 | 35 |  |
| S15 | prep_pubchem_counts | src/prep_pubchem_counts.py | .venv | 4 | 12 |  |
| S16 | prep_pubchem_2 | src/prep_pubchem_2.py | .venv | 2 | 34 |  |
| S17 | build_structdb2 | src/build_structdb2.py | .venv | 2 | 33 |  |
| S18 | precompute_maccs | src/precompute_maccs.py | .venv_kg | 337 | 10 |  |
| S19 | precompute_npl | src/precompute_npl.py | .venv_msp | 55 | 10 |  |
| S20 | prep_hardneg2 | repro/prep_hardneg2_all.sh | bash | 7 | 30 |  |
| S21 | prep_hn2_cids | repro/prep_hn2_cids.py | .venv | 1 | 3 |  |
| S22 | prep_hn2_cid_ik14 | repro/prep_hn2_cid_ik14.sh | bash | 10 | 4 |  |
| S23 | prep_hn_ik14 | repro/prep_hn_ik14.py | .venv | 2 | 8 |  |
| S24 | prep_db_target_fps | src/prep_db_target_fps.py | .venv | 5 | 6 |  |
| S25 | prep_coc_hash | repro/prep_coc_hash.py | .venv_kg | 2 | 3 |  |
| S26 | embed_dreams | src/embed_dreams.py | .venv_msp | 8 | 8 | yes |
| S27 | slim_dreams | repro/slim_dreams.py | .venv_msp | 3 | 4 |  |
| S28 | train_encoder | src_v10r/train_encoder_v2.py | .venv_msp | 85 | 30 | yes |
| S29 | glacier_ds_ft | src/make_glacier_ds2.py | .venv_msp | 3 | 8 |  |
| S30 | magma_ft | ext/ms-pred/src/ms_pred/magma/run_magma.py | .venv_msp | 264 | 12 |  |
| S31 | subformulae_ft | ext/ms-pred/data_scripts/forms/01_assign_subformulae.py | .venv_msp | 3 | 6 |  |
| S32 | dag_intens_ft | ext/ms-pred/data_scripts/dag/add_dag_intens.py | .venv_msp | 2 | 6 |  |
| S33 | glacier_ft | ext/ms-pred/src/ms_pred/glacier/train_joint.py | .venv_msp | 87 | 30 | yes |
| S34 | glacier_ft2 | ext/ms-pred/src/ms_pred/glacier/train_joint.py | .venv_msp | 102 | 30 | yes |
| S35 | glacier_ds_ft3 | src/make_glacier_ds2.py | .venv_msp | 4 | 10 |  |
| S36 | magma_ft3 | ext/ms-pred/src/ms_pred/magma/run_magma.py | .venv_msp | 203 | 16 |  |
| S37 | subformulae_ft3 | ext/ms-pred/data_scripts/forms/01_assign_subformulae.py | .venv_msp | 23 | 8 |  |
| S38 | dag_intens_ft3 | ext/ms-pred/data_scripts/dag/add_dag_intens.py | .venv_msp | 58 | 8 |  |
| S39 | glacier_ft3 | ext/ms-pred/src/ms_pred/glacier/train_joint.py | .venv_msp | 146 | 30 | yes |
| S40 | glacier_slim | repro/glacier_slim.py | .venv_msp | 1 | 1 |  |
| S41 | code_v10 | repro/assert_code.py | .venv_msp | 1 | 2 |  |
| S42 | win_H_C2 | src_v10r/run_features.py | .venv_msp | 2 | 30 | yes |
| S43 | win_H_C1 | src_v10r/run_features.py | .venv_msp | 2 | 30 | yes |
| S44 | win_R_c2 | src_v10r/run_features.py | .venv_msp | 2 | 30 | yes |
| S45 | win_R_c1 | src_v10r/run_features.py | .venv_msp | 2 | 30 | yes |
| S46 | win_C1s | src_v10r/run_features.py | .venv_msp | 2 | 30 | yes |
| S47 | train_stage1 | src_v10r/train_stage1.py | .venv_kg | 7 | 20 |  |
| S48 | feat_H_C2 | src_v10r/run_features.py | .venv_msp | 8 | 30 | yes |
| S49 | feat_H_C1 | src_v10r/run_features.py | .venv_msp | 9 | 30 | yes |
| S50 | feat_R_c2 | src_v10r/run_features.py | .venv_msp | 18 | 30 | yes |
| S51 | feat_R_c1 | src_v10r/run_features.py | .venv_msp | 18 | 30 | yes |
| S52 | feat_C1s | src_v10r/run_features.py | .venv_msp | 14 | 30 | yes |
| S53 | fix_labels | src_v10r/fix_labels.py | .venv | 19 | 16 |  |
| S54 | stage_a | src_v10r/cv_ranker.py | .venv_kg | 16 | 30 |  |
| S55 | sb_v10 | src_v10r/gen_stageB_data.py | .venv_msp | 403 | 30 | yes |
| S56 | glsb_v10 | src_v10r/run_glacier_sb.py | .venv_msp | 181 | 20 | yes |
| S57 | code_v11 | repro/assert_code.py | .venv_msp | 1 | 2 |  |
| S58 | sb_v11 | src_v12/gen_stageB_data.py | .venv_msp | 525 | 30 | yes |
| S59 | glsb_v11 | src_v11/run_glacier_sb.py | .venv_msp | 65 | 20 | yes |
| S60 | code_v13 | repro/assert_code.py | .venv_msp | 1 | 2 |  |
| S61 | parent_dump | src_v13/gen_stageB_data.py | .venv_msp | 63 | 30 | yes |
| S62 | parent_label | src_v13/parent_ranker_label.py | .venv_msp | 230 | 24 |  |
| S63 | parent_train | src_v13/parent_ranker_train.py | .venv_msp | 15 | 30 |  |
| S64 | sb_v13 | src_v13/gen_stageB_data.py | .venv_msp | 407 | 30 | yes |
| S65 | glsb_v13 | src_v11/run_glacier_sb.py | .venv_msp | 37 | 20 | yes |
| S66 | stage_b | src_v11/train_stageB2.py | .venv_msp | 9 | 39 |  |
| S67 | blend_c63m | src_v13/train_stageB2_2p.py | .venv_msp | 9 | 39 |  |
| S68 | blend_r800l | src_v13/train_stageB2_2p.py | .venv_msp | 11 | 39 |  |
| S69 | blend_sig2 | src_v13/train_stageB2_2p.py | .venv_msp | 9 | 39 |  |
| S70 | parent_gl | repro/parent_rerank/parent_gl.py | .venv_msp | 35 | 14 | yes |
| S71 | parent_fit | repro/parent_rerank/fit.py | .venv_msp | 9 | 2 |  |
| S72 | ds_structdb2 | repro/assemble_datasets.sh | bash | 1 | 1 |  |
| S73 | ds_lib10 | src_v13t/package_kaggle.py | .venv_msp | 1 | 2 |  |
| S74 | ds_dreams | repro/assemble_datasets.sh | bash | 1 | 1 |  |
| S75 | ds_wheels | repro/assemble_datasets.sh | bash | 3 | 2 |  |
| S76 | code_pkg | repro/assert_code.py | .venv_msp | 1 | 2 |  |
| S77 | ds_models13t | src_v13t/package_kaggle.py | .venv_msp | 1 | 2 |  |
| S78 | ds_meta | repro/assemble_datasets.sh | bash | 1 | 1 |  |
| S79 | ds_parentrr | repro/assemble_datasets.sh | bash | 1 | 1 |  |
| S80 | ds_v13tb | repro/assemble_datasets.sh | bash | 1 | 1 |  |
| S81 | test_package | repro/test_package.sh | bash | 14 | 30 | yes |
| S82 | test_overlay | repro/test_package.sh | bash | 6 | 30 | yes |
| S83 | compare_deployed | repro/assemble_datasets.sh | bash | 3 | 1 |  |
| S84 | test_tabra | repro/test_package.sh | bash | 6 | 30 | yes |
| P01 | ds_v13td | repro/assemble_datasets.sh | bash | 1 | 1 |  |
| P02 | test_fps | repro/test_package.sh | bash | 7 | 30 | yes |
| P03 | ds_v13te | repro/assemble_datasets.sh | bash | 1 | 1 |  |
| P04 | test_s1b | repro/test_package.sh | bash | 7 | 32 | yes |
| P05 | ds_v13tg | repro/assemble_datasets.sh | bash | 1 | 1 |  |
| P06 | test_l5p | repro/test_package.sh | bash | 7 | 32 | yes |
| E01 | genchk_v13def | src_v13/gen_stageB_data.py | .venv_msp | 3 | 20 | yes |
| E02 | genchk_compare | repro/check_genchk.py | .venv_msp | 2 | 16 |  |
| E03 | cv_v11 | src_v11/train_stageB2.py | .venv_msp | 20 | 39 |  |
| E04 | cv_v13 | src_v11/train_stageB2.py | .venv_msp | 10 | 39 |  |
| E05 | v11_folds | src_v13/train_stageB2_2p.py | .venv_msp | 10 | 39 |  |
| E06 | v11_on_v13 | src_v13/train_stageB2_2p.py | .venv_msp | 7 | 39 |  |

## Step details

### 0. Preflight

**S00 preflight**
- script: `repro/preflight.sh`, run from `.`
- interpreter: bash
- arguments: `none`
- inputs: `$TRAIN data/comp/test.parquet data/comp/sample_submission.csv $COCONUT $PC/CID-Mass.gz $PC/CID-SMILES.gz $PC/CID-InChI-Key.gz $PC/CID-Parent.gz $PC/CID-SID.gz $PC/CID-PMID.gz $PC/CID-Patent.gz $PC/CID-Synonym-filtered.gz $DREAMS_CKPT ext/weights/glacier_msg/best.ckpt ext/dgl_stub/dgl/__init__.py ext/ms-pred/src/ms_pred/glacier/train_joint.py`
- outputs: none (check step)
- expected: 1 min, 1 GB

### 1. Train tables (src, .venv)

**S01 eda_meta**
- script: `src/eda_meta.py`, run from `.`
- interpreter: .venv -I
- arguments: `none`
- inputs: `$TRAIN`
- outputs: `work/train_meta.parquet`
- expected: 1 min, 4 GB

**S02 prep_structures**
- script: `src/prep_structures.py`, run from `.`
- interpreter: .venv -I
- arguments: `none`
- inputs: `work/train_meta.parquet`
- outputs: `work/train_structures.parquet`
- expected: 2 min, 4 GB

**S03 prep_spectra**
- script: `src/prep_spectra.py`, run from `.`
- interpreter: .venv -I
- arguments: `none`
- inputs: `$TRAIN`
- outputs: `$SPEC`
- expected: 2 min, 12 GB

**S04 prep_meta2**
- script: `src/prep_meta2.py`, run from `.`
- interpreter: .venv -I
- arguments: `none`
- inputs: `work/train_meta.parquet work/train_structures.parquet work/spec_off.npy`
- outputs: `work/train_meta2.parquet`
- expected: 1 min, 4 GB

**S05 make_splits**
- script: `src/make_splits.py`, run from `.`
- interpreter: .venv -I
- arguments: `none`
- inputs: `work/train_meta2.parquet $COCONUT`
- outputs: `work/splits.parquet`
- expected: 1 min, 4 GB

**S06 prep_train_fps**
- script: `src/prep_train_fps.py`, run from `.`
- interpreter: .venv -I
- arguments: `none`
- inputs: `work/train_structures.parquet`
- outputs: `work/train_struct_fp_packed.npy work/train_struct_rep.parquet`
- expected: 1 min, 4 GB

**S07 build_train_ds**
- script: `src/build_train_ds.py`, run from `.`
- interpreter: .venv -I
- arguments: `none`
- inputs: `work/train_meta2.parquet work/train_struct_rep.parquet work/splits.parquet $TRAIN`
- outputs: `work/train_ds.parquet work/vocab.json`
- expected: 1 min, 8 GB

**S08 build_peaks128**
- script: `src/build_peaks128.py`, run from `.`
- interpreter: .venv -I
- arguments: `none`
- inputs: `work/train_ds.parquet $SPEC`
- outputs: `$PEAKS`
- expected: 1 min, 22 GB

**S09 make_queries**
- script: `src/make_queries.py`, run from `.`
- interpreter: .venv -I
- arguments: `none`
- inputs: `work/train_ds.parquet work/vocab.json`
- outputs: `work/queries_H.parquet work/queries_R.parquet`
- expected: 1 min, 2 GB

**S10 prep_query_subsets**
- script: `repro/prep_query_subsets.py`, run from `.`
- interpreter: .venv -I
- arguments: `none`
- inputs: `work/queries_H.parquet work/queries_R.parquet`
- outputs: `$QUERY_FILES`
- expected: 1 min, 1 GB

**S11 build_libindex**
- script: `src/build_libindex.py`, run from `.`
- interpreter: .venv -I
- arguments: `none`
- inputs: `work/train_ds.parquet $SPEC`
- outputs: `work/lib_frag.npz work/lib_nl.npz`
- expected: 1 min, 5 GB

**S12 prep_cv_prec_noise**
- script: `src/prep_cv_prec_noise.py`, run from `.`
- interpreter: .venv -I
- arguments: `none`
- inputs: `work/train_meta2.parquet work/train_ds.parquet`
- outputs: `work/cv_prec_noise.npy`
- expected: 1 min, 2 GB

### 2. PubChem tables and the candidate database structdb2

**S13 pubchem_filtered**
- script: `repro/prep_pubchem_1_oldfilter.py`, run from `.`
- interpreter: .venv -I
- arguments: `--drop-charged --layout-chunks 16 work/pubchem_filtered.parquet`
- inputs: `$PC/CID-Mass.gz $PC/CID-SMILES.gz`
- outputs: `work/pubchem_filtered.parquet`
- expected: 2 min, 35 GB

**S14 pubchem_filtered2**
- script: `src/prep_pubchem_1.py`, run from `.`
- interpreter: .venv -I
- arguments: `work/pubchem_filtered2.parquet`
- inputs: `$PC/CID-Mass.gz $PC/CID-SMILES.gz`
- outputs: `work/pubchem_filtered2.parquet`
- expected: 2 min, 35 GB

**S15 prep_pubchem_counts**
- script: `src/prep_pubchem_counts.py`, run from `.`
- interpreter: .venv -I
- arguments: `pmid sid parent syn patent`
- inputs: `$PC/CID-PMID.gz $PC/CID-SID.gz $PC/CID-Parent.gz $PC/CID-Synonym-filtered.gz $PC/CID-Patent.gz`
- outputs: `work/pc_n_pmid.parquet work/pc_n_sid.parquet work/pc_parent.parquet work/pc_n_syn.parquet work/pc_n_patent.parquet`
- expected: 4 min, 12 GB

**S16 prep_pubchem_2**
- script: `src/prep_pubchem_2.py`, run from `.`
- interpreter: .venv -I
- arguments: `work/pubchem_filtered2.parquet work/pc_ikmap2.parquet work/pubchem_ik14_2.parquet`
- inputs: `work/pubchem_filtered2.parquet work/pc_n_pmid.parquet work/pc_n_sid.parquet work/pc_parent.parquet work/pc_n_syn.parquet work/pc_n_patent.parquet $PC/CID-InChI-Key.gz`
- outputs: `work/pc_ikmap2.parquet work/pubchem_ik14_2.parquet`
- expected: 2 min, 34 GB

**S17 build_structdb2**
- script: `src/build_structdb2.py`, run from `.`
- interpreter: .venv -I
- arguments: `work/pubchem_ik14_2.parquet work/structdb2`
- inputs: `work/pubchem_ik14_2.parquet $COCONUT work/train_meta2.parquet`
- outputs: `$DB_BUILT`
- expected: 2 min, 33 GB

**S18 precompute_maccs**
- script: `src/precompute_maccs.py`, run from `.`
- interpreter: .venv_kg -I
- arguments: `work/structdb2 4`
- inputs: `work/structdb2/smiles.bin work/structdb2/smiles_off.npy`
- outputs: `work/structdb2/f_maccs.npy`
- expected: 337 min, 10 GB, continues from partial work

**S19 precompute_npl**
- script: `src/precompute_npl.py`, run from `.`
- interpreter: .venv_msp -I
- arguments: `work/structdb2 5`
- inputs: `work/structdb2/smiles.bin work/structdb2/smiles_off.npy`
- outputs: `work/structdb2/f_npl.npy`
- expected: 55 min, 10 GB, continues from partial work

### 3. Hard negatives and encoder targets

**S20 prep_hardneg2**
- script: `repro/prep_hardneg2_all.sh`, run from `.`
- interpreter: bash
- environment: `PY=.venv/bin/python PROCS=16`
- arguments: `none`
- inputs: `work/pubchem_filtered.parquet work/train_struct_rep.parquet`
- outputs: `work/hn2_smiles.parquet work/hn2_fp_packed.npy`
- expected: 7 min, 30 GB, continues from partial work

**S21 prep_hn2_cids**
- script: `repro/prep_hn2_cids.py`, run from `.`
- interpreter: .venv -I
- arguments: `none`
- inputs: `work/hn2_smiles.parquet`
- outputs: `work/hn2_cids.txt`
- expected: 1 min, 3 GB

**S22 prep_hn2_cid_ik14**
- script: `repro/prep_hn2_cid_ik14.sh`, run from `.`
- interpreter: bash
- arguments: `none`
- inputs: `work/hn2_cids.txt $PC/CID-InChI-Key.gz`
- outputs: `work/hn2_cid_ik14.tsv`
- expected: 10 min, 4 GB

**S23 prep_hn_ik14**
- script: `repro/prep_hn_ik14.py`, run from `.`
- interpreter: .venv -I
- arguments: `none`
- inputs: `work/hn2_smiles.parquet work/hn2_cid_ik14.tsv work/train_struct_rep.parquet`
- outputs: `work/hn2_ik14_hash.npy work/rep_ik14_hash.npy work/rep_mik14_hash.npy`
- expected: 2 min, 8 GB

**S24 prep_db_target_fps**
- script: `src/prep_db_target_fps.py`, run from `.`
- interpreter: .venv -I
- arguments: `--workers 6`
- inputs: `$DB work/train_struct_rep.parquet work/train_structures.parquet work/train_struct_fp_packed.npy`
- outputs: `work/train_struct_fp_db_packed.npy`
- expected: 5 min, 6 GB

**S25 prep_coc_hash**
- script: `repro/prep_coc_hash.py`, run from `.`
- interpreter: .venv_kg -I
- arguments: `--src src_v10r`
- inputs: `work/structdb2/f_in_coc.npy work/structdb2/ik14.npy`
- outputs: `work/coc_ik14_hash.npy`
- expected: 2 min, 3 GB

### 4. DreaMS embeddings and the slim checkpoint

**S26 embed_dreams**
- script: `src/embed_dreams.py`, run from `.`
- interpreter: .venv_msp -I
- environment: `TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- arguments: `none`
- inputs: `$DREAMS_CKPT work/train_ds.parquet work/train_meta2.parquet work/vocab.json $SPEC`
- outputs: `work/dreams_lib.npy`
- expected: 8 min, 8 GB, GPU

**S27 slim_dreams**
- script: `repro/slim_dreams.py`, run from `.`
- interpreter: .venv_msp -I
- arguments: `--out_dir work`
- inputs: `$DREAMS_CKPT`
- outputs: `work/dreams_embedding_slim.pt`
- expected: 3 min, 4 GB

### 5. Encoder enc_v6c

**S28 train_encoder**
- script: `src_v10r/train_encoder_v2.py`, run from `.`
- interpreter: .venv_msp -I
- environment: `OMP_NUM_THREADS=4 TORCH_DISABLE_NATIVE_JIT=1`
- arguments: `--out work/enc_v6c --epochs 16 --hn 48 --hn_mask_ik --target_fps work/train_struct_fp_db_packed.npy --instr_dropout 0.3 --hn_exclude work/rep_ik14_hash.npy,work/rep_mik14_hash.npy,work/coc_ik14_hash.npy`
- inputs: `$PEAKS work/hn2_fp_packed.npy work/hn2_smiles.parquet work/hn2_ik14_hash.npy work/rep_ik14_hash.npy work/rep_mik14_hash.npy work/coc_ik14_hash.npy work/train_struct_fp_db_packed.npy work/train_struct_fp_packed.npy work/splits.parquet work/train_ds.parquet work/train_struct_rep.parquet work/vocab.json`
- outputs: `work/enc_v6c/model.pt`
- expected: 85 min, 30 GB, GPU

### 6. GLACIER fine-tune: FT, FT2, FT3 (values from work/glacier_ft*/args.yaml)

**S29 glacier_ds_ft**
- script: `src/make_glacier_ds2.py`, run from `.`
- interpreter: .venv_msp -I
- arguments: `--name casmi_ft`
- inputs: `work/train_ds.parquet work/train_struct_rep.parquet work/vocab.json $SPEC`
- outputs: `$SD/casmi_ft/labels.tsv $SD/casmi_ft/spec_files.hdf5 $SD/casmi_ft/splits/split.tsv`
- expected: 3 min, 8 GB

**S30 magma_ft**
- script: `ext/ms-pred/src/ms_pred/magma/run_magma.py`, run from `ext/ms-pred`
- interpreter: .venv_msp
- environment: `PYTHONPATH=../dgl_stub:src TORCH_DISABLE_NATIVE_JIT=1`
- arguments: `--spectra-dir data/spec_datasets/casmi_ft/spec_files.hdf5 --output-dir data/spec_datasets/casmi_ft/magma_outputs --spec-labels data/spec_datasets/casmi_ft/labels.tsv --max-peaks 50 --ppm-diff 20 --workers 6`
- inputs: `$SD/casmi_ft/labels.tsv $SD/casmi_ft/spec_files.hdf5`
- outputs: `$SD/casmi_ft/magma_outputs/magma_tree.hdf5`
- expected: 264 min, 12 GB

**S31 subformulae_ft**
- script: `ext/ms-pred/data_scripts/forms/01_assign_subformulae.py`, run from `ext/ms-pred`
- interpreter: .venv_msp
- environment: `PYTHONPATH=../dgl_stub:src TORCH_DISABLE_NATIVE_JIT=1`
- arguments: `--data-dir data/spec_datasets/casmi_ft --labels-file data/spec_datasets/casmi_ft/labels.tsv --use-all --output-dir-name no_subform.hdf5 --num-workers 6`
- inputs: `$SD/casmi_ft/labels.tsv $SD/casmi_ft/spec_files.hdf5`
- outputs: `$SD/casmi_ft/subformulae/no_subform.hdf5`
- expected: 3 min, 6 GB

**S32 dag_intens_ft**
- script: `ext/ms-pred/data_scripts/dag/add_dag_intens.py`, run from `ext/ms-pred`
- interpreter: .venv_msp
- environment: `PYTHONPATH=../dgl_stub:src TORCH_DISABLE_NATIVE_JIT=1`
- arguments: `--pred-dag-path data/spec_datasets/casmi_ft/magma_outputs/magma_tree.hdf5 --true-dag-path data/spec_datasets/casmi_ft/subformulae/no_subform.hdf5 --out-dag-path data/spec_datasets/casmi_ft/magma_outputs/magma_tree_with_inten.hdf5 --num-workers 6 --magma-output`
- inputs: `$SD/casmi_ft/magma_outputs/magma_tree.hdf5 $SD/casmi_ft/subformulae/no_subform.hdf5`
- outputs: `$SD/casmi_ft/magma_outputs/magma_tree_with_inten.hdf5`
- expected: 2 min, 6 GB

**S33 glacier_ft**
- script: `ext/ms-pred/src/ms_pred/glacier/train_joint.py`, run from `ext/ms-pred`
- interpreter: .venv_msp
- environment: `PYTHONPATH=../dgl_stub:src TORCH_DISABLE_NATIVE_JIT=1`
- arguments: `--gpu --seed 1 --batch-size 32 --min-epochs 1 --split-name split.tsv --dataset-labels labels.tsv --magma-folder magma_outputs --lr-decay-rate 0.9 --weight-decay 0 --inten-dropout 0.1 --frag-dropout 0.1 --hidden-size 256 --graphormer-layers 5 --graphormer-dropout 0.1 --embed-elem-group --add-hs --embed-adduct --embed-collision --embed-instrument --encode-forms --inten-decoder-layers 4 --inten-encoder-layers 3 --frag-encoder-layers 0 --frag-decoder-layers 4 --max-broken-bonds 6 --max-breakpoints 200 --multi-hop-max-dist 10 --num-edge-dis 10 --num-bins 150000 --enable-aux-loss --sk-tau 0.05 --linsat-tau 15 --inten-weight 1 --frag-weight 0.1 --warmup 500 --magma-warmup-steps 2500 --magma-decay-rate 0.9 --magma-decay-steps 2500 --inten-loss-fn cosine --num-workers 8 --max-epochs 3 --dataset-name casmi_ft --learning-rate 0.0001 --save-dir ../../work/glacier_ft --init-checkpoint ../weights/glacier_msg/best.ckpt`
- inputs: `$SD/casmi_ft/labels.tsv $SD/casmi_ft/spec_files.hdf5 $SD/casmi_ft/splits/split.tsv $SD/casmi_ft/magma_outputs/magma_tree_with_inten.hdf5 ext/weights/glacier_msg/best.ckpt`
- outputs: `work/glacier_ft/version_0/best.ckpt`
- expected: 87 min, 30 GB, GPU

**S34 glacier_ft2**
- script: `ext/ms-pred/src/ms_pred/glacier/train_joint.py`, run from `ext/ms-pred`
- interpreter: .venv_msp
- environment: `PYTHONPATH=../dgl_stub:src TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GLACIER_MEM_FRAC=0.45`
- arguments: `--gpu --seed 1 --batch-size 32 --min-epochs 1 --split-name split.tsv --dataset-labels labels.tsv --magma-folder magma_outputs --lr-decay-rate 0.9 --weight-decay 0 --inten-dropout 0.1 --frag-dropout 0.1 --hidden-size 256 --graphormer-layers 5 --graphormer-dropout 0.1 --embed-elem-group --add-hs --embed-adduct --embed-collision --embed-instrument --encode-forms --inten-decoder-layers 4 --inten-encoder-layers 3 --frag-encoder-layers 0 --frag-decoder-layers 4 --max-broken-bonds 6 --max-breakpoints 200 --multi-hop-max-dist 10 --num-edge-dis 10 --num-bins 150000 --enable-aux-loss --sk-tau 0.05 --linsat-tau 15 --inten-weight 1 --frag-weight 0.1 --warmup 500 --magma-warmup-steps 2500 --magma-decay-rate 0.9 --magma-decay-steps 2500 --inten-loss-fn cosine --num-workers 4 --max-epochs 3 --dataset-name casmi_ft --learning-rate 5e-05 --save-dir ../../work/glacier_ft2 --init-checkpoint ../../work/glacier_ft/version_0/best.ckpt`
- inputs: `$SD/casmi_ft/labels.tsv $SD/casmi_ft/spec_files.hdf5 $SD/casmi_ft/splits/split.tsv $SD/casmi_ft/magma_outputs/magma_tree_with_inten.hdf5 work/glacier_ft/version_0/best.ckpt`
- outputs: `work/glacier_ft2/version_$FT2_VERSION/best.ckpt`
- expected: 102 min, 30 GB, GPU

**S35 glacier_ds_ft3**
- script: `src/make_glacier_ds2.py`, run from `.`
- interpreter: .venv_msp -I
- arguments: `--name casmi_ft3 --target 1000000`
- inputs: `work/train_ds.parquet work/train_struct_rep.parquet work/vocab.json $SPEC`
- outputs: `$SD/casmi_ft3/labels.tsv $SD/casmi_ft3/spec_files.hdf5 $SD/casmi_ft3/splits/split.tsv`
- expected: 4 min, 10 GB

**S36 magma_ft3**
- script: `ext/ms-pred/src/ms_pred/magma/run_magma.py`, run from `ext/ms-pred`
- interpreter: .venv_msp
- environment: `PYTHONPATH=../dgl_stub:src TORCH_DISABLE_NATIVE_JIT=1`
- arguments: `--spectra-dir data/spec_datasets/casmi_ft3/spec_files.hdf5 --output-dir data/spec_datasets/casmi_ft3/magma_outputs --spec-labels data/spec_datasets/casmi_ft3/labels.tsv --max-peaks 50 --ppm-diff 20 --workers 14`
- inputs: `$SD/casmi_ft3/labels.tsv $SD/casmi_ft3/spec_files.hdf5`
- outputs: `$SD/casmi_ft3/magma_outputs/magma_tree.hdf5`
- expected: 203 min, 16 GB

**S37 subformulae_ft3**
- script: `ext/ms-pred/data_scripts/forms/01_assign_subformulae.py`, run from `ext/ms-pred`
- interpreter: .venv_msp
- environment: `PYTHONPATH=../dgl_stub:src TORCH_DISABLE_NATIVE_JIT=1`
- arguments: `--data-dir data/spec_datasets/casmi_ft3 --labels-file data/spec_datasets/casmi_ft3/labels.tsv --use-all --output-dir-name no_subform.hdf5 --num-workers 14`
- inputs: `$SD/casmi_ft3/labels.tsv $SD/casmi_ft3/spec_files.hdf5`
- outputs: `$SD/casmi_ft3/subformulae/no_subform.hdf5`
- expected: 23 min, 8 GB

**S38 dag_intens_ft3**
- script: `ext/ms-pred/data_scripts/dag/add_dag_intens.py`, run from `ext/ms-pred`
- interpreter: .venv_msp
- environment: `PYTHONPATH=../dgl_stub:src TORCH_DISABLE_NATIVE_JIT=1`
- arguments: `--pred-dag-path data/spec_datasets/casmi_ft3/magma_outputs/magma_tree.hdf5 --true-dag-path data/spec_datasets/casmi_ft3/subformulae/no_subform.hdf5 --out-dag-path data/spec_datasets/casmi_ft3/magma_outputs/magma_tree_with_inten.hdf5 --num-workers 14 --magma-output`
- inputs: `$SD/casmi_ft3/magma_outputs/magma_tree.hdf5 $SD/casmi_ft3/subformulae/no_subform.hdf5`
- outputs: `$SD/casmi_ft3/magma_outputs/magma_tree_with_inten.hdf5`
- expected: 58 min, 8 GB

**S39 glacier_ft3**
- script: `ext/ms-pred/src/ms_pred/glacier/train_joint.py`, run from `ext/ms-pred`
- interpreter: .venv_msp
- environment: `PYTHONPATH=../dgl_stub:src TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GLACIER_MEM_FRAC=0.85`
- arguments: `--gpu --seed 1 --batch-size 32 --min-epochs 1 --split-name split.tsv --dataset-labels labels.tsv --magma-folder magma_outputs --lr-decay-rate 0.9 --weight-decay 0 --inten-dropout 0.1 --frag-dropout 0.1 --hidden-size 256 --graphormer-layers 5 --graphormer-dropout 0.1 --embed-elem-group --add-hs --embed-adduct --embed-collision --embed-instrument --encode-forms --inten-decoder-layers 4 --inten-encoder-layers 3 --frag-encoder-layers 0 --frag-decoder-layers 4 --max-broken-bonds 6 --max-breakpoints 200 --multi-hop-max-dist 10 --num-edge-dis 10 --num-bins 150000 --enable-aux-loss --sk-tau 0.05 --linsat-tau 15 --inten-weight 1 --frag-weight 0.1 --warmup 500 --magma-warmup-steps 2500 --magma-decay-rate 0.9 --magma-decay-steps 2500 --inten-loss-fn cosine --num-workers 10 --max-epochs 3 --dataset-name casmi_ft3 --learning-rate 0.0001 --save-dir ../../work/glacier_ft3 --init-checkpoint ../../work/glacier_ft2/version_0/best.ckpt`
- inputs: `$SD/casmi_ft3/labels.tsv $SD/casmi_ft3/spec_files.hdf5 $SD/casmi_ft3/splits/split.tsv $SD/casmi_ft3/magma_outputs/magma_tree_with_inten.hdf5 work/glacier_ft2/version_$FT2_VERSION/best.ckpt`
- outputs: `work/glacier_ft3/version_0/best.ckpt`
- expected: 146 min, 30 GB, GPU

**S40 glacier_slim**
- script: `repro/glacier_slim.py`, run from `.`
- interpreter: .venv_msp -I
- arguments: `work/glacier_ft3/version_0/best.ckpt work/glacier_ft3_slim.ckpt`
- inputs: `work/glacier_ft3/version_0/best.ckpt`
- outputs: `$GLCKPT`
- expected: 1 min, 1 GB

### 7. Stage 1 (work/run_rebuild_v10.sh steps 1-2)

**S41 code_v10**
- script: `repro/assert_code.py`, run from `.`
- interpreter: .venv_msp -I -B
- arguments: `--tree src_v10r --feature e49881ae8db9fe3e81c1ed9f46a46853 --gen 39c1c563c5b6c034c84765dfda981692`
- inputs: `$T_V10/featurize.py`
- outputs: none (check step)
- expected: 1 min, 2 GB

**S42 win_H_C2**
- script: `src_v10r/run_features.py`, run from `.`
- interpreter: .venv_msp -I
- environment: `TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CASMI_STRUCTDB=work/structdb2 CASMI_INSTR_POLICY=avg12 CASMI_CV_PREC_NOISE=1 CASMI_C1_MIRROR_THR=0 CASMI_COPY_EXCL=1 CASMI_FRAG_CFG=f1par CASMI_REFCOUNT_FULL=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`
- arguments: `--queries work/qH0.parquet --cond C2 --out work/win_v10_H_C2_unused.parquet --enc work/enc_v6c/model.pt --limit 400 --sample_seed 0 --workers 12 --chunk 100 --dreams --dump_windows work/win_v10_H_C2.parquet`
- inputs: `$LIB $DB work/cv_prec_noise.npy work/dreams_lib.npy $DREAMS_CKPT $ENC work/qH0.parquet`
- outputs: `work/win_v10_H_C2.parquet work/win_v10_H_C2.fcfg.json`
- expected: 2 min, 30 GB, GPU

**S43 win_H_C1**
- script: `src_v10r/run_features.py`, run from `.`
- interpreter: .venv_msp -I
- environment: `TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CASMI_STRUCTDB=work/structdb2 CASMI_INSTR_POLICY=avg12 CASMI_CV_PREC_NOISE=1 CASMI_C1_MIRROR_THR=0 CASMI_COPY_EXCL=1 CASMI_FRAG_CFG=f1par CASMI_REFCOUNT_FULL=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`
- arguments: `--queries work/qH0.parquet --cond C1 --out work/win_v10_H_C1_unused.parquet --enc work/enc_v6c/model.pt --limit 400 --sample_seed 1 --workers 12 --chunk 100 --dreams --dump_windows work/win_v10_H_C1.parquet`
- inputs: `$LIB $DB work/cv_prec_noise.npy work/dreams_lib.npy $DREAMS_CKPT $ENC work/qH0.parquet`
- outputs: `work/win_v10_H_C1.parquet work/win_v10_H_C1.fcfg.json`
- expected: 2 min, 30 GB, GPU

**S44 win_R_c2**
- script: `src_v10r/run_features.py`, run from `.`
- interpreter: .venv_msp -I
- environment: `TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CASMI_STRUCTDB=work/structdb2 CASMI_INSTR_POLICY=avg12 CASMI_CV_PREC_NOISE=1 CASMI_C1_MIRROR_THR=0 CASMI_COPY_EXCL=1 CASMI_FRAG_CFG=f1par CASMI_REFCOUNT_FULL=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`
- arguments: `--queries work/qR_c2.parquet --cond C2 --out work/win_v10_R_c2_unused.parquet --enc work/enc_v6c/model.pt --limit 400 --sample_seed 2 --workers 12 --chunk 100 --dreams --dump_windows work/win_v10_R_c2.parquet`
- inputs: `$LIB $DB work/cv_prec_noise.npy work/dreams_lib.npy $DREAMS_CKPT $ENC work/qR_c2.parquet`
- outputs: `work/win_v10_R_c2.parquet work/win_v10_R_c2.fcfg.json`
- expected: 2 min, 30 GB, GPU

**S45 win_R_c1**
- script: `src_v10r/run_features.py`, run from `.`
- interpreter: .venv_msp -I
- environment: `TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CASMI_STRUCTDB=work/structdb2 CASMI_INSTR_POLICY=avg12 CASMI_CV_PREC_NOISE=1 CASMI_C1_MIRROR_THR=0 CASMI_COPY_EXCL=1 CASMI_FRAG_CFG=f1par CASMI_REFCOUNT_FULL=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`
- arguments: `--queries work/qR_c1.parquet --cond C1 --out work/win_v10_R_c1_unused.parquet --enc work/enc_v6c/model.pt --limit 400 --sample_seed 3 --workers 12 --chunk 100 --dreams --dump_windows work/win_v10_R_c1.parquet`
- inputs: `$LIB $DB work/cv_prec_noise.npy work/dreams_lib.npy $DREAMS_CKPT $ENC work/qR_c1.parquet`
- outputs: `work/win_v10_R_c1.parquet work/win_v10_R_c1.fcfg.json`
- expected: 2 min, 30 GB, GPU

**S46 win_C1s**
- script: `src_v10r/run_features.py`, run from `.`
- interpreter: .venv_msp -I
- environment: `TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CASMI_STRUCTDB=work/structdb2 CASMI_INSTR_POLICY=avg12 CASMI_CV_PREC_NOISE=1 CASMI_C1_MIRROR_THR=0 CASMI_COPY_EXCL=1 CASMI_FRAG_CFG=f1par CASMI_REFCOUNT_FULL=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`
- arguments: `--queries work/qC1s.parquet --cond C1s --out work/win_v10_C1s_unused.parquet --enc work/enc_v6c/model.pt --limit 400 --sample_seed 4 --workers 12 --chunk 100 --dreams --dump_windows work/win_v10_C1s.parquet`
- inputs: `$LIB $DB work/cv_prec_noise.npy work/dreams_lib.npy $DREAMS_CKPT $ENC work/qC1s.parquet`
- outputs: `work/win_v10_C1s.parquet work/win_v10_C1s.fcfg.json`
- expected: 2 min, 30 GB, GPU

**S47 train_stage1**
- script: `src_v10r/train_stage1.py`, run from `.`
- interpreter: .venv_kg -I
- environment: `TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CASMI_STRUCTDB=work/structdb2 CASMI_INSTR_POLICY=avg12 CASMI_CV_PREC_NOISE=1 CASMI_C1_MIRROR_THR=0 CASMI_COPY_EXCL=1 CASMI_FRAG_CFG=f1par CASMI_REFCOUNT_FULL=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`
- arguments: `work/win_v10_C1s.parquet work/win_v10_H_C1.parquet work/win_v10_H_C2.parquet work/win_v10_R_c1.parquet work/win_v10_R_c2.parquet --out work/stage1_v10 --cv`
- inputs: `$WIN_FILES $WIN_FCFG`
- outputs: `$STAGE1`
- expected: 7 min, 20 GB

### 8. Stage A (work/run_rebuild_v10.sh steps 3-5)

**S48 feat_H_C2**
- script: `src_v10r/run_features.py`, run from `.`
- interpreter: .venv_msp -I
- environment: `TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CASMI_STRUCTDB=work/structdb2 CASMI_INSTR_POLICY=avg12 CASMI_CV_PREC_NOISE=1 CASMI_C1_MIRROR_THR=0 CASMI_COPY_EXCL=1 CASMI_FRAG_CFG=f1par CASMI_REFCOUNT_FULL=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`
- arguments: `--queries work/qH0.parquet --cond C2 --out work/feat8_v10_H_C2.parquet --enc work/enc_v6c/model.pt --limit 0 --workers 12 --dreams --stage1 work/stage1_v10`
- inputs: `$LIB $DB work/cv_prec_noise.npy work/dreams_lib.npy $DREAMS_CKPT $ENC $STAGE1 work/qH0.parquet`
- outputs: `work/feat8_v10_H_C2.parquet work/feat8_v10_H_C2.fcfg.json`
- expected: 8 min, 30 GB, GPU

**S49 feat_H_C1**
- script: `src_v10r/run_features.py`, run from `.`
- interpreter: .venv_msp -I
- environment: `TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CASMI_STRUCTDB=work/structdb2 CASMI_INSTR_POLICY=avg12 CASMI_CV_PREC_NOISE=1 CASMI_C1_MIRROR_THR=0 CASMI_COPY_EXCL=1 CASMI_FRAG_CFG=f1par CASMI_REFCOUNT_FULL=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`
- arguments: `--queries work/qH0.parquet --cond C1 --out work/feat8_v10_H_C1.parquet --enc work/enc_v6c/model.pt --limit 0 --workers 12 --dreams --stage1 work/stage1_v10`
- inputs: `$LIB $DB work/cv_prec_noise.npy work/dreams_lib.npy $DREAMS_CKPT $ENC $STAGE1 work/qH0.parquet`
- outputs: `work/feat8_v10_H_C1.parquet work/feat8_v10_H_C1.fcfg.json`
- expected: 9 min, 30 GB, GPU

**S50 feat_R_c2**
- script: `src_v10r/run_features.py`, run from `.`
- interpreter: .venv_msp -I
- environment: `TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CASMI_STRUCTDB=work/structdb2 CASMI_INSTR_POLICY=avg12 CASMI_CV_PREC_NOISE=1 CASMI_C1_MIRROR_THR=0 CASMI_COPY_EXCL=1 CASMI_FRAG_CFG=f1par CASMI_REFCOUNT_FULL=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`
- arguments: `--queries work/qR_c2.parquet --cond C2 --out work/feat8_v10_R_c2.parquet --enc work/enc_v6c/model.pt --limit 0 --workers 12 --dreams --stage1 work/stage1_v10`
- inputs: `$LIB $DB work/cv_prec_noise.npy work/dreams_lib.npy $DREAMS_CKPT $ENC $STAGE1 work/qR_c2.parquet`
- outputs: `work/feat8_v10_R_c2.parquet work/feat8_v10_R_c2.fcfg.json`
- expected: 18 min, 30 GB, GPU

**S51 feat_R_c1**
- script: `src_v10r/run_features.py`, run from `.`
- interpreter: .venv_msp -I
- environment: `TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CASMI_STRUCTDB=work/structdb2 CASMI_INSTR_POLICY=avg12 CASMI_CV_PREC_NOISE=1 CASMI_C1_MIRROR_THR=0 CASMI_COPY_EXCL=1 CASMI_FRAG_CFG=f1par CASMI_REFCOUNT_FULL=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`
- arguments: `--queries work/qR_c1.parquet --cond C1 --out work/feat8_v10_R_c1.parquet --enc work/enc_v6c/model.pt --limit 0 --workers 12 --dreams --stage1 work/stage1_v10`
- inputs: `$LIB $DB work/cv_prec_noise.npy work/dreams_lib.npy $DREAMS_CKPT $ENC $STAGE1 work/qR_c1.parquet`
- outputs: `work/feat8_v10_R_c1.parquet work/feat8_v10_R_c1.fcfg.json`
- expected: 18 min, 30 GB, GPU

**S52 feat_C1s**
- script: `src_v10r/run_features.py`, run from `.`
- interpreter: .venv_msp -I
- environment: `TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CASMI_STRUCTDB=work/structdb2 CASMI_INSTR_POLICY=avg12 CASMI_CV_PREC_NOISE=1 CASMI_C1_MIRROR_THR=0 CASMI_COPY_EXCL=1 CASMI_FRAG_CFG=f1par CASMI_REFCOUNT_FULL=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`
- arguments: `--queries work/qC1s.parquet --cond C1s --out work/feat8_v10_C1s.parquet --enc work/enc_v6c/model.pt --limit 0 --workers 12 --dreams --stage1 work/stage1_v10`
- inputs: `$LIB $DB work/cv_prec_noise.npy work/dreams_lib.npy $DREAMS_CKPT $ENC $STAGE1 work/qC1s.parquet`
- outputs: `work/feat8_v10_C1s.parquet work/feat8_v10_C1s.fcfg.json`
- expected: 14 min, 30 GB, GPU

**S53 fix_labels**
- script: `src_v10r/fix_labels.py`, run from `.`
- interpreter: .venv -I
- environment: `TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CASMI_STRUCTDB=work/structdb2 CASMI_INSTR_POLICY=avg12 CASMI_CV_PREC_NOISE=1 CASMI_C1_MIRROR_THR=0 CASMI_COPY_EXCL=1 CASMI_FRAG_CFG=f1par CASMI_REFCOUNT_FULL=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`
- arguments: `--metric_excl work/feat8_v10_H_C2.parquet work/feat8_v10_H_C1.parquet work/feat8_v10_R_c2.parquet work/feat8_v10_R_c1.parquet work/feat8_v10_C1s.parquet`
- inputs: `$FEAT_FILES work/structdb2/formula_vocab.txt work/train_struct_rep.parquet work/train_ds.parquet work/train_meta2.parquet`
- outputs: `work/feat8_v10_C1s_orig.parquet work/feat8_v10_H_C1_orig.parquet work/feat8_v10_H_C2_orig.parquet work/feat8_v10_R_c1_orig.parquet work/feat8_v10_R_c2_orig.parquet`
- expected: 19 min, 16 GB, continues from partial work

**S54 stage_a**
- script: `src_v10r/cv_ranker.py`, run from `.`
- interpreter: .venv_kg -I
- environment: `TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CASMI_STRUCTDB=work/structdb2 CASMI_INSTR_POLICY=avg12 CASMI_CV_PREC_NOISE=1 CASMI_C1_MIRROR_THR=0 CASMI_COPY_EXCL=1 CASMI_FRAG_CFG=f1par CASMI_REFCOUNT_FULL=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`
- arguments: `--feats work/feat8_v10_C1s.parquet,work/feat8_v10_H_C1.parquet,work/feat8_v10_H_C2.parquet,work/feat8_v10_R_c1.parquet,work/feat8_v10_R_c2.parquet --qw --drop tr_e180,tr_nspec --rounds 1600 --lgb_params {"num_leaves":127,"min_child_samples":800} --oof_out work/oofA_v10.parquet --save_models work/rankerA_v10`
- inputs: `$FEAT_FILES $FEAT_FCFG work/feat8_v10_C1s_orig.parquet work/feat8_v10_H_C1_orig.parquet work/feat8_v10_H_C2_orig.parquet work/feat8_v10_R_c1_orig.parquet work/feat8_v10_R_c2_orig.parquet work/queries_H.parquet work/queries_R.parquet`
- outputs: `work/oofA_v10.parquet $RANKER_A`
- expected: 16 min, 30 GB

### 9. Generator tables v10 and v11 with their GLACIER features

**S55 sb_v10**
- script: `src_v10r/gen_stageB_data.py`, run from `.`
- interpreter: .venv_msp -I
- environment: `TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CASMI_STRUCTDB=work/structdb2 CASMI_INSTR_POLICY=avg12 CASMI_CV_PREC_NOISE=1 CASMI_C1_MIRROR_THR=0 CASMI_COPY_EXCL=1 CASMI_FRAG_CFG=f1par CASMI_REFCOUNT_FULL=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 GEN_VERSION=2 GEN_MODE=group GEN_PARENTS=5 GEN_MAXV=400 GEN_KEEP=100 GEN_ANALOG=1 GEN_EDIT2=1 GEN_PRESEL_DRE=1 GEN_DEDUP=1 GEN_DBEDIT=1 GEN_DBPAR=40 GEN_DBPAR_EDIT=40 GEN_KEEP_DB=100`
- arguments: `--feats work/feat8_v10_C1s.parquet,work/feat8_v10_H_C1.parquet,work/feat8_v10_H_C2.parquet,work/feat8_v10_R_c1.parquet,work/feat8_v10_R_c2.parquet --oof work/oofA_v10.parquet --queries work/qC1s.parquet,work/qH0.parquet,work/qR_c1.parquet,work/qR_c2.parquet --out work/sb_v10.parquet --enc work/enc_v6c/model.pt --dreams --c3s --topk 60 --rankerA work/rankerA_v10 --sample 0 --workers 12`
- inputs: `$GEN_IN`
- outputs: `work/sb_v10.parquet work/sb_v10.gencfg.json work/sb_v10.fcfg.json`
- expected: 403 min, 30 GB, GPU

**S56 glsb_v10**
- script: `src_v10r/run_glacier_sb.py`, run from `.`
- interpreter: .venv_msp
- environment: `TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CASMI_STRUCTDB=work/structdb2 CASMI_INSTR_POLICY=avg12 CASMI_CV_PREC_NOISE=1 CASMI_C1_MIRROR_THR=0 CASMI_COPY_EXCL=1 CASMI_FRAG_CFG=f1par CASMI_REFCOUNT_FULL=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=ext/dgl_stub:ext/ms-pred/src`
- arguments: `--sb work/sb_v10.parquet --queries work/qC1s.parquet,work/qH0.parquet,work/qR_c1.parquet,work/qR_c2.parquet --out work/glsb_v10.parquet --ckpt work/glacier_ft3_slim.ckpt --adduct_mode all --workers 8`
- inputs: `work/sb_v10.parquet $GL_IN`
- outputs: `work/glsb_v10.parquet work/glsb_v10.parquet.meta.json`
- expected: 181 min, 20 GB, GPU, continues from partial work

**S57 code_v11**
- script: `repro/assert_code.py`, run from `.`
- interpreter: .venv_msp -I -B
- arguments: `--tree src_v12 --feature e49881ae8db9fe3e81c1ed9f46a46853 --gen ce40d84b3989379206f16e4c931f8a4a`
- inputs: `$T_V12/featurize.py`
- outputs: none (check step)
- expected: 1 min, 2 GB

**S58 sb_v11**
- script: `src_v12/gen_stageB_data.py`, run from `.`
- interpreter: .venv_msp -I
- environment: `TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CASMI_STRUCTDB=work/structdb2 CASMI_INSTR_POLICY=avg12 CASMI_CV_PREC_NOISE=1 CASMI_C1_MIRROR_THR=0 CASMI_COPY_EXCL=1 CASMI_FRAG_CFG=f1par CASMI_REFCOUNT_FULL=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 GEN_VERSION=2 GEN_MODE=group GEN_PARENTS=5 GEN_MAXV=400 GEN_KEEP=100 GEN_ANALOG=1 GEN_EDIT2=1 GEN_PRESEL_DRE=1 GEN_DEDUP=1 GEN_DBEDIT=1 GEN_DBPAR=80 GEN_DBPAR_EDIT=40 GEN_KEEP_DB=150 GEN_DBPAR_SCORE=simll`
- arguments: `--feats work/feat8_v10_C1s.parquet,work/feat8_v10_H_C1.parquet,work/feat8_v10_H_C2.parquet,work/feat8_v10_R_c1.parquet,work/feat8_v10_R_c2.parquet --oof work/oofA_v10.parquet --queries work/qC1s.parquet,work/qH0.parquet,work/qR_c1.parquet,work/qR_c2.parquet --out work/sb_v11.parquet --enc work/enc_v6c/model.pt --dreams --c3s --c3l --topk 60 --rankerA work/rankerA_v10 --workers 12 --chunk 480`
- inputs: `$GEN_IN`
- outputs: `work/sb_v11.parquet work/sb_v11.gencfg.json work/sb_v11.fcfg.json`
- expected: 525 min, 30 GB, GPU

**S59 glsb_v11**
- script: `src_v11/run_glacier_sb.py`, run from `.`
- interpreter: .venv_msp
- environment: `TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CASMI_STRUCTDB=work/structdb2 CASMI_INSTR_POLICY=avg12 CASMI_CV_PREC_NOISE=1 CASMI_C1_MIRROR_THR=0 CASMI_COPY_EXCL=1 CASMI_FRAG_CFG=f1par CASMI_REFCOUNT_FULL=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=ext/dgl_stub:ext/ms-pred/src`
- arguments: `--sb work/sb_v11.parquet --queries work/qC1s.parquet,work/qH0.parquet,work/qR_c1.parquet,work/qR_c2.parquet --out work/glsb_v11_new.parquet --ckpt work/glacier_ft3_slim.ckpt --adduct_mode all --workers 8 --existing work/glsb_v10.parquet`
- inputs: `work/sb_v11.parquet work/glsb_v10.parquet $GL_IN`
- outputs: `work/glsb_v11_new.parquet work/glsb_v11_new.parquet.meta.json`
- expected: 65 min, 20 GB, GPU, continues from partial work

### 10. Parent ranker (work/run_pr_dump_v11.sh, then SOLUTION.md section 7 step 2)

**S60 code_v13**
- script: `repro/assert_code.py`, run from `.`
- interpreter: .venv_msp -I -B
- arguments: `--tree src_v13 --feature e49881ae8db9fe3e81c1ed9f46a46853 --gen 62c0008e867d758ac968365c57b49d70`
- inputs: `$T_V13/featurize.py`
- outputs: none (check step)
- expected: 1 min, 2 GB

**S61 parent_dump**
- script: `src_v13/gen_stageB_data.py`, run from `.`
- interpreter: .venv_msp -I
- environment: `TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CASMI_STRUCTDB=work/structdb2 CASMI_INSTR_POLICY=avg12 CASMI_CV_PREC_NOISE=1 CASMI_C1_MIRROR_THR=0 CASMI_COPY_EXCL=1 CASMI_FRAG_CFG=f1par CASMI_REFCOUNT_FULL=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 GEN_VERSION=2 GEN_MODE=group GEN_PARENTS=5 GEN_MAXV=400 GEN_KEEP=100 GEN_ANALOG=1 GEN_EDIT2=1 GEN_PRESEL_DRE=1 GEN_DEDUP=1 GEN_DBEDIT=1 GEN_DBPAR=80 GEN_DBPAR_EDIT=40 GEN_KEEP_DB=150 GEN_DBPAR_SCORE=simll GEN_C3_HIDDEN=1`
- arguments: `--feats work/feat8_v10_C1s.parquet,work/feat8_v10_H_C1.parquet,work/feat8_v10_H_C2.parquet,work/feat8_v10_R_c1.parquet,work/feat8_v10_R_c2.parquet --oof work/oofA_v10.parquet --queries work/qC1s.parquet,work/qH0.parquet,work/qR_c1.parquet,work/qR_c2.parquet --enc work/enc_v6c/model.pt --dreams --c3s --c3l --topk 60 --rankerA work/rankerA_v10 --workers 12 --chunk 480 --only_variants C3S,C3L --diag_only --dump_parents work/parent_ranker_v13/dump_v11.parquet --dump_pool_only --out work/parent_ranker_v13/gen_dump_v11.parquet`
- inputs: `$GEN_IN`
- outputs: `work/parent_ranker_v13/dump_v11.parquet work/parent_ranker_v13/dump_v11.json work/parent_ranker_v13/gen_dump_v11_diag.parquet`
- expected: 63 min, 30 GB, GPU

**S62 parent_label**
- script: `src_v13/parent_ranker_label.py`, run from `.`
- interpreter: .venv_msp -I
- environment: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CASMI_STRUCTDB=work/structdb2`
- arguments: `--dump work/parent_ranker_v13/dump_v11.parquet --workers 6 --full_check 50`
- inputs: `work/parent_ranker_v13/dump_v11.parquet $DB work/train_ds.parquet work/train_meta2.parquet work/train_struct_rep.parquet work/train_struct_fp_packed.npy`
- outputs: `work/parent_ranker_v13/dump_v11_labels.parquet work/parent_ranker_v13/dump_v11_labels_tasks.parquet work/parent_ranker_v13/dump_v11_labels.json`
- expected: 230 min, 24 GB

**S63 parent_train**
- script: `src_v13/parent_ranker_train.py`, run from `.`
- interpreter: .venv_msp -I
- environment: `OMP_NUM_THREADS=8`
- arguments: `--dump work/parent_ranker_v13/dump_v11.parquet --out work/parent_ranker_v13 --threads 8`
- inputs: `work/parent_ranker_v13/dump_v11.parquet work/parent_ranker_v13/dump_v11.json work/parent_ranker_v13/dump_v11_labels.parquet work/parent_ranker_v13/dump_v11_labels_tasks.parquet`
- outputs: `$PARENT_RANKER $PARENT_OOF`
- expected: 15 min, 30 GB

### 11. Generator table v13, its GLACIER features and the deployed stage-B fit (continuation of 2026-10-27, work/run_rebuild_v13_cont.sh:11)

**S64 sb_v13**
- script: `src_v13/gen_stageB_data.py`, run from `.`
- interpreter: .venv_msp -I
- environment: `TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CASMI_STRUCTDB=work/structdb2 CASMI_INSTR_POLICY=avg12 CASMI_CV_PREC_NOISE=1 CASMI_C1_MIRROR_THR=0 CASMI_COPY_EXCL=1 CASMI_FRAG_CFG=f1par CASMI_REFCOUNT_FULL=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 GEN_VERSION=2 GEN_MODE=group GEN_PARENTS=5 GEN_MAXV=400 GEN_KEEP=100 GEN_ANALOG=1 GEN_EDIT2=1 GEN_PRESEL_DRE=1 GEN_DEDUP=1 GEN_DBEDIT=1 GEN_DBPAR=80 GEN_KEEP_DB=150 GEN_C3_HIDDEN=1 GEN_DBPAR_SCORE=lgb GEN_DBPAR_EDIT=100 GEN_DBPAR_MODEL=work/parent_ranker_v13 GEN_DBPAR_POOL=400 GEN_DBPAR_K0=40`
- arguments: `--feats work/feat8_v10_C1s.parquet,work/feat8_v10_H_C1.parquet,work/feat8_v10_H_C2.parquet,work/feat8_v10_R_c1.parquet,work/feat8_v10_R_c2.parquet --oof work/oofA_v10.parquet --queries work/qC1s.parquet,work/qH0.parquet,work/qR_c1.parquet,work/qR_c2.parquet --out work/sb_v13.parquet --enc work/enc_v6c/model.pt --dreams --c3s --c3l --topk 60 --rankerA work/rankerA_v10 --workers 10 --chunk 480`
- inputs: `$GEN_IN $PARENT_RANKER`
- outputs: `work/sb_v13.parquet work/sb_v13.gencfg.json work/sb_v13.fcfg.json`
- expected: 407 min, 30 GB, GPU

**S65 glsb_v13**
- script: `src_v11/run_glacier_sb.py`, run from `.`
- interpreter: .venv_msp
- environment: `TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CASMI_STRUCTDB=work/structdb2 CASMI_INSTR_POLICY=avg12 CASMI_CV_PREC_NOISE=1 CASMI_C1_MIRROR_THR=0 CASMI_COPY_EXCL=1 CASMI_FRAG_CFG=f1par CASMI_REFCOUNT_FULL=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=ext/dgl_stub:ext/ms-pred/src`
- arguments: `--sb work/sb_v13.parquet --queries work/qC1s.parquet,work/qH0.parquet,work/qR_c1.parquet,work/qR_c2.parquet --out work/glsb_v13_new.parquet --ckpt work/glacier_ft3_slim.ckpt --adduct_mode all --workers 8 --existing work/glsb_v10.parquet,work/glsb_v11_new.parquet`
- inputs: `work/sb_v13.parquet work/glsb_v10.parquet work/glsb_v11_new.parquet $GL_IN`
- outputs: `work/glsb_v13_new.parquet work/glsb_v13_new.parquet.meta.json`
- expected: 37 min, 20 GB, GPU, continues from partial work

**S66 stage_b**
- script: `src_v11/train_stageB2.py`, run from `.`
- interpreter: .venv_msp -I
- environment: `OMP_WAIT_POLICY=PASSIVE`
- arguments: `--sb work/sb_v13.parquet --gl work/glsb_v10.parquet,work/glsb_v11_new.parquet,work/glsb_v13_new.parquet --topk 40 --drop tr_nspec --f32 --c3l_weight 0 --out work/rankerB2_v13_noc3l`
- inputs: `work/sb_v13.parquet work/sb_v13.gencfg.json work/sb_v13.fcfg.json $GL13_FILES work/queries_H.parquet work/queries_R.parquet`
- outputs: `$RANKER_B`
- expected: 9 min, 39 GB

### 12. Stage-B blend families (work/sweep_1031/run_finals.sh): the deployed recipe plus one change, deterministic

**S67 blend_c63m**
- script: `src_v13/train_stageB2_2p.py`, run from `.`
- interpreter: .venv_msp -I
- environment: `OMP_WAIT_POLICY=PASSIVE`
- arguments: `--sb work/sb_v13.parquet --gl work/glsb_v10.parquet,work/glsb_v11_new.parquet,work/glsb_v13_new.parquet --topk 40 --f32 --c3l_weight 0 --drop tr_nspec --lgb_params {"num_leaves":63,"min_child_samples":150,"deterministic":true,"force_row_wise":true} --out work/sb_final/c63m`
- inputs: `work/sb_v13.parquet work/sb_v13.gencfg.json work/sb_v13.fcfg.json $GL13_FILES work/queries_H.parquet work/queries_R.parquet`
- outputs: `work/sb_final/c63m/features.json work/sb_final/c63m/lgb_seed0.txt work/sb_final/c63m/lgb_seed1.txt work/sb_final/c63m/lgb_seed2.txt`
- expected: 9 min, 39 GB

**S68 blend_r800l**
- script: `src_v13/train_stageB2_2p.py`, run from `.`
- interpreter: .venv_msp -I
- environment: `OMP_WAIT_POLICY=PASSIVE`
- arguments: `--sb work/sb_v13.parquet --gl work/glsb_v10.parquet,work/glsb_v11_new.parquet,work/glsb_v13_new.parquet --topk 40 --f32 --c3l_weight 0 --drop tr_nspec --lgb_params {"learning_rate":0.025,"deterministic":true,"force_row_wise":true} --rounds 800 --out work/sb_final/r800l`
- inputs: `work/sb_v13.parquet work/sb_v13.gencfg.json work/sb_v13.fcfg.json $GL13_FILES work/queries_H.parquet work/queries_R.parquet`
- outputs: `work/sb_final/r800l/features.json work/sb_final/r800l/lgb_seed0.txt work/sb_final/r800l/lgb_seed1.txt work/sb_final/r800l/lgb_seed2.txt`
- expected: 11 min, 39 GB

**S69 blend_sig2**
- script: `src_v13/train_stageB2_2p.py`, run from `.`
- interpreter: .venv_msp -I
- environment: `OMP_WAIT_POLICY=PASSIVE`
- arguments: `--sb work/sb_v13.parquet --gl work/glsb_v10.parquet,work/glsb_v11_new.parquet,work/glsb_v13_new.parquet --topk 40 --f32 --c3l_weight 0 --drop tr_nspec --lgb_params {"sigmoid":2.0,"deterministic":true,"force_row_wise":true} --out work/sb_final/sig2`
- inputs: `work/sb_v13.parquet work/sb_v13.gencfg.json work/sb_v13.fcfg.json $GL13_FILES work/queries_H.parquet work/queries_R.parquet`
- outputs: `work/sb_final/sig2/features.json work/sb_final/sig2/lgb_seed0.txt work/sb_final/sig2/lgb_seed1.txt work/sb_final/sig2/lgb_seed2.txt`
- expected: 9 min, 39 GB

### 13. Parent re-rank model (work/pg_1101/run2.sh and after2.sh; the features need the GPU)

**S70 parent_gl**
- script: `repro/parent_rerank/parent_gl.py`, run from `.`
- interpreter: .venv_msp -I
- environment: `PYTHONWARNINGS=ignore OMP_NUM_THREADS=2`
- arguments: `2293 300`
- inputs: `$PARENT_OOF work/parent_ranker_v13/dump_v11.parquet $DB work/train_ds.parquet work/vocab.json $TRAIN $SPEC work/train_meta2.parquet work/queries_H.parquet work/queries_R.parquet $GLCKPT`
- outputs: `work/pg_1101/all_rows.parquet work/pg_1101/feats.parquet`
- expected: 35 min, 14 GB, GPU, continues from partial work, up to 40 tries after a memory stop

**S71 parent_fit**
- script: `repro/parent_rerank/fit.py`, run from `.`
- interpreter: .venv_msp -I
- arguments: `none`
- inputs: `work/pg_1101/all_rows.parquet work/pg_1101/feats.parquet $T_RR/parent_rerank.py`
- outputs: `work/pg_1101/model/lgb.txt work/pg_1101/model/features.json`
- expected: 9 min, 2 GB

### 14. Packaging (the Kaggle dataset folders, without any upload)

**S72 ds_structdb2**
- script: `repro/assemble_datasets.sh`, run from `.`
- interpreter: bash
- arguments: `structdb2`
- inputs: `$DB`
- outputs: `kaggle/ds_structdb2/dataset-metadata.json`
- expected: 1 min, 1 GB

**S73 ds_lib10**
- script: `src_v13t/package_kaggle.py`, run from `.`
- interpreter: .venv_msp -I
- arguments: `--what lib10`
- inputs: `$LIB`
- outputs: `kaggle/ds_lib10/spec_mz.npy kaggle/ds_lib10/spec_int.npy kaggle/ds_lib10/spec_off.npy kaggle/ds_lib10/train_ds.parquet kaggle/ds_lib10/train_meta2.parquet kaggle/ds_lib10/lib_frag.npz kaggle/ds_lib10/lib_nl.npz kaggle/ds_lib10/train_struct_fp_packed.npy kaggle/ds_lib10/train_struct_fp_db_packed.npy kaggle/ds_lib10/vocab.json`
- expected: 1 min, 2 GB

**S74 ds_dreams**
- script: `repro/assemble_datasets.sh`, run from `.`
- interpreter: bash
- arguments: `dreams`
- inputs: `work/dreams_lib.npy`
- outputs: `kaggle/ds_dreams/dreams_lib.npy kaggle/ds_dreams/dataset-metadata.json`
- expected: 1 min, 1 GB

**S75 ds_wheels**
- script: `repro/assemble_datasets.sh`, run from `.`
- interpreter: bash
- arguments: `wheels`
- inputs: `repro/assemble_datasets.sh`
- outputs: `kaggle/ds_wheels/dataset-metadata.json`
- expected: 3 min, 2 GB

**S76 code_pkg**
- script: `repro/assert_code.py`, run from `.`
- interpreter: .venv_msp -I -B
- arguments: `--tree src_v13t --feature e49881ae8db9fe3e81c1ed9f46a46853 --gen 62c0008e867d758ac968365c57b49d70 --stageb work/rankerB2_v13_noc3l/features.json`
- inputs: `$T_PKG/featurize.py work/rankerB2_v13_noc3l/features.json`
- outputs: none (check step)
- expected: 1 min, 2 GB

**S77 ds_models13t**
- script: `src_v13t/package_kaggle.py`, run from `.`
- interpreter: .venv_msp -I
- arguments: `--src src_v13t --what models --enc work/enc_v6c/model.pt --ranker work/rankerA_v10 --ranker_b work/rankerB2_v13_noc3l --glacier work/glacier_ft3_slim.ckpt --glacier_mode all --models_dir kaggle/ds_models13_v13t --dreams_ckpt work/dreams_embedding_slim.pt --stage1 work/stage1_v10 --gen_penalty_sd 0.5 --gen_penalty_src {"0": 0.5, "1": 3.0, "2": 0.5, "3": 0.5} --coc_boost 0.5 --pc_demote 0.5 --parent_ranker work/parent_ranker_v13`
- inputs: `$ENC $RANKER_A $RANKER_B $PARENT_RANKER $STAGE1 $GLCKPT work/dreams_embedding_slim.pt work/train_struct_rep.parquet work/vocab.json ext/ms-pred/LICENSE ext/ms-pred/src/ms_pred/__init__.py ext/dgl_stub/dgl/__init__.py`
- outputs: `$MODELS/enc/model.pt $MODELS/ranker/features.json $MODELS/ranker_b/features.json $MODELS/stage1/features.json $MODELS/parent_ranker/all.txt $MODELS/glacier/best.ckpt $MODELS/glacier/mode.txt $MODELS/dreams/embedding_model.pt $MODELS/dreams/ATTRIBUTION.txt $MODELS/code/kaggle_infer.py $MODELS/train_struct_rep.parquet $MODELS/vocab.json`
- expected: 1 min, 2 GB

**S78 ds_meta**
- script: `repro/assemble_datasets.sh`, run from `.`
- interpreter: bash
- arguments: `meta`
- inputs: `kaggle/ds_lib10/spec_mz.npy $MODELS/enc/model.pt`
- outputs: `kaggle/ds_lib10/dataset-metadata.json $MODELS/dataset-metadata.json`
- expected: 1 min, 1 GB

**S79 ds_parentrr**
- script: `repro/assemble_datasets.sh`, run from `.`
- interpreter: bash
- arguments: `parentrr`
- inputs: `$T_RR/kaggle_infer.py $T_RR/parent_rerank.py work/pg_1101/model/lgb.txt work/pg_1101/model/features.json`
- outputs: `kaggle/ds_parentrr/kaggle_infer.py kaggle/ds_parentrr/parent_rerank.py kaggle/ds_parentrr/lgb.txt kaggle/ds_parentrr/features.json kaggle/ds_parentrr/dataset-metadata.json`
- expected: 1 min, 1 GB

**S80 ds_v13tb**
- script: `repro/assemble_datasets.sh`, run from `.`
- interpreter: bash
- arguments: `v13tb`
- inputs: `$T_BL/kaggle_infer.py $T_BL/parent_rerank.py work/pg_1101/model/lgb.txt work/pg_1101/model/features.json work/sb_final/c63m/lgb_seed0.txt work/sb_final/r800l/lgb_seed0.txt work/sb_final/sig2/lgb_seed0.txt`
- outputs: `kaggle/ds_v13tb/kaggle_infer.py kaggle/ds_v13tb/parent_rerank.py kaggle/ds_v13tb/lgb.txt kaggle/ds_v13tb/features.json kaggle/ds_v13tb/blend/c63m/features.json kaggle/ds_v13tb/blend/r800l/features.json kaggle/ds_v13tb/blend/sig2/features.json kaggle/ds_v13tb/dataset-metadata.json`
- expected: 1 min, 1 GB

**S81 test_package**
- script: `repro/test_package.sh`, run from `.`
- interpreter: bash
- arguments: `full`
- inputs: `$MODELS/code/kaggle_infer.py kaggle/ds_lib10/spec_mz.npy kaggle/ds_dreams/dreams_lib.npy $DB data/comp/test.parquet data/comp/sample_submission.csv`
- outputs: `$LOCALSUB/submission_v13t.csv $LOCALSUB/submission_v13t.gate`
- expected: 14 min, 30 GB, GPU

**S82 test_overlay**
- script: `repro/test_package.sh`, run from `.`
- interpreter: bash
- arguments: `overlay`
- inputs: `$MODELS/code/kaggle_infer.py kaggle/ds_v13tb/kaggle_infer.py kaggle/ds_v13tb/lgb.txt kaggle/ds_lib10/spec_mz.npy kaggle/ds_dreams/dreams_lib.npy $DB data/comp/test.parquet data/comp/sample_submission.csv`
- outputs: `$LOCALSUB/submission_v13tab_smoke.csv $LOCALSUB/submission_v13tab_smoke.gate`
- expected: 6 min, 30 GB, GPU

**S83 compare_deployed**
- script: `repro/assemble_datasets.sh`, run from `.`
- interpreter: bash
- arguments: `compare `
- inputs: `kaggle/sub_v13tan/sub.py kaggle/sub_v13tan/kernel-metadata.json kaggle/sub_v13tap/sub.py kaggle/sub_v13tap/kernel-metadata.json kaggle/sub_v13tab/sub.py kaggle/sub_v13tab/kernel-metadata.json kaggle/sub_v13tabr/sub.py kaggle/sub_v13tabr/kernel-metadata.json kaggle/sub_v13tabra/sub.py kaggle/sub_v13tabra/kernel-metadata.json`
- outputs: none (check step)
- expected: 3 min, 1 GB

**S84 test_tabra**
- script: `repro/test_package.sh`, run from `.`
- interpreter: bash
- arguments: `kernel sub_v13tabra`
- inputs: `$MODELS/code/kaggle_infer.py kaggle/ds_v13tb/kaggle_infer.py kaggle/ds_v13tb/lgb.txt kaggle/ds_lib10/spec_mz.npy kaggle/ds_dreams/dreams_lib.npy $DB data/comp/test.parquet data/comp/sample_submission.csv kaggle/sub_v13tabra/sub.py`
- outputs: `$LOCALSUB/submission_v13tabra_smoke.csv $LOCALSUB/submission_v13tabra_smoke.gate`
- expected: 6 min, 30 GB, GPU

### 15. FPS overlay ds_v13td and the sub_v13tabrf kernel gate (FPS_SHIPPED=1, the default since sub_v13tabrf was submitted)

**P01 ds_v13td**
- script: `repro/assemble_datasets.sh`, run from `.`
- interpreter: bash
- arguments: `v13td`
- inputs: `$T_BL/kaggle_infer.py $T_BL/parent_rerank.py repro/overlays/v13td_fps.patch work/pg_1101/model/lgb.txt work/pg_1101/model/features.json work/sb_final/c63m/lgb_seed0.txt work/sb_final/r800l/lgb_seed0.txt work/sb_final/sig2/lgb_seed0.txt`
- outputs: `kaggle/ds_v13td/kaggle_infer.py kaggle/ds_v13td/parent_rerank.py kaggle/ds_v13td/lgb.txt kaggle/ds_v13td/features.json kaggle/ds_v13td/blend/c63m/features.json kaggle/ds_v13td/blend/r800l/features.json kaggle/ds_v13td/blend/sig2/features.json kaggle/ds_v13td/dataset-metadata.json`
- expected: 1 min, 1 GB

**P02 test_fps**
- script: `repro/test_package.sh`, run from `.`
- interpreter: bash
- arguments: `kernel sub_v13tabrf`
- inputs: `$MODELS/code/kaggle_infer.py kaggle/ds_v13td/kaggle_infer.py kaggle/ds_v13td/lgb.txt kaggle/ds_lib10/spec_mz.npy kaggle/ds_lib10/train_struct_fp_packed.npy kaggle/ds_dreams/dreams_lib.npy $DB data/comp/test.parquet data/comp/sample_submission.csv kaggle/sub_v13tabrf/sub.py`
- outputs: `$LOCALSUB/submission_v13tabrf_smoke.csv $LOCALSUB/submission_v13tabrf_smoke.gate`
- expected: 7 min, 30 GB, GPU

### 16. S1b overlay ds_v13te and the sub_v13tabrfs kernel gate (S1B_SHIPPED=1, the default since sub_v13tabrfs was submitted)

**P03 ds_v13te**
- script: `repro/assemble_datasets.sh`, run from `.`
- interpreter: bash
- arguments: `v13te`
- inputs: `kaggle/ds_v13td/kaggle_infer.py kaggle/ds_v13td/parent_rerank.py kaggle/ds_v13td/lgb.txt kaggle/ds_v13td/features.json kaggle/ds_v13td/blend/c63m/features.json kaggle/ds_v13td/blend/r800l/features.json kaggle/ds_v13td/blend/sig2/features.json repro/overlays/v13te_s1b.patch repro/overlays/v13te_prefetchd.py`
- outputs: `kaggle/ds_v13te/kaggle_infer.py kaggle/ds_v13te/prefetchd.py kaggle/ds_v13te/parent_rerank.py kaggle/ds_v13te/lgb.txt kaggle/ds_v13te/features.json kaggle/ds_v13te/blend/c63m/features.json kaggle/ds_v13te/blend/r800l/features.json kaggle/ds_v13te/blend/sig2/features.json kaggle/ds_v13te/dataset-metadata.json`
- expected: 1 min, 1 GB

**P04 test_s1b**
- script: `repro/test_package.sh`, run from `.`
- interpreter: bash
- arguments: `kernel sub_v13tabrfs sub_v13tabrf`
- inputs: `$MODELS/code/kaggle_infer.py kaggle/ds_v13te/kaggle_infer.py kaggle/ds_v13te/prefetchd.py kaggle/ds_v13te/lgb.txt kaggle/ds_lib10/spec_mz.npy kaggle/ds_lib10/train_struct_fp_packed.npy kaggle/ds_dreams/dreams_lib.npy $DB data/comp/test.parquet data/comp/sample_submission.csv kaggle/sub_v13tabrfs/sub.py $LOCALSUB/submission_v13tabrf_smoke.csv`
- outputs: `$LOCALSUB/submission_v13tabrfs_smoke.csv $LOCALSUB/submission_v13tabrfs_smoke.gate`
- expected: 7 min, 32 GB, GPU

### 17. L5p overlay ds_v13tg and the sub_v13tabrfg kernel gate (L5P_SHIPPED=1, the default since sub_v13tabrfg was submitted)

**P05 ds_v13tg**
- script: `repro/assemble_datasets.sh`, run from `.`
- interpreter: bash
- arguments: `v13tg`
- inputs: `kaggle/ds_v13te/kaggle_infer.py kaggle/ds_v13te/prefetchd.py kaggle/ds_v13te/parent_rerank.py kaggle/ds_v13te/lgb.txt kaggle/ds_v13te/features.json kaggle/ds_v13te/blend/c63m/features.json kaggle/ds_v13te/blend/r800l/features.json kaggle/ds_v13te/blend/sig2/features.json repro/overlays/v13tg_l5p.patch`
- outputs: `kaggle/ds_v13tg/kaggle_infer.py kaggle/ds_v13tg/prefetchd.py kaggle/ds_v13tg/parent_rerank.py kaggle/ds_v13tg/lgb.txt kaggle/ds_v13tg/features.json kaggle/ds_v13tg/blend/c63m/features.json kaggle/ds_v13tg/blend/r800l/features.json kaggle/ds_v13tg/blend/sig2/features.json kaggle/ds_v13tg/dataset-metadata.json`
- expected: 1 min, 1 GB

**P06 test_l5p**
- script: `repro/test_package.sh`, run from `.`
- interpreter: bash
- arguments: `kernel sub_v13tabrfg`
- inputs: `$MODELS/code/kaggle_infer.py kaggle/ds_v13tg/kaggle_infer.py kaggle/ds_v13tg/prefetchd.py kaggle/ds_v13tg/parent_rerank.py kaggle/ds_v13tg/lgb.txt kaggle/ds_lib10/spec_mz.npy kaggle/ds_lib10/train_struct_fp_packed.npy kaggle/ds_dreams/dreams_lib.npy $DB data/comp/test.parquet data/comp/sample_submission.csv kaggle/sub_v13tabrfg/sub.py`
- outputs: `$LOCALSUB/submission_v13tabrfg_smoke.csv $LOCALSUB/submission_v13tabrfg_smoke.gate`
- expected: 7 min, 32 GB, GPU

### E. Reproduction check and cross-validation of stage B

**E01 genchk_v13def**
- script: `src_v13/gen_stageB_data.py`, run from `.`
- interpreter: .venv_msp -I
- environment: `TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CASMI_STRUCTDB=work/structdb2 CASMI_INSTR_POLICY=avg12 CASMI_CV_PREC_NOISE=1 CASMI_C1_MIRROR_THR=0 CASMI_COPY_EXCL=1 CASMI_FRAG_CFG=f1par CASMI_REFCOUNT_FULL=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 GEN_VERSION=2 GEN_MODE=group GEN_PARENTS=5 GEN_MAXV=400 GEN_KEEP=100 GEN_ANALOG=1 GEN_EDIT2=1 GEN_PRESEL_DRE=1 GEN_DEDUP=1 GEN_DBEDIT=1 GEN_DBPAR=80 GEN_DBPAR_EDIT=40 GEN_KEEP_DB=150 GEN_DBPAR_SCORE=simll GEN_C3_HIDDEN=0`
- arguments: `--feats work/feat8_v10_C1s.parquet,work/feat8_v10_H_C1.parquet,work/feat8_v10_H_C2.parquet,work/feat8_v10_R_c1.parquet,work/feat8_v10_R_c2.parquet --oof work/oofA_v10.parquet --queries work/qC1s.parquet,work/qH0.parquet,work/qR_c1.parquet,work/qR_c2.parquet --enc work/enc_v6c/model.pt --dreams --c3s --c3l --topk 60 --rankerA work/rankerA_v10 --workers 6 --chunk 120 --only_variants C3S,C3L --sample 200 --out work/genchk_v13def.parquet`
- inputs: `$GEN_IN`
- outputs: `work/genchk_v13def.parquet`
- expected: 3 min, 20 GB, GPU

**E02 genchk_compare**
- script: `repro/check_genchk.py`, run from `.`
- interpreter: .venv_msp -I
- arguments: `work/genchk_v13def.parquet work/sb_v11.parquet`
- inputs: `work/genchk_v13def.parquet work/sb_v11.parquet`
- outputs: none (check step)
- expected: 2 min, 16 GB

**E03 cv_v11**
- script: `src_v11/train_stageB2.py`, run from `.`
- interpreter: .venv_msp -I
- environment: `OMP_WAIT_POLICY=PASSIVE`
- arguments: `--sb work/sb_v11.parquet --gl work/glsb_v10.parquet,work/glsb_v11_new.parquet --topk 40 --drop tr_nspec --f32 --c3l_weight 0 --cv --scores_out work/cvB2_v11_noc3l_scores.parquet`
- inputs: `work/sb_v11.parquet work/glsb_v10.parquet work/glsb_v11_new.parquet work/queries_H.parquet work/queries_R.parquet`
- outputs: `work/cvB2_v11_noc3l_scores.parquet`
- expected: 20 min, 39 GB

**E04 cv_v13**
- script: `src_v11/train_stageB2.py`, run from `.`
- interpreter: .venv_msp -I
- environment: `OMP_WAIT_POLICY=PASSIVE`
- arguments: `--sb work/sb_v13.parquet --gl work/glsb_v10.parquet,work/glsb_v11_new.parquet,work/glsb_v13_new.parquet --topk 40 --drop tr_nspec --f32 --c3l_weight 0 --cv --scores_out work/cvB2_v13_noc3l_scores.parquet`
- inputs: `work/sb_v13.parquet $GL13_FILES work/queries_H.parquet work/queries_R.parquet`
- outputs: `work/cvB2_v13_noc3l_scores.parquet`
- expected: 10 min, 39 GB

**E05 v11_folds**
- script: `src_v13/train_stageB2_2p.py`, run from `.`
- interpreter: .venv_msp -I
- environment: `OMP_WAIT_POLICY=PASSIVE`
- arguments: `--sb work/sb_v11.parquet --gl work/glsb_v10.parquet,work/glsb_v11_new.parquet --topk 40 --drop tr_nspec --f32 --c3l_weight 0 --cv --save_folds work/cvB2_v11_noc3l_folds --check_scores work/cvB2_v11_noc3l_scores.parquet`
- inputs: `work/sb_v11.parquet work/glsb_v10.parquet work/glsb_v11_new.parquet work/cvB2_v11_noc3l_scores.parquet work/queries_H.parquet work/queries_R.parquet`
- outputs: `work/cvB2_v11_noc3l_folds/fold4.txt`
- expected: 10 min, 39 GB

**E06 v11_on_v13**
- script: `src_v13/train_stageB2_2p.py`, run from `.`
- interpreter: .venv_msp -I
- environment: `OMP_WAIT_POLICY=PASSIVE`
- arguments: `--sb work/sb_v11.parquet --gl work/glsb_v10.parquet,work/glsb_v11_new.parquet --topk 40 --drop tr_nspec --f32 --c3l_weight 0 --cv --score_folds work/cvB2_v11_noc3l_folds --eval_sb work/sb_v13.parquet --eval_gl work/glsb_v10.parquet,work/glsb_v11_new.parquet,work/glsb_v13_new.parquet --scores_out work/cvB2_v11on13_noc3l_scores.parquet`
- inputs: `work/cvB2_v11_noc3l_folds/fold4.txt work/sb_v11.parquet work/sb_v13.parquet $GL13_FILES work/queries_H.parquet work/queries_R.parquet`
- outputs: `work/cvB2_v11on13_noc3l_scores.parquet`
- expected: 7 min, 39 GB

## Variables used above

- `COCONUT`: data/external/coconut/coconut_csv-10-2026.csv
- `DB`: work/structdb2/mono.npy work/structdb2/ik14.npy work/structdb2/smiles.bin work/structdb2/smiles_off.npy work/structdb2/formula_vocab.txt work/structdb2/f_formula_id.npy work/structdb2/f_n_cid.npy work/structdb2/f_n_sid.npy work/structdb2/f_n_pmid.npy work/structdb2/f_n_syn.npy work/structdb2/f_n_patent.npy work/structdb2/f_in_pc.npy work/structdb2/f_in_coc.npy work/structdb2/f_np_likeness.npy work/structdb2/f_coc_annot.npy work/structdb2/f_n_org.npy work/structdb2/f_n_coll.npy work/structdb2/f_in_tr.npy work/structdb2/f_tr_nspec.npy work/structdb2/f_tr_nlib.npy work/structdb2/f_tr_e180.npy work/structdb2/f_maccs.npy work/structdb2/f_npl.npy
- `DB_BUILT`: work/structdb2/mono.npy work/structdb2/ik14.npy work/structdb2/smiles.bin work/structdb2/smiles_off.npy work/structdb2/formula_vocab.txt work/structdb2/f_formula_id.npy work/structdb2/f_n_cid.npy work/structdb2/f_n_sid.npy work/structdb2/f_n_pmid.npy work/structdb2/f_n_syn.npy work/structdb2/f_n_patent.npy work/structdb2/f_in_pc.npy work/structdb2/f_in_coc.npy work/structdb2/f_np_likeness.npy work/structdb2/f_coc_annot.npy work/structdb2/f_n_org.npy work/structdb2/f_n_coll.npy work/structdb2/f_in_tr.npy work/structdb2/f_tr_nspec.npy work/structdb2/f_tr_nlib.npy work/structdb2/f_tr_e180.npy
- `DREAMS_CKPT`: ext/weights/dreams/embedding_model.ckpt
- `ENC`: work/enc_v6c/model.pt
- `FEAT_FCFG`: work/feat8_v10_C1s.fcfg.json work/feat8_v10_H_C1.fcfg.json work/feat8_v10_H_C2.fcfg.json work/feat8_v10_R_c1.fcfg.json work/feat8_v10_R_c2.fcfg.json
- `FEAT_FILES`: work/feat8_v10_C1s.parquet work/feat8_v10_H_C1.parquet work/feat8_v10_H_C2.parquet work/feat8_v10_R_c1.parquet work/feat8_v10_R_c2.parquet
- `FT2_VERSION`: 0
- `GEN_IN`: work/train_ds.parquet work/train_meta2.parquet work/train_struct_rep.parquet work/vocab.json work/spec_mz.npy work/spec_int.npy work/spec_off.npy work/lib_frag.npz work/lib_nl.npz work/train_struct_fp_packed.npy work/train_struct_fp_db_packed.npy work/structdb2/mono.npy work/structdb2/ik14.npy work/structdb2/smiles.bin work/structdb2/smiles_off.npy work/structdb2/formula_vocab.txt work/structdb2/f_formula_id.npy work/structdb2/f_n_cid.npy work/structdb2/f_n_sid.npy work/structdb2/f_n_pmid.npy work/structdb2/f_n_syn.npy work/structdb2/f_n_patent.npy work/structdb2/f_in_pc.npy work/structdb2/f_in_coc.npy work/structdb2/f_np_likeness.npy work/structdb2/f_coc_annot.npy work/structdb2/f_n_org.npy work/structdb2/f_n_coll.npy work/structdb2/f_in_tr.npy work/structdb2/f_tr_nspec.npy work/structdb2/f_tr_nlib.npy work/structdb2/f_tr_e180.npy work/structdb2/f_maccs.npy work/structdb2/f_npl.npy work/feat8_v10_C1s.parquet work/feat8_v10_H_C1.parquet work/feat8_v10_H_C2.parquet work/feat8_v10_R_c1.parquet work/feat8_v10_R_c2.parquet work/feat8_v10_C1s.fcfg.json work/feat8_v10_H_C1.fcfg.json work/feat8_v10_H_C2.fcfg.json work/feat8_v10_R_c1.fcfg.json work/feat8_v10_R_c2.fcfg.json work/qC1s.parquet work/qH0.parquet work/qR_c1.parquet work/qR_c2.parquet work/oofA_v10.parquet work/rankerA_v10/features.json work/rankerA_v10/lgb_seed0.txt work/rankerA_v10/lgb_seed1.txt work/rankerA_v10/lgb_seed2.txt work/rankerA_v10/lgb_seed3.txt work/rankerA_v10/lgb_seed4.txt work/enc_v6c/model.pt work/cv_prec_noise.npy work/dreams_lib.npy ext/weights/dreams/embedding_model.ckpt
- `GL13_FILES`: work/glsb_v10.parquet work/glsb_v11_new.parquet work/glsb_v13_new.parquet work/glsb_v10.parquet.meta.json work/glsb_v11_new.parquet.meta.json work/glsb_v13_new.parquet.meta.json
- `GLCKPT`: work/glacier_ft3_slim.ckpt
- `GL_IN`: work/qC1s.parquet work/qH0.parquet work/qR_c1.parquet work/qR_c2.parquet work/glacier_ft3_slim.ckpt data/comp/train.parquet work/train_ds.parquet work/train_meta2.parquet work/vocab.json work/spec_mz.npy work/spec_int.npy work/spec_off.npy
- `LIB`: work/train_ds.parquet work/train_meta2.parquet work/train_struct_rep.parquet work/vocab.json work/spec_mz.npy work/spec_int.npy work/spec_off.npy work/lib_frag.npz work/lib_nl.npz work/train_struct_fp_packed.npy work/train_struct_fp_db_packed.npy
- `LOCALSUB`: work/rebuild_localsub
- `MODELS`: kaggle/ds_models13_v13t
- `PARENT_OOF`: work/parent_ranker_v13/oof.parquet work/parent_ranker_v13/oof_tasks.parquet work/parent_ranker_v13/oof_ranks.parquet
- `PARENT_RANKER`: work/parent_ranker_v13/features.json work/parent_ranker_v13/all.txt work/parent_ranker_v13/fold0.txt work/parent_ranker_v13/fold1.txt work/parent_ranker_v13/fold2.txt work/parent_ranker_v13/fold3.txt work/parent_ranker_v13/fold4.txt
- `PC`: data/external/pubchem
- `PEAKS`: work/p128_mz.npy work/p128_int.npy work/p128_n.npy
- `QUERY_FILES`: work/qC1s.parquet work/qH0.parquet work/qR_c1.parquet work/qR_c2.parquet
- `RANKER_A`: work/rankerA_v10/features.json work/rankerA_v10/lgb_seed0.txt work/rankerA_v10/lgb_seed1.txt work/rankerA_v10/lgb_seed2.txt work/rankerA_v10/lgb_seed3.txt work/rankerA_v10/lgb_seed4.txt
- `RANKER_B`: work/rankerB2_v13_noc3l/features.json work/rankerB2_v13_noc3l/lgb_seed0.txt work/rankerB2_v13_noc3l/lgb_seed1.txt work/rankerB2_v13_noc3l/lgb_seed2.txt
- `SD`: ext/ms-pred/data/spec_datasets
- `SPEC`: work/spec_mz.npy work/spec_int.npy work/spec_off.npy
- `STAGE1`: work/stage1_v10/features.json work/stage1_v10/lgb_seed0.txt work/stage1_v10/lgb_seed1.txt work/stage1_v10/lgb_seed2.txt work/stage1_v10/folds/struct_fold.json work/stage1_v10/folds/lgb_fold0.txt work/stage1_v10/folds/lgb_fold1.txt work/stage1_v10/folds/lgb_fold2.txt work/stage1_v10/folds/lgb_fold3.txt work/stage1_v10/folds/lgb_fold4.txt
- `TRAIN`: data/comp/train.parquet
- `T_BL`: src_v13tb
- `T_PKG`: src_v13t
- `T_RR`: src_v13tp
- `T_V10`: src_v10r
- `T_V12`: src_v12
- `T_V13`: src_v13
- `WIN_FCFG`: work/win_v10_C1s.fcfg.json work/win_v10_H_C1.fcfg.json work/win_v10_H_C2.fcfg.json work/win_v10_R_c1.fcfg.json work/win_v10_R_c2.fcfg.json
- `WIN_FILES`: work/win_v10_C1s.parquet work/win_v10_H_C1.parquet work/win_v10_H_C2.parquet work/win_v10_R_c1.parquet work/win_v10_R_c2.parquet
