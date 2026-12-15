#!/usr/bin/env bash
# repro/rebuild_all.sh: one ordered driver from the public inputs to the deployed model set of the CASMI26 solution.
#
#   CASMI_ROOT=/path/to/tree repro/rebuild_all.sh          every step, skipping steps whose outputs exist
#   FROM=S30 TO=S42 repro/rebuild_all.sh                   a range of steps
#   ONLY="S11 S12" repro/rebuild_all.sh                    named steps
#   N_DUMP=20 N_FEAT=40 N_SB=40 repro/rebuild_all.sh       smoke sizes of the window, feature and stage-B tables
#   RUN_EVAL=1 repro/rebuild_all.sh                        adds the optional checks and cross-validation at the end (E01 to E06)
#   L5P_SHIPPED=0 repro/rebuild_all.sh                     leaves out section 17 (P05, P06), the L5p overlay of the submitted kernel
#                                                          sub_v13tabrfg (default 1 since its submission on 2026-11-08)
#   S1B_SHIPPED=0 L5P_SHIPPED=0 repro/rebuild_all.sh       also leaves out section 16 (P03, P04), the S1b overlay of the submitted kernel
#                                                          sub_v13tabrfs (default 1 since its submission on 2026-11-07). S1B_SHIPPED=0
#                                                          alone stops the driver at its guard: P05 builds on P03's ds_v13te
#   FPS_SHIPPED=0 S1B_SHIPPED=0 L5P_SHIPPED=0 repro/rebuild_all.sh
#                                                          also leaves out section 15 (P01, P02), the FPS overlay of the submitted kernel
#                                                          sub_v13tabrf (default 1 since its submission on 2026-11-07). FPS_SHIPPED=0 alone
#                                                          stops the driver at its guard: P03 builds on P01's ds_v13td
#
# The root is env CASMI_ROOT, else the current directory. Raw inputs, environments and the ms-pred checkout come first: see
# repro/fetch_inputs.md. Every step lists its script, interpreter, arguments, inputs, outputs and expected time; repro/STEPS.md is the
# same list as a table, written by repro/check_rebuild.py, which also checks this file without running it. The step runner is
# repro/lib_step.sh. It never overwrites: a step whose outputs all exist is skipped, a step with only some of them stops the driver, and
# so does a step whose earlier run did not finish, unless it can resume.
# Heavy steps take work/.stageb.lock and a MemAvailable check. All steps run one after the other: about 60 hours at the speeds of the
# deployed run (16 CPUs, 60 GB, one GPU), which ran many of them side by side.
#
# What this file replaces:
#   work/run_rebuild_v10.sh, v11, v13, run_rebuild_v13_cont.sh   sections 7 to 11, values unchanged
#   work/v10_decisions/enc, work/v13_decisions/genscore          the variables ENC and GENSCORE below, no waiting on a hand-written file
#   the waits in work/run_rebuild_v11.sh:15-16                   gone: they scheduled the 2026-10-27 submissions and carry no data
#   the v11 baseline before the v13 fit                          moved to E05 and E06 in two passes; the one-pass form was killed at 61 GB
#                                                                on 2026-10-27 and stood in front of the deployed fit (audit gap 26)
#   launch-time overrides of work/run_glacier_ft*.sh             written out below from work/glacier_ft*/args.yaml (audit gap 25)
#   work/pg_1101 absolute paths                                  repro/parent_rerank (audit gap 29)
#
# Not in this driver:
#   - Downloads, the ms-pred checkout and its patch: commands in repro/fetch_inputs.md, run by hand first.
#   - The three Python environments: repro/env/rebuild_env.sh, run by hand first.
#   - Uploads, kernel pushes and submissions: Kaggle calls, manual on purpose. kaggle/sub_v13tan, sub_v13tap, sub_v13tab, sub_v13tabr and
#     sub_v13tabra are source files. sub_v13tabra was the submitted best recipe from 2026-11-05 (public .473): the v13tb overlay, the rider
#     (b) deadlines of v13tabr and CASMI_GEN_PENALTY_SRC source 1 at .75 instead of 1.25; repro/manifests holds the md5 of every file it mounts.
#     sub_v13tabrf (FPS, overlay casmi26-v13td, section 15) and sub_v13tabrfs (S1b, overlay casmi26-v13te: the structdb prefetch daemon,
#     output-neutral, section 16) are submitted kernels too, both 2026-11-07; P01 and P03 build their overlays. sub_v13tabrfg (L5p, overlay
#     casmi26-v13tg: the COCONUT parent stratum on top of the TOPK 300 parent pool with CASMI_PARENT_ONTOP=1, section 17), submitted
#     2026-11-08, is the current best recipe (public .469); P05 builds its overlay.
#   - The evidence behind the decision values (post-processing grid, parent-score benchmark, blend read). No weight depends on it.
#
# A rebuild gives equivalent models, not identical bytes, in these places:
#   - PubChem Extras are replaced on the server, so a fresh download differs from the 2026-10-22 snapshot (repro/fetch_inputs.md).
#   - Stage 1, stage A, the v13 stage-B fit, the parent ranker and the parent re-rank model were fit without deterministic=true. Refits of
#     the parent re-rank model on the same machine and tables repeated its bytes in 2 of 3 runs; the third differed in one leaf value by
#     1.6e-15 relative (repro/_proof/driver/fit_proof.log, repro/_verify/driver). The others are unproven.
#   - structdb2 (S15 to S17): row order of 20 of its 23 files is a one-off draw (polars group_by without maintain_order varies between
#     calls), and which duplicate COCONUT row survives depends on the CPU: numpy picks its sort kernel by SIMD level, and the deployed table
#     was built with AVX-512 (105 survivors change on an AVX2-only CPU). Every row number into this table (db_idx) is valid only for the
#     published casmi26-structdb, so a rebuild must take that dataset rather than its own table (repro/build_structdb2.sh, structdb2.manifest.tsv).
#   - Encoder and GLACIER training ran on one GPU with fixed seeds; nothing here has shown that a second run repeats their bytes.
#   - The deployed FT2 is work/glacier_ft2/version_1 because an aborted attempt took version_0. A clean run writes version_0: see FT2_VERSION.
#   - work/pg_1101 scored 600 tasks, then resumed to 2,293 in another batch order. Step parent_gl scores all of them in one pass.
set -euo pipefail

ROOT=$(cd "${CASMI_ROOT:-$PWD}" && pwd)
cd "$ROOT"
export CASMI_ROOT=$ROOT
for v in $(compgen -e | grep -E '^(CASMI_|GEN_)' | grep -v '^CASMI_ROOT$' || true); do unset "$v"; done   # no setting leaks in from the calling shell
source repro/lib_step.sh
mkdir -p work "$LOGS"

# ---- Decisions: fixed values, formerly hand-written files or launch-time settings -------------------------------------------------
ENC=${ENC:-work/enc_v6c/model.pt}                   # was work/v10_decisions/enc
GENSCORE=${GENSCORE:-lgb}                           # was work/v13_decisions/genscore: lgb (work/gbpr.log) or simll
GLCKPT=${GLCKPT:-work/glacier_ft3_slim.ckpt}        # GLACIER checkpoint of every stage-B table and of the package
FT2_VERSION=${FT2_VERSION:-0}                       # version directory FT2 writes: 0 on a clean tree; the deployed run is version_1
U=${U:-0.5}                                         # post-processing of the package: generated-candidate hedge (package_v13t.sh)
AN=${AN:-3.0}                                       # analog-edit penalty in the package; kernels v13tan, tap, tab and tabr override it with 1.25,
                                                    # v13tabra (best recipe) with .75, both through CASMI_GEN_PENALTY_SRC in sub.py; the package keeps 3.0
C=${C:-0.5}                                         # penalty of the other generated sources
K=${K:-0.5}                                         # COCONUT boost
Q=${Q:-0.5}                                         # PubChem-only demotion
RUN_EVAL=${RUN_EVAL:-0}                             # 1 adds E01 to E06, which no deployed weight depends on
FPS_SHIPPED=${FPS_SHIPPED:-1}                       # 1 adds P01-P02 (FPS overlay ds_v13td, kernel sub_v13tabrf, submitted 2026-11-07 01:06:47 CET)
S1B_SHIPPED=${S1B_SHIPPED:-1}                       # 1 adds P03-P04 (S1b overlay ds_v13te, kernel sub_v13tabrfs, submitted 2026-11-07 15:07:29 CET);
                                                    # needs FPS_SHIPPED=1 (the guard below)
L5P_SHIPPED=${L5P_SHIPPED:-1}                       # 1 adds P05-P06 (L5p overlay ds_v13tg, kernel sub_v13tabrfg, submitted 2026-11-08 08:09:53 CET);
                                                    # needs S1B_SHIPPED=1 (the guard below)
REF_ROOT=${REF_ROOT:-}                              # tree holding the deployed files: the last step compares the rebuilt set with it
N_DUMP=${N_DUMP:-400}                               # queries per window table
N_FEAT=${N_FEAT:-0}                                 # queries per feature table, 0 = all
N_SB=${N_SB:-0}                                     # queries per v10 stage-B table, 0 = all
W_V10=${W_V10:-12}                                  # feature and v10 generator workers (output does not depend on it)
W_V11=${W_V11:-12}                                  # v11 generator workers
W_V13=${W_V13:-10}                                  # v13 generator workers (10 on 2026-10-27, work/v13_decisions/README.txt)
CHUNK=${CHUNK:-480}                                 # generator chunk of v11 and v13
GLACIER_MEM_FRAC_FT2=${GLACIER_MEM_FRAC_FT2:-0.45}  # GPU memory cap of FT2, set because feature jobs shared the GPU
GLACIER_MEM_FRAC_FT3=${GLACIER_MEM_FRAC_FT3:-0.85}  # GPU memory cap of FT3
case "$GENSCORE" in lgb | simll) ;; *) die "GENSCORE must be lgb or simll" ;; esac
if [ "$S1B_SHIPPED" = 1 ] && [ "$FPS_SHIPPED" != 1 ]; then die "S1B_SHIPPED=1 needs FPS_SHIPPED=1: ds_v13te (P03) is built from ds_v13td (P01)"; fi
if [ "$L5P_SHIPPED" = 1 ] && [ "$S1B_SHIPPED" != 1 ]; then die "L5P_SHIPPED=1 needs S1B_SHIPPED=1: ds_v13tg (P05) is built from ds_v13te (P03)"; fi
if [ ! -e work/glacier_ft2/version_0/best.ckpt ] && [ -e work/glacier_ft2/version_1/best.ckpt ]; then FT2_VERSION=1; fi   # the tree that holds the deployed FT2

# ---- Interpreters and code trees ---------------------------------------------------------------------------------------------------
PV=.venv/bin/python        # data prep, labels
PK=.venv_kg/bin/python     # stage 1, stage A, MACCS
PM=.venv_msp/bin/python    # encoder, features, generator, GLACIER, rankers, packaging
PMX=../../.venv_msp/bin/python   # the same, from ext/ms-pred
T_PREP=src        # data prep. Must stay src: its chem_utils keeps the parser that wrote the stored tables (audit gap 30)
T_V10=src_v10r    # frozen v10 code: encoder, features, stage 1, stage A, v10 generator
T_V11=src_v11     # GLACIER table writer of v11 and v13, trainer of the deployed stage-B fit
T_V12=src_v12     # generator of the v11 table
T_V13=src_v13     # v13 generator, parent ranker, two-pass stage-B trainer
T_PKG=src_v13t    # packaged code
T_RR=src_v13tp    # parent re-rank overlay
T_BL=src_v13tb    # blend overlay
FEATURE_MD5=e49881ae8db9fe3e81c1ed9f46a46853
GEN_V10_MD5=39c1c563c5b6c034c84765dfda981692
GEN_V11_MD5=ce40d84b3989379206f16e4c931f8a4a
GEN_V13_MD5=62c0008e867d758ac968365c57b49d70

# ---- Settings shared by the table builders (work/run_rebuild_v10.sh:16-18, v13.sh:19-20, 59, 63) --------------------------------------
ENV_BASE="TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CASMI_STRUCTDB=work/structdb2 CASMI_INSTR_POLICY=avg12 CASMI_CV_PREC_NOISE=1 CASMI_C1_MIRROR_THR=0 CASMI_COPY_EXCL=1 CASMI_FRAG_CFG=f1par CASMI_REFCOUNT_FULL=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1"
GEN_COMMON="GEN_VERSION=2 GEN_MODE=group GEN_PARENTS=5 GEN_MAXV=400 GEN_KEEP=100 GEN_ANALOG=1 GEN_EDIT2=1 GEN_PRESEL_DRE=1 GEN_DEDUP=1 GEN_DBEDIT=1"
GEN_V10="$GEN_COMMON GEN_DBPAR=40 GEN_DBPAR_EDIT=40 GEN_KEEP_DB=100"
GEN_V11="$GEN_COMMON GEN_DBPAR=80 GEN_DBPAR_EDIT=40 GEN_KEEP_DB=150 GEN_DBPAR_SCORE=simll"
GEN_DUMP="$GEN_V11 GEN_C3_HIDDEN=1"
GEN_V13="$GEN_COMMON GEN_DBPAR=80 GEN_KEEP_DB=150 GEN_C3_HIDDEN=1 GEN_DBPAR_SCORE=lgb GEN_DBPAR_EDIT=100 GEN_DBPAR_MODEL=work/parent_ranker_v13 GEN_DBPAR_POOL=400 GEN_DBPAR_K0=40"
if [ "$GENSCORE" = simll ]; then GEN_V13="$GEN_COMMON GEN_DBPAR=80 GEN_KEEP_DB=150 GEN_C3_HIDDEN=1 GEN_DBPAR_SCORE=simll GEN_DBPAR_EDIT=40"; fi
ENV_GL="$ENV_BASE PYTHONPATH=ext/dgl_stub:ext/ms-pred/src"
ENV_FT="PYTHONPATH=../dgl_stub:src TORCH_DISABLE_NATIVE_JIT=1"
B_ARGS="--topk 40 --drop tr_nspec --f32 --c3l_weight 0"

# ---- File groups, paths from the root -----------------------------------------------------------------------------------------------
TRAIN=data/comp/train.parquet
COCONUT=data/external/coconut/coconut_csv-10-2026.csv
PC=data/external/pubchem
DREAMS_CKPT=ext/weights/dreams/embedding_model.ckpt
SPEC="work/spec_mz.npy work/spec_int.npy work/spec_off.npy"
PEAKS="work/p128_mz.npy work/p128_int.npy work/p128_n.npy"
LIB="work/train_ds.parquet work/train_meta2.parquet work/train_struct_rep.parquet work/vocab.json $SPEC work/lib_frag.npz work/lib_nl.npz work/train_struct_fp_packed.npy work/train_struct_fp_db_packed.npy"
DB_BUILT="work/structdb2/mono.npy work/structdb2/ik14.npy work/structdb2/smiles.bin work/structdb2/smiles_off.npy work/structdb2/formula_vocab.txt work/structdb2/f_formula_id.npy work/structdb2/f_n_cid.npy work/structdb2/f_n_sid.npy work/structdb2/f_n_pmid.npy work/structdb2/f_n_syn.npy work/structdb2/f_n_patent.npy work/structdb2/f_in_pc.npy work/structdb2/f_in_coc.npy work/structdb2/f_np_likeness.npy work/structdb2/f_coc_annot.npy work/structdb2/f_n_org.npy work/structdb2/f_n_coll.npy work/structdb2/f_in_tr.npy work/structdb2/f_tr_nspec.npy work/structdb2/f_tr_nlib.npy work/structdb2/f_tr_e180.npy"
DB="$DB_BUILT work/structdb2/f_maccs.npy work/structdb2/f_npl.npy"
QUERIES=work/qC1s.parquet,work/qH0.parquet,work/qR_c1.parquet,work/qR_c2.parquet
QUERY_FILES="work/qC1s.parquet work/qH0.parquet work/qR_c1.parquet work/qR_c2.parquet"
WIN_FILES="work/win_v10_C1s.parquet work/win_v10_H_C1.parquet work/win_v10_H_C2.parquet work/win_v10_R_c1.parquet work/win_v10_R_c2.parquet"
WIN_FCFG="work/win_v10_C1s.fcfg.json work/win_v10_H_C1.fcfg.json work/win_v10_H_C2.fcfg.json work/win_v10_R_c1.fcfg.json work/win_v10_R_c2.fcfg.json"
FEATS=work/feat8_v10_C1s.parquet,work/feat8_v10_H_C1.parquet,work/feat8_v10_H_C2.parquet,work/feat8_v10_R_c1.parquet,work/feat8_v10_R_c2.parquet
FEAT_FILES="work/feat8_v10_C1s.parquet work/feat8_v10_H_C1.parquet work/feat8_v10_H_C2.parquet work/feat8_v10_R_c1.parquet work/feat8_v10_R_c2.parquet"
FEAT_FCFG="work/feat8_v10_C1s.fcfg.json work/feat8_v10_H_C1.fcfg.json work/feat8_v10_H_C2.fcfg.json work/feat8_v10_R_c1.fcfg.json work/feat8_v10_R_c2.fcfg.json"
STAGE1="work/stage1_v10/features.json work/stage1_v10/lgb_seed0.txt work/stage1_v10/lgb_seed1.txt work/stage1_v10/lgb_seed2.txt work/stage1_v10/folds/struct_fold.json work/stage1_v10/folds/lgb_fold0.txt work/stage1_v10/folds/lgb_fold1.txt work/stage1_v10/folds/lgb_fold2.txt work/stage1_v10/folds/lgb_fold3.txt work/stage1_v10/folds/lgb_fold4.txt"
RANKER_A="work/rankerA_v10/features.json work/rankerA_v10/lgb_seed0.txt work/rankerA_v10/lgb_seed1.txt work/rankerA_v10/lgb_seed2.txt work/rankerA_v10/lgb_seed3.txt work/rankerA_v10/lgb_seed4.txt"
PARENT_RANKER="work/parent_ranker_v13/features.json work/parent_ranker_v13/all.txt work/parent_ranker_v13/fold0.txt work/parent_ranker_v13/fold1.txt work/parent_ranker_v13/fold2.txt work/parent_ranker_v13/fold3.txt work/parent_ranker_v13/fold4.txt"
PARENT_OOF="work/parent_ranker_v13/oof.parquet work/parent_ranker_v13/oof_tasks.parquet work/parent_ranker_v13/oof_ranks.parquet"
RANKER_B="work/rankerB2_v13_noc3l/features.json work/rankerB2_v13_noc3l/lgb_seed0.txt work/rankerB2_v13_noc3l/lgb_seed1.txt work/rankerB2_v13_noc3l/lgb_seed2.txt"
GL11=work/glsb_v10.parquet,work/glsb_v11_new.parquet
GL13=work/glsb_v10.parquet,work/glsb_v11_new.parquet,work/glsb_v13_new.parquet
GL13_FILES="work/glsb_v10.parquet work/glsb_v11_new.parquet work/glsb_v13_new.parquet work/glsb_v10.parquet.meta.json work/glsb_v11_new.parquet.meta.json work/glsb_v13_new.parquet.meta.json"
GEN_IN="$LIB $DB $FEAT_FILES $FEAT_FCFG $QUERY_FILES work/oofA_v10.parquet $RANKER_A $ENC work/cv_prec_noise.npy work/dreams_lib.npy $DREAMS_CKPT"
GL_IN="$QUERY_FILES $GLCKPT $TRAIN work/train_ds.parquet work/train_meta2.parquet work/vocab.json $SPEC"
MODELS=kaggle/ds_models13_v13t
LOCALSUB=work/rebuild_localsub
PSRC="{\"0\": $C, \"1\": $AN, \"2\": $C, \"3\": $C}"

# Common arguments of the three fine-tune runs, copied from work/glacier_ft*/args.yaml. check_rebuild.py compares every value.
GL_ARGS="--gpu --seed 1 --batch-size 32 --min-epochs 1 --split-name split.tsv --dataset-labels labels.tsv --magma-folder magma_outputs --lr-decay-rate 0.9 --weight-decay 0 --inten-dropout 0.1 --frag-dropout 0.1 --hidden-size 256 --graphormer-layers 5 --graphormer-dropout 0.1 --embed-elem-group --add-hs --embed-adduct --embed-collision --embed-instrument --encode-forms --inten-decoder-layers 4 --inten-encoder-layers 3 --frag-encoder-layers 0 --frag-decoder-layers 4 --max-broken-bonds 6 --max-breakpoints 200 --multi-hop-max-dist 10 --num-edge-dis 10 --num-bins 150000 --enable-aux-loss --sk-tau 0.05 --linsat-tau 15 --inten-weight 1 --frag-weight 0.1 --warmup 500 --magma-warmup-steps 2500 --magma-decay-rate 0.9 --magma-decay-steps 2500 --inten-loss-fn cosine"
SD=ext/ms-pred/data/spec_datasets      # from the root
DD=data/spec_datasets                  # the same, from ext/ms-pred

section "0. Preflight"
step S00 preflight MIN=1 GB=1 \
  IN="$TRAIN data/comp/test.parquet data/comp/sample_submission.csv $COCONUT $PC/CID-Mass.gz $PC/CID-SMILES.gz $PC/CID-InChI-Key.gz $PC/CID-Parent.gz $PC/CID-SID.gz $PC/CID-PMID.gz $PC/CID-Patent.gz $PC/CID-Synonym-filtered.gz $DREAMS_CKPT ext/weights/glacier_msg/best.ckpt ext/dgl_stub/dgl/__init__.py ext/ms-pred/src/ms_pred/glacier/train_joint.py" \
  OUT="" \
  -- bash repro/preflight.sh

section "1. Train tables (src, .venv)"
step S01 eda_meta MIN=1 GB=4 \
  IN="$TRAIN" \
  OUT="work/train_meta.parquet" \
  -- $PV -I $T_PREP/eda_meta.py
step S02 prep_structures MIN=2 GB=4 \
  IN="work/train_meta.parquet" \
  OUT="work/train_structures.parquet" \
  -- $PV -I $T_PREP/prep_structures.py
step S03 prep_spectra MIN=2 GB=12 \
  IN="$TRAIN" \
  OUT="$SPEC" \
  -- $PV -I $T_PREP/prep_spectra.py
step S04 prep_meta2 MIN=1 GB=4 \
  IN="work/train_meta.parquet work/train_structures.parquet work/spec_off.npy" \
  OUT="work/train_meta2.parquet" \
  -- $PV -I $T_PREP/prep_meta2.py
step S05 make_splits MIN=1 GB=4 \
  IN="work/train_meta2.parquet $COCONUT" \
  OUT="work/splits.parquet" \
  -- $PV -I $T_PREP/make_splits.py
step S06 prep_train_fps MIN=1 GB=4 \
  IN="work/train_structures.parquet" \
  OUT="work/train_struct_fp_packed.npy work/train_struct_rep.parquet" \
  -- $PV -I $T_PREP/prep_train_fps.py
step S07 build_train_ds MIN=1 GB=8 \
  IN="work/train_meta2.parquet work/train_struct_rep.parquet work/splits.parquet $TRAIN" \
  OUT="work/train_ds.parquet work/vocab.json" \
  -- $PV -I $T_PREP/build_train_ds.py
step S08 build_peaks128 MIN=1 GB=22 \
  IN="work/train_ds.parquet $SPEC" \
  OUT="$PEAKS" \
  -- $PV -I $T_PREP/build_peaks128.py
step S09 make_queries MIN=1 GB=2 \
  IN="work/train_ds.parquet work/vocab.json" \
  OUT="work/queries_H.parquet work/queries_R.parquet" \
  -- $PV -I $T_PREP/make_queries.py
step S10 prep_query_subsets MIN=1 GB=1 \
  IN="work/queries_H.parquet work/queries_R.parquet" \
  OUT="$QUERY_FILES" \
  -- $PV -I repro/prep_query_subsets.py
step S11 build_libindex MIN=1 GB=5 \
  IN="work/train_ds.parquet $SPEC" \
  OUT="work/lib_frag.npz work/lib_nl.npz" \
  -- $PV -I $T_PREP/build_libindex.py
step S12 prep_cv_prec_noise MIN=1 GB=2 \
  IN="work/train_meta2.parquet work/train_ds.parquet" \
  OUT="work/cv_prec_noise.npy" \
  -- $PV -I $T_PREP/prep_cv_prec_noise.py

section "2. PubChem tables and the candidate database structdb2"
step S13 pubchem_filtered MIN=2 GB=35 \
  IN="$PC/CID-Mass.gz $PC/CID-SMILES.gz" \
  OUT="work/pubchem_filtered.parquet" \
  -- $PV -I repro/prep_pubchem_1_oldfilter.py --drop-charged --layout-chunks 16 work/pubchem_filtered.parquet
step S14 pubchem_filtered2 MIN=2 GB=35 \
  IN="$PC/CID-Mass.gz $PC/CID-SMILES.gz" \
  OUT="work/pubchem_filtered2.parquet" \
  -- $PV -I $T_PREP/prep_pubchem_1.py work/pubchem_filtered2.parquet
step S15 prep_pubchem_counts MIN=4 GB=12 \
  IN="$PC/CID-PMID.gz $PC/CID-SID.gz $PC/CID-Parent.gz $PC/CID-Synonym-filtered.gz $PC/CID-Patent.gz" \
  OUT="work/pc_n_pmid.parquet work/pc_n_sid.parquet work/pc_parent.parquet work/pc_n_syn.parquet work/pc_n_patent.parquet" \
  -- $PV -I $T_PREP/prep_pubchem_counts.py pmid sid parent syn patent
step S16 prep_pubchem_2 MIN=2 GB=34 \
  IN="work/pubchem_filtered2.parquet work/pc_n_pmid.parquet work/pc_n_sid.parquet work/pc_parent.parquet work/pc_n_syn.parquet work/pc_n_patent.parquet $PC/CID-InChI-Key.gz" \
  OUT="work/pc_ikmap2.parquet work/pubchem_ik14_2.parquet" \
  -- $PV -I $T_PREP/prep_pubchem_2.py work/pubchem_filtered2.parquet work/pc_ikmap2.parquet work/pubchem_ik14_2.parquet
step S17 build_structdb2 MIN=2 GB=33 \
  IN="work/pubchem_ik14_2.parquet $COCONUT work/train_meta2.parquet" \
  OUT="$DB_BUILT" \
  -- $PV -I $T_PREP/build_structdb2.py work/pubchem_ik14_2.parquet work/structdb2
step S18 precompute_maccs MIN=337 GB=10 RESUME=1 \
  IN="work/structdb2/smiles.bin work/structdb2/smiles_off.npy" \
  OUT="work/structdb2/f_maccs.npy" \
  -- $PK -I $T_PREP/precompute_maccs.py work/structdb2 4
step S19 precompute_npl MIN=55 GB=10 RESUME=1 \
  IN="work/structdb2/smiles.bin work/structdb2/smiles_off.npy" \
  OUT="work/structdb2/f_npl.npy" \
  -- $PM -I $T_PREP/precompute_npl.py work/structdb2 5

section "3. Hard negatives and encoder targets"
step S20 prep_hardneg2 MIN=7 GB=30 RESUME=1 \
  IN="work/pubchem_filtered.parquet work/train_struct_rep.parquet" \
  OUT="work/hn2_smiles.parquet work/hn2_fp_packed.npy" \
  -- env PY=$PV PROCS=16 bash repro/prep_hardneg2_all.sh
step S21 prep_hn2_cids MIN=1 GB=3 \
  IN="work/hn2_smiles.parquet" \
  OUT="work/hn2_cids.txt" \
  -- $PV -I repro/prep_hn2_cids.py
step S22 prep_hn2_cid_ik14 MIN=10 GB=4 \
  IN="work/hn2_cids.txt $PC/CID-InChI-Key.gz" \
  OUT="work/hn2_cid_ik14.tsv" \
  -- bash repro/prep_hn2_cid_ik14.sh
step S23 prep_hn_ik14 MIN=2 GB=8 \
  IN="work/hn2_smiles.parquet work/hn2_cid_ik14.tsv work/train_struct_rep.parquet" \
  OUT="work/hn2_ik14_hash.npy work/rep_ik14_hash.npy work/rep_mik14_hash.npy" \
  -- $PV -I repro/prep_hn_ik14.py
step S24 prep_db_target_fps MIN=5 GB=6 \
  IN="$DB work/train_struct_rep.parquet work/train_structures.parquet work/train_struct_fp_packed.npy" \
  OUT="work/train_struct_fp_db_packed.npy" \
  -- $PV -I $T_PREP/prep_db_target_fps.py --workers 6
step S25 prep_coc_hash MIN=2 GB=3 \
  IN="work/structdb2/f_in_coc.npy work/structdb2/ik14.npy" \
  OUT="work/coc_ik14_hash.npy" \
  -- $PK -I repro/prep_coc_hash.py --src $T_V10

section "4. DreaMS embeddings and the slim checkpoint"
step S26 embed_dreams MIN=8 GB=8 GPU=1 \
  IN="$DREAMS_CKPT work/train_ds.parquet work/train_meta2.parquet work/vocab.json $SPEC" \
  OUT="work/dreams_lib.npy" \
  -- env TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PM -I $T_PREP/embed_dreams.py
step S27 slim_dreams MIN=3 GB=4 \
  IN="$DREAMS_CKPT" \
  OUT="work/dreams_embedding_slim.pt" \
  -- $PM -I repro/slim_dreams.py --out_dir work

section "5. Encoder enc_v6c"
step S28 train_encoder MIN=85 GB=30 GPU=1 \
  IN="$PEAKS work/hn2_fp_packed.npy work/hn2_smiles.parquet work/hn2_ik14_hash.npy work/rep_ik14_hash.npy work/rep_mik14_hash.npy work/coc_ik14_hash.npy work/train_struct_fp_db_packed.npy work/train_struct_fp_packed.npy work/splits.parquet work/train_ds.parquet work/train_struct_rep.parquet work/vocab.json" \
  OUT="work/enc_v6c/model.pt" \
  -- env OMP_NUM_THREADS=4 TORCH_DISABLE_NATIVE_JIT=1 $PM -I $T_V10/train_encoder_v2.py --out work/enc_v6c --epochs 16 --hn 48 --hn_mask_ik --target_fps work/train_struct_fp_db_packed.npy --instr_dropout 0.3 --hn_exclude work/rep_ik14_hash.npy,work/rep_mik14_hash.npy,work/coc_ik14_hash.npy

section "6. GLACIER fine-tune: FT, FT2, FT3 (values from work/glacier_ft*/args.yaml)"
step S29 glacier_ds_ft MIN=3 GB=8 \
  IN="work/train_ds.parquet work/train_struct_rep.parquet work/vocab.json $SPEC" \
  OUT="$SD/casmi_ft/labels.tsv $SD/casmi_ft/spec_files.hdf5 $SD/casmi_ft/splits/split.tsv" \
  -- $PM -I $T_PREP/make_glacier_ds2.py --name casmi_ft
step S30 magma_ft MIN=264 GB=12 CWD=ext/ms-pred \
  IN="$SD/casmi_ft/labels.tsv $SD/casmi_ft/spec_files.hdf5" \
  OUT="$SD/casmi_ft/magma_outputs/magma_tree.hdf5" \
  -- env $ENV_FT $PMX src/ms_pred/magma/run_magma.py --spectra-dir $DD/casmi_ft/spec_files.hdf5 --output-dir $DD/casmi_ft/magma_outputs --spec-labels $DD/casmi_ft/labels.tsv --max-peaks 50 --ppm-diff 20 --workers 6
step S31 subformulae_ft MIN=3 GB=6 CWD=ext/ms-pred \
  IN="$SD/casmi_ft/labels.tsv $SD/casmi_ft/spec_files.hdf5" \
  OUT="$SD/casmi_ft/subformulae/no_subform.hdf5" \
  -- env $ENV_FT $PMX data_scripts/forms/01_assign_subformulae.py --data-dir $DD/casmi_ft --labels-file $DD/casmi_ft/labels.tsv --use-all --output-dir-name no_subform.hdf5 --num-workers 6
step S32 dag_intens_ft MIN=2 GB=6 CWD=ext/ms-pred \
  IN="$SD/casmi_ft/magma_outputs/magma_tree.hdf5 $SD/casmi_ft/subformulae/no_subform.hdf5" \
  OUT="$SD/casmi_ft/magma_outputs/magma_tree_with_inten.hdf5" \
  -- env $ENV_FT $PMX data_scripts/dag/add_dag_intens.py --pred-dag-path $DD/casmi_ft/magma_outputs/magma_tree.hdf5 --true-dag-path $DD/casmi_ft/subformulae/no_subform.hdf5 --out-dag-path $DD/casmi_ft/magma_outputs/magma_tree_with_inten.hdf5 --num-workers 6 --magma-output
step S33 glacier_ft MIN=87 GB=30 GPU=1 CWD=ext/ms-pred \
  IN="$SD/casmi_ft/labels.tsv $SD/casmi_ft/spec_files.hdf5 $SD/casmi_ft/splits/split.tsv $SD/casmi_ft/magma_outputs/magma_tree_with_inten.hdf5 ext/weights/glacier_msg/best.ckpt" \
  OUT="work/glacier_ft/version_0/best.ckpt" \
  -- env $ENV_FT $PMX src/ms_pred/glacier/train_joint.py $GL_ARGS --num-workers 8 --max-epochs 3 --dataset-name casmi_ft --learning-rate 0.0001 --save-dir ../../work/glacier_ft --init-checkpoint ../weights/glacier_msg/best.ckpt
step S34 glacier_ft2 MIN=102 GB=30 GPU=1 CWD=ext/ms-pred \
  IN="$SD/casmi_ft/labels.tsv $SD/casmi_ft/spec_files.hdf5 $SD/casmi_ft/splits/split.tsv $SD/casmi_ft/magma_outputs/magma_tree_with_inten.hdf5 work/glacier_ft/version_0/best.ckpt" \
  OUT="work/glacier_ft2/version_$FT2_VERSION/best.ckpt" \
  -- env $ENV_FT PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GLACIER_MEM_FRAC=$GLACIER_MEM_FRAC_FT2 $PMX src/ms_pred/glacier/train_joint.py $GL_ARGS --num-workers 4 --max-epochs 3 --dataset-name casmi_ft --learning-rate 5e-05 --save-dir ../../work/glacier_ft2 --init-checkpoint ../../work/glacier_ft/version_0/best.ckpt
step S35 glacier_ds_ft3 MIN=4 GB=10 \
  IN="work/train_ds.parquet work/train_struct_rep.parquet work/vocab.json $SPEC" \
  OUT="$SD/casmi_ft3/labels.tsv $SD/casmi_ft3/spec_files.hdf5 $SD/casmi_ft3/splits/split.tsv" \
  -- $PM -I $T_PREP/make_glacier_ds2.py --name casmi_ft3 --target 1000000
step S36 magma_ft3 MIN=203 GB=16 CWD=ext/ms-pred \
  IN="$SD/casmi_ft3/labels.tsv $SD/casmi_ft3/spec_files.hdf5" \
  OUT="$SD/casmi_ft3/magma_outputs/magma_tree.hdf5" \
  -- env $ENV_FT $PMX src/ms_pred/magma/run_magma.py --spectra-dir $DD/casmi_ft3/spec_files.hdf5 --output-dir $DD/casmi_ft3/magma_outputs --spec-labels $DD/casmi_ft3/labels.tsv --max-peaks 50 --ppm-diff 20 --workers 14
step S37 subformulae_ft3 MIN=23 GB=8 CWD=ext/ms-pred \
  IN="$SD/casmi_ft3/labels.tsv $SD/casmi_ft3/spec_files.hdf5" \
  OUT="$SD/casmi_ft3/subformulae/no_subform.hdf5" \
  -- env $ENV_FT $PMX data_scripts/forms/01_assign_subformulae.py --data-dir $DD/casmi_ft3 --labels-file $DD/casmi_ft3/labels.tsv --use-all --output-dir-name no_subform.hdf5 --num-workers 14
step S38 dag_intens_ft3 MIN=58 GB=8 CWD=ext/ms-pred \
  IN="$SD/casmi_ft3/magma_outputs/magma_tree.hdf5 $SD/casmi_ft3/subformulae/no_subform.hdf5" \
  OUT="$SD/casmi_ft3/magma_outputs/magma_tree_with_inten.hdf5" \
  -- env $ENV_FT $PMX data_scripts/dag/add_dag_intens.py --pred-dag-path $DD/casmi_ft3/magma_outputs/magma_tree.hdf5 --true-dag-path $DD/casmi_ft3/subformulae/no_subform.hdf5 --out-dag-path $DD/casmi_ft3/magma_outputs/magma_tree_with_inten.hdf5 --num-workers 14 --magma-output
step S39 glacier_ft3 MIN=146 GB=30 GPU=1 CWD=ext/ms-pred \
  IN="$SD/casmi_ft3/labels.tsv $SD/casmi_ft3/spec_files.hdf5 $SD/casmi_ft3/splits/split.tsv $SD/casmi_ft3/magma_outputs/magma_tree_with_inten.hdf5 work/glacier_ft2/version_$FT2_VERSION/best.ckpt" \
  OUT="work/glacier_ft3/version_0/best.ckpt" \
  -- env $ENV_FT PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GLACIER_MEM_FRAC=$GLACIER_MEM_FRAC_FT3 $PMX src/ms_pred/glacier/train_joint.py $GL_ARGS --num-workers 10 --max-epochs 3 --dataset-name casmi_ft3 --learning-rate 0.0001 --save-dir ../../work/glacier_ft3 --init-checkpoint ../../work/glacier_ft2/version_$FT2_VERSION/best.ckpt
step S40 glacier_slim MIN=1 GB=1 \
  IN="work/glacier_ft3/version_0/best.ckpt" \
  OUT="$GLCKPT" \
  -- $PM -I repro/glacier_slim.py work/glacier_ft3/version_0/best.ckpt $GLCKPT

section "7. Stage 1 (work/run_rebuild_v10.sh steps 1-2)"
step S41 code_v10 MIN=1 GB=2 \
  IN="$T_V10/featurize.py" \
  OUT="" \
  -- $PM -I -B repro/assert_code.py --tree $T_V10 --feature $FEATURE_MD5 --gen $GEN_V10_MD5
step S42 win_H_C2 MIN=2 GB=30 GPU=1 \
  IN="$LIB $DB work/cv_prec_noise.npy work/dreams_lib.npy $DREAMS_CKPT $ENC work/qH0.parquet" \
  OUT="work/win_v10_H_C2.parquet work/win_v10_H_C2.fcfg.json" \
  -- env $ENV_BASE $PM -I $T_V10/run_features.py --queries work/qH0.parquet --cond C2 --out work/win_v10_H_C2_unused.parquet --enc $ENC --limit $N_DUMP --sample_seed 0 --workers $W_V10 --chunk 100 --dreams --dump_windows work/win_v10_H_C2.parquet
step S43 win_H_C1 MIN=2 GB=30 GPU=1 \
  IN="$LIB $DB work/cv_prec_noise.npy work/dreams_lib.npy $DREAMS_CKPT $ENC work/qH0.parquet" \
  OUT="work/win_v10_H_C1.parquet work/win_v10_H_C1.fcfg.json" \
  -- env $ENV_BASE $PM -I $T_V10/run_features.py --queries work/qH0.parquet --cond C1 --out work/win_v10_H_C1_unused.parquet --enc $ENC --limit $N_DUMP --sample_seed 1 --workers $W_V10 --chunk 100 --dreams --dump_windows work/win_v10_H_C1.parquet
step S44 win_R_c2 MIN=2 GB=30 GPU=1 \
  IN="$LIB $DB work/cv_prec_noise.npy work/dreams_lib.npy $DREAMS_CKPT $ENC work/qR_c2.parquet" \
  OUT="work/win_v10_R_c2.parquet work/win_v10_R_c2.fcfg.json" \
  -- env $ENV_BASE $PM -I $T_V10/run_features.py --queries work/qR_c2.parquet --cond C2 --out work/win_v10_R_c2_unused.parquet --enc $ENC --limit $N_DUMP --sample_seed 2 --workers $W_V10 --chunk 100 --dreams --dump_windows work/win_v10_R_c2.parquet
step S45 win_R_c1 MIN=2 GB=30 GPU=1 \
  IN="$LIB $DB work/cv_prec_noise.npy work/dreams_lib.npy $DREAMS_CKPT $ENC work/qR_c1.parquet" \
  OUT="work/win_v10_R_c1.parquet work/win_v10_R_c1.fcfg.json" \
  -- env $ENV_BASE $PM -I $T_V10/run_features.py --queries work/qR_c1.parquet --cond C1 --out work/win_v10_R_c1_unused.parquet --enc $ENC --limit $N_DUMP --sample_seed 3 --workers $W_V10 --chunk 100 --dreams --dump_windows work/win_v10_R_c1.parquet
step S46 win_C1s MIN=2 GB=30 GPU=1 \
  IN="$LIB $DB work/cv_prec_noise.npy work/dreams_lib.npy $DREAMS_CKPT $ENC work/qC1s.parquet" \
  OUT="work/win_v10_C1s.parquet work/win_v10_C1s.fcfg.json" \
  -- env $ENV_BASE $PM -I $T_V10/run_features.py --queries work/qC1s.parquet --cond C1s --out work/win_v10_C1s_unused.parquet --enc $ENC --limit $N_DUMP --sample_seed 4 --workers $W_V10 --chunk 100 --dreams --dump_windows work/win_v10_C1s.parquet
step S47 train_stage1 MIN=7 GB=20 \
  IN="$WIN_FILES $WIN_FCFG" \
  OUT="$STAGE1" \
  -- env $ENV_BASE $PK -I $T_V10/train_stage1.py $WIN_FILES --out work/stage1_v10 --cv

section "8. Stage A (work/run_rebuild_v10.sh steps 3-5)"
step S48 feat_H_C2 MIN=8 GB=30 GPU=1 \
  IN="$LIB $DB work/cv_prec_noise.npy work/dreams_lib.npy $DREAMS_CKPT $ENC $STAGE1 work/qH0.parquet" \
  OUT="work/feat8_v10_H_C2.parquet work/feat8_v10_H_C2.fcfg.json" \
  -- env $ENV_BASE $PM -I $T_V10/run_features.py --queries work/qH0.parquet --cond C2 --out work/feat8_v10_H_C2.parquet --enc $ENC --limit $N_FEAT --workers $W_V10 --dreams --stage1 work/stage1_v10
step S49 feat_H_C1 MIN=9 GB=30 GPU=1 \
  IN="$LIB $DB work/cv_prec_noise.npy work/dreams_lib.npy $DREAMS_CKPT $ENC $STAGE1 work/qH0.parquet" \
  OUT="work/feat8_v10_H_C1.parquet work/feat8_v10_H_C1.fcfg.json" \
  -- env $ENV_BASE $PM -I $T_V10/run_features.py --queries work/qH0.parquet --cond C1 --out work/feat8_v10_H_C1.parquet --enc $ENC --limit $N_FEAT --workers $W_V10 --dreams --stage1 work/stage1_v10
step S50 feat_R_c2 MIN=18 GB=30 GPU=1 \
  IN="$LIB $DB work/cv_prec_noise.npy work/dreams_lib.npy $DREAMS_CKPT $ENC $STAGE1 work/qR_c2.parquet" \
  OUT="work/feat8_v10_R_c2.parquet work/feat8_v10_R_c2.fcfg.json" \
  -- env $ENV_BASE $PM -I $T_V10/run_features.py --queries work/qR_c2.parquet --cond C2 --out work/feat8_v10_R_c2.parquet --enc $ENC --limit $N_FEAT --workers $W_V10 --dreams --stage1 work/stage1_v10
step S51 feat_R_c1 MIN=18 GB=30 GPU=1 \
  IN="$LIB $DB work/cv_prec_noise.npy work/dreams_lib.npy $DREAMS_CKPT $ENC $STAGE1 work/qR_c1.parquet" \
  OUT="work/feat8_v10_R_c1.parquet work/feat8_v10_R_c1.fcfg.json" \
  -- env $ENV_BASE $PM -I $T_V10/run_features.py --queries work/qR_c1.parquet --cond C1 --out work/feat8_v10_R_c1.parquet --enc $ENC --limit $N_FEAT --workers $W_V10 --dreams --stage1 work/stage1_v10
step S52 feat_C1s MIN=14 GB=30 GPU=1 \
  IN="$LIB $DB work/cv_prec_noise.npy work/dreams_lib.npy $DREAMS_CKPT $ENC $STAGE1 work/qC1s.parquet" \
  OUT="work/feat8_v10_C1s.parquet work/feat8_v10_C1s.fcfg.json" \
  -- env $ENV_BASE $PM -I $T_V10/run_features.py --queries work/qC1s.parquet --cond C1s --out work/feat8_v10_C1s.parquet --enc $ENC --limit $N_FEAT --workers $W_V10 --dreams --stage1 work/stage1_v10
step S53 fix_labels MIN=19 GB=16 RESUME=1 \
  IN="$FEAT_FILES work/structdb2/formula_vocab.txt work/train_struct_rep.parquet work/train_ds.parquet work/train_meta2.parquet" \
  OUT="work/feat8_v10_C1s_orig.parquet work/feat8_v10_H_C1_orig.parquet work/feat8_v10_H_C2_orig.parquet work/feat8_v10_R_c1_orig.parquet work/feat8_v10_R_c2_orig.parquet" \
  -- env $ENV_BASE $PV -I $T_V10/fix_labels.py --metric_excl work/feat8_v10_H_C2.parquet work/feat8_v10_H_C1.parquet work/feat8_v10_R_c2.parquet work/feat8_v10_R_c1.parquet work/feat8_v10_C1s.parquet
step S54 stage_a MIN=16 GB=30 \
  IN="$FEAT_FILES $FEAT_FCFG work/feat8_v10_C1s_orig.parquet work/feat8_v10_H_C1_orig.parquet work/feat8_v10_H_C2_orig.parquet work/feat8_v10_R_c1_orig.parquet work/feat8_v10_R_c2_orig.parquet work/queries_H.parquet work/queries_R.parquet" \
  OUT="work/oofA_v10.parquet $RANKER_A" \
  -- env $ENV_BASE $PK -I $T_V10/cv_ranker.py --feats $FEATS --qw --drop tr_e180,tr_nspec --rounds 1600 --lgb_params '{"num_leaves":127,"min_child_samples":800}' --oof_out work/oofA_v10.parquet --save_models work/rankerA_v10

section "9. Generator tables v10 and v11 with their GLACIER features"
step S55 sb_v10 MIN=403 GB=30 GPU=1 \
  IN="$GEN_IN" \
  OUT="work/sb_v10.parquet work/sb_v10.gencfg.json work/sb_v10.fcfg.json" \
  -- env $ENV_BASE $GEN_V10 $PM -I $T_V10/gen_stageB_data.py --feats $FEATS --oof work/oofA_v10.parquet --queries $QUERIES --out work/sb_v10.parquet --enc $ENC --dreams --c3s --topk 60 --rankerA work/rankerA_v10 --sample $N_SB --workers $W_V10
step S56 glsb_v10 MIN=181 GB=20 GPU=1 RESUME=1 \
  IN="work/sb_v10.parquet $GL_IN" \
  OUT="work/glsb_v10.parquet work/glsb_v10.parquet.meta.json" \
  -- env $ENV_GL $PM $T_V10/run_glacier_sb.py --sb work/sb_v10.parquet --queries $QUERIES --out work/glsb_v10.parquet --ckpt $GLCKPT --adduct_mode all --workers 8
step S57 code_v11 MIN=1 GB=2 \
  IN="$T_V12/featurize.py" \
  OUT="" \
  -- $PM -I -B repro/assert_code.py --tree $T_V12 --feature $FEATURE_MD5 --gen $GEN_V11_MD5
step S58 sb_v11 MIN=525 GB=30 GPU=1 \
  IN="$GEN_IN" \
  OUT="work/sb_v11.parquet work/sb_v11.gencfg.json work/sb_v11.fcfg.json" \
  -- env $ENV_BASE $GEN_V11 $PM -I $T_V12/gen_stageB_data.py --feats $FEATS --oof work/oofA_v10.parquet --queries $QUERIES --out work/sb_v11.parquet --enc $ENC --dreams --c3s --c3l --topk 60 --rankerA work/rankerA_v10 --workers $W_V11 --chunk $CHUNK
step S59 glsb_v11 MIN=65 GB=20 GPU=1 RESUME=1 \
  IN="work/sb_v11.parquet work/glsb_v10.parquet $GL_IN" \
  OUT="work/glsb_v11_new.parquet work/glsb_v11_new.parquet.meta.json" \
  -- env $ENV_GL $PM $T_V11/run_glacier_sb.py --sb work/sb_v11.parquet --queries $QUERIES --out work/glsb_v11_new.parquet --ckpt $GLCKPT --adduct_mode all --workers 8 --existing work/glsb_v10.parquet

section "10. Parent ranker (work/run_pr_dump_v11.sh, then SOLUTION.md section 7 step 2)"
step S60 code_v13 MIN=1 GB=2 \
  IN="$T_V13/featurize.py" \
  OUT="" \
  -- $PM -I -B repro/assert_code.py --tree $T_V13 --feature $FEATURE_MD5 --gen $GEN_V13_MD5
step S61 parent_dump MIN=63 GB=30 GPU=1 MKDIR=work/parent_ranker_v13 \
  IN="$GEN_IN" \
  OUT="work/parent_ranker_v13/dump_v11.parquet work/parent_ranker_v13/dump_v11.json work/parent_ranker_v13/gen_dump_v11_diag.parquet" \
  -- env $ENV_BASE OMP_NUM_THREADS=1 $GEN_DUMP $PM -I $T_V13/gen_stageB_data.py --feats $FEATS --oof work/oofA_v10.parquet --queries $QUERIES --enc $ENC --dreams --c3s --c3l --topk 60 --rankerA work/rankerA_v10 --workers 12 --chunk $CHUNK --only_variants C3S,C3L --diag_only --dump_parents work/parent_ranker_v13/dump_v11.parquet --dump_pool_only --out work/parent_ranker_v13/gen_dump_v11.parquet
step S62 parent_label MIN=230 GB=24 \
  IN="work/parent_ranker_v13/dump_v11.parquet $DB work/train_ds.parquet work/train_meta2.parquet work/train_struct_rep.parquet work/train_struct_fp_packed.npy" \
  OUT="work/parent_ranker_v13/dump_v11_labels.parquet work/parent_ranker_v13/dump_v11_labels_tasks.parquet work/parent_ranker_v13/dump_v11_labels.json" \
  -- env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CASMI_STRUCTDB=work/structdb2 $PM -I $T_V13/parent_ranker_label.py --dump work/parent_ranker_v13/dump_v11.parquet --workers 6 --full_check 50
step S63 parent_train MIN=15 GB=30 \
  IN="work/parent_ranker_v13/dump_v11.parquet work/parent_ranker_v13/dump_v11.json work/parent_ranker_v13/dump_v11_labels.parquet work/parent_ranker_v13/dump_v11_labels_tasks.parquet" \
  OUT="$PARENT_RANKER $PARENT_OOF" \
  -- env OMP_NUM_THREADS=8 $PM -I $T_V13/parent_ranker_train.py --dump work/parent_ranker_v13/dump_v11.parquet --out work/parent_ranker_v13 --threads 8

section "11. Generator table v13, its GLACIER features and the deployed stage-B fit (continuation of 2026-10-27, work/run_rebuild_v13_cont.sh:11)"
step S64 sb_v13 MIN=407 GB=30 GPU=1 \
  IN="$GEN_IN $PARENT_RANKER" \
  OUT="work/sb_v13.parquet work/sb_v13.gencfg.json work/sb_v13.fcfg.json" \
  -- env $ENV_BASE $GEN_V13 $PM -I $T_V13/gen_stageB_data.py --feats $FEATS --oof work/oofA_v10.parquet --queries $QUERIES --out work/sb_v13.parquet --enc $ENC --dreams --c3s --c3l --topk 60 --rankerA work/rankerA_v10 --workers $W_V13 --chunk $CHUNK
step S65 glsb_v13 MIN=37 GB=20 GPU=1 RESUME=1 \
  IN="work/sb_v13.parquet work/glsb_v10.parquet work/glsb_v11_new.parquet $GL_IN" \
  OUT="work/glsb_v13_new.parquet work/glsb_v13_new.parquet.meta.json" \
  -- env $ENV_GL $PM $T_V11/run_glacier_sb.py --sb work/sb_v13.parquet --queries $QUERIES --out work/glsb_v13_new.parquet --ckpt $GLCKPT --adduct_mode all --workers 8 --existing $GL11
step S66 stage_b MIN=9 GB=39 \
  IN="work/sb_v13.parquet work/sb_v13.gencfg.json work/sb_v13.fcfg.json $GL13_FILES work/queries_H.parquet work/queries_R.parquet" \
  OUT="$RANKER_B" \
  -- env OMP_WAIT_POLICY=PASSIVE $PM -I $T_V11/train_stageB2.py --sb work/sb_v13.parquet --gl $GL13 $B_ARGS --out work/rankerB2_v13_noc3l

section "12. Stage-B blend families (work/sweep_1031/run_finals.sh): the deployed recipe plus one change, deterministic"
step S67 blend_c63m MIN=9 GB=39 \
  IN="work/sb_v13.parquet work/sb_v13.gencfg.json work/sb_v13.fcfg.json $GL13_FILES work/queries_H.parquet work/queries_R.parquet" \
  OUT="work/sb_final/c63m/features.json work/sb_final/c63m/lgb_seed0.txt work/sb_final/c63m/lgb_seed1.txt work/sb_final/c63m/lgb_seed2.txt" \
  -- env OMP_WAIT_POLICY=PASSIVE $PM -I $T_V13/train_stageB2_2p.py --sb work/sb_v13.parquet --gl $GL13 --topk 40 --f32 --c3l_weight 0 --drop tr_nspec --lgb_params '{"num_leaves":63,"min_child_samples":150,"deterministic":true,"force_row_wise":true}' --out work/sb_final/c63m
step S68 blend_r800l MIN=11 GB=39 \
  IN="work/sb_v13.parquet work/sb_v13.gencfg.json work/sb_v13.fcfg.json $GL13_FILES work/queries_H.parquet work/queries_R.parquet" \
  OUT="work/sb_final/r800l/features.json work/sb_final/r800l/lgb_seed0.txt work/sb_final/r800l/lgb_seed1.txt work/sb_final/r800l/lgb_seed2.txt" \
  -- env OMP_WAIT_POLICY=PASSIVE $PM -I $T_V13/train_stageB2_2p.py --sb work/sb_v13.parquet --gl $GL13 --topk 40 --f32 --c3l_weight 0 --drop tr_nspec --lgb_params '{"learning_rate":0.025,"deterministic":true,"force_row_wise":true}' --rounds 800 --out work/sb_final/r800l
step S69 blend_sig2 MIN=9 GB=39 \
  IN="work/sb_v13.parquet work/sb_v13.gencfg.json work/sb_v13.fcfg.json $GL13_FILES work/queries_H.parquet work/queries_R.parquet" \
  OUT="work/sb_final/sig2/features.json work/sb_final/sig2/lgb_seed0.txt work/sb_final/sig2/lgb_seed1.txt work/sb_final/sig2/lgb_seed2.txt" \
  -- env OMP_WAIT_POLICY=PASSIVE $PM -I $T_V13/train_stageB2_2p.py --sb work/sb_v13.parquet --gl $GL13 --topk 40 --f32 --c3l_weight 0 --drop tr_nspec --lgb_params '{"sigmoid":2.0,"deterministic":true,"force_row_wise":true}' --out work/sb_final/sig2

section "13. Parent re-rank model (work/pg_1101/run2.sh and after2.sh; the features need the GPU)"
step S70 parent_gl MIN=35 GB=14 GPU=1 RESUME=1 RETRY=40 \
  IN="$PARENT_OOF work/parent_ranker_v13/dump_v11.parquet $DB work/train_ds.parquet work/vocab.json $TRAIN $SPEC work/train_meta2.parquet work/queries_H.parquet work/queries_R.parquet $GLCKPT" \
  OUT="work/pg_1101/all_rows.parquet work/pg_1101/feats.parquet" \
  -- env PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 $PM -I repro/parent_rerank/parent_gl.py 2293 300
step S71 parent_fit MIN=9 GB=2 \
  IN="work/pg_1101/all_rows.parquet work/pg_1101/feats.parquet $T_RR/parent_rerank.py" \
  OUT="work/pg_1101/model/lgb.txt work/pg_1101/model/features.json" \
  -- $PM -I repro/parent_rerank/fit.py

section "14. Packaging (the Kaggle dataset folders, without any upload)"
step S72 ds_structdb2 MIN=1 GB=1 \
  IN="$DB" \
  OUT="kaggle/ds_structdb2/dataset-metadata.json" \
  -- bash repro/assemble_datasets.sh structdb2
step S73 ds_lib10 MIN=1 GB=2 \
  IN="$LIB" \
  OUT="kaggle/ds_lib10/spec_mz.npy kaggle/ds_lib10/spec_int.npy kaggle/ds_lib10/spec_off.npy kaggle/ds_lib10/train_ds.parquet kaggle/ds_lib10/train_meta2.parquet kaggle/ds_lib10/lib_frag.npz kaggle/ds_lib10/lib_nl.npz kaggle/ds_lib10/train_struct_fp_packed.npy kaggle/ds_lib10/train_struct_fp_db_packed.npy kaggle/ds_lib10/vocab.json" \
  -- $PM -I $T_PKG/package_kaggle.py --what lib10
step S74 ds_dreams MIN=1 GB=1 \
  IN="work/dreams_lib.npy" \
  OUT="kaggle/ds_dreams/dreams_lib.npy kaggle/ds_dreams/dataset-metadata.json" \
  -- bash repro/assemble_datasets.sh dreams
step S75 ds_wheels MIN=3 GB=2 \
  IN="repro/assemble_datasets.sh" \
  OUT="kaggle/ds_wheels/dataset-metadata.json" \
  -- bash repro/assemble_datasets.sh wheels
step S76 code_pkg MIN=1 GB=2 \
  IN="$T_PKG/featurize.py work/rankerB2_v13_noc3l/features.json" \
  OUT="" \
  -- $PM -I -B repro/assert_code.py --tree $T_PKG --feature $FEATURE_MD5 --gen $GEN_V13_MD5 --stageb work/rankerB2_v13_noc3l/features.json
step S77 ds_models13t MIN=1 GB=2 \
  IN="$ENC $RANKER_A $RANKER_B $PARENT_RANKER $STAGE1 $GLCKPT work/dreams_embedding_slim.pt work/train_struct_rep.parquet work/vocab.json ext/ms-pred/LICENSE ext/ms-pred/src/ms_pred/__init__.py ext/dgl_stub/dgl/__init__.py" \
  OUT="$MODELS/enc/model.pt $MODELS/ranker/features.json $MODELS/ranker_b/features.json $MODELS/stage1/features.json $MODELS/parent_ranker/all.txt $MODELS/glacier/best.ckpt $MODELS/glacier/mode.txt $MODELS/dreams/embedding_model.pt $MODELS/dreams/ATTRIBUTION.txt $MODELS/code/kaggle_infer.py $MODELS/train_struct_rep.parquet $MODELS/vocab.json" \
  -- $PM -I $T_PKG/package_kaggle.py --src $T_PKG --what models --enc $ENC --ranker work/rankerA_v10 --ranker_b work/rankerB2_v13_noc3l --glacier $GLCKPT --glacier_mode all --models_dir $MODELS --dreams_ckpt work/dreams_embedding_slim.pt --stage1 work/stage1_v10 --gen_penalty_sd $U --gen_penalty_src "$PSRC" --coc_boost $K --pc_demote $Q --parent_ranker work/parent_ranker_v13
step S78 ds_meta MIN=1 GB=1 \
  IN="kaggle/ds_lib10/spec_mz.npy $MODELS/enc/model.pt" \
  OUT="kaggle/ds_lib10/dataset-metadata.json $MODELS/dataset-metadata.json" \
  -- bash repro/assemble_datasets.sh meta
step S79 ds_parentrr MIN=1 GB=1 \
  IN="$T_RR/kaggle_infer.py $T_RR/parent_rerank.py work/pg_1101/model/lgb.txt work/pg_1101/model/features.json" \
  OUT="kaggle/ds_parentrr/kaggle_infer.py kaggle/ds_parentrr/parent_rerank.py kaggle/ds_parentrr/lgb.txt kaggle/ds_parentrr/features.json kaggle/ds_parentrr/dataset-metadata.json" \
  -- bash repro/assemble_datasets.sh parentrr
step S80 ds_v13tb MIN=1 GB=1 \
  IN="$T_BL/kaggle_infer.py $T_BL/parent_rerank.py work/pg_1101/model/lgb.txt work/pg_1101/model/features.json work/sb_final/c63m/lgb_seed0.txt work/sb_final/r800l/lgb_seed0.txt work/sb_final/sig2/lgb_seed0.txt" \
  OUT="kaggle/ds_v13tb/kaggle_infer.py kaggle/ds_v13tb/parent_rerank.py kaggle/ds_v13tb/lgb.txt kaggle/ds_v13tb/features.json kaggle/ds_v13tb/blend/c63m/features.json kaggle/ds_v13tb/blend/r800l/features.json kaggle/ds_v13tb/blend/sig2/features.json kaggle/ds_v13tb/dataset-metadata.json" \
  -- bash repro/assemble_datasets.sh v13tb
step S81 test_package MIN=14 GB=30 GPU=1 \
  IN="$MODELS/code/kaggle_infer.py kaggle/ds_lib10/spec_mz.npy kaggle/ds_dreams/dreams_lib.npy $DB data/comp/test.parquet data/comp/sample_submission.csv" \
  OUT="$LOCALSUB/submission_v13t.csv $LOCALSUB/submission_v13t.gate" \
  -- bash repro/test_package.sh full
step S82 test_overlay MIN=6 GB=30 GPU=1 \
  IN="$MODELS/code/kaggle_infer.py kaggle/ds_v13tb/kaggle_infer.py kaggle/ds_v13tb/lgb.txt kaggle/ds_lib10/spec_mz.npy kaggle/ds_dreams/dreams_lib.npy $DB data/comp/test.parquet data/comp/sample_submission.csv" \
  OUT="$LOCALSUB/submission_v13tab_smoke.csv $LOCALSUB/submission_v13tab_smoke.gate" \
  -- bash repro/test_package.sh overlay
step S83 compare_deployed MIN=3 GB=1 \
  IN="kaggle/sub_v13tan/sub.py kaggle/sub_v13tan/kernel-metadata.json kaggle/sub_v13tap/sub.py kaggle/sub_v13tap/kernel-metadata.json kaggle/sub_v13tab/sub.py kaggle/sub_v13tab/kernel-metadata.json kaggle/sub_v13tabr/sub.py kaggle/sub_v13tabr/kernel-metadata.json kaggle/sub_v13tabra/sub.py kaggle/sub_v13tabra/kernel-metadata.json" \
  OUT="" \
  -- bash repro/assemble_datasets.sh compare "$REF_ROOT"
# Added 2026-11-06: the local gate of the submitted best recipe v13tabra, in the kernel layout with sub_v13tabra's own settings
# (v13tb overlay, blend, parent re-rank, deadlines 4.0 / 5.5 / 6.25 h, per-source penalties {0: .5, 1: .75, 2: .5, 3: .5}), 16 molecules.
# The Kaggle commit of 2026-11-05 printed the same gate lines (work/kout/v13tabra_v1, work/submit_guarded_v13tabra.log).
step S84 test_tabra MIN=6 GB=30 GPU=1 \
  IN="$MODELS/code/kaggle_infer.py kaggle/ds_v13tb/kaggle_infer.py kaggle/ds_v13tb/lgb.txt kaggle/ds_lib10/spec_mz.npy kaggle/ds_dreams/dreams_lib.npy $DB data/comp/test.parquet data/comp/sample_submission.csv kaggle/sub_v13tabra/sub.py" \
  OUT="$LOCALSUB/submission_v13tabra_smoke.csv $LOCALSUB/submission_v13tabra_smoke.gate" \
  -- bash repro/test_package.sh kernel sub_v13tabra

# ---- 15. FPS overlay (kernel sub_v13tabrf, dataset casmi26-v13td), submitted 2026-11-07 01:06:47 CET -------------------------------------
# PR-2 stamp docs/RESULTS.md 2026-11-05 03:46:32 CET; board read 2026-11-06 19:33:29 (R = .2522, band >= .193: to the shipping gate);
# shipping gate (i)-(iii) PASS 2026-11-06 22:02:22 (work/fpsship_1106), (iv) local smoke PASS 2026-11-07 00:43:09. Activated 2026-11-07
# (docs/REPRO_1101.md, "FPS (kernel v13tabrf)").
if [ "$FPS_SHIPPED" = 1 ]; then
  section "15. FPS overlay ds_v13td and the sub_v13tabrf kernel gate (FPS_SHIPPED=1, the default since sub_v13tabrf was submitted)"
  step P01 ds_v13td MIN=1 GB=1 \
    IN="$T_BL/kaggle_infer.py $T_BL/parent_rerank.py repro/overlays/v13td_fps.patch work/pg_1101/model/lgb.txt work/pg_1101/model/features.json work/sb_final/c63m/lgb_seed0.txt work/sb_final/r800l/lgb_seed0.txt work/sb_final/sig2/lgb_seed0.txt" \
    OUT="kaggle/ds_v13td/kaggle_infer.py kaggle/ds_v13td/parent_rerank.py kaggle/ds_v13td/lgb.txt kaggle/ds_v13td/features.json kaggle/ds_v13td/blend/c63m/features.json kaggle/ds_v13td/blend/r800l/features.json kaggle/ds_v13td/blend/sig2/features.json kaggle/ds_v13td/dataset-metadata.json" \
    -- bash repro/assemble_datasets.sh v13td
  step P02 test_fps MIN=7 GB=30 GPU=1 \
    IN="$MODELS/code/kaggle_infer.py kaggle/ds_v13td/kaggle_infer.py kaggle/ds_v13td/lgb.txt kaggle/ds_lib10/spec_mz.npy kaggle/ds_lib10/train_struct_fp_packed.npy kaggle/ds_dreams/dreams_lib.npy $DB data/comp/test.parquet data/comp/sample_submission.csv kaggle/sub_v13tabrf/sub.py" \
    OUT="$LOCALSUB/submission_v13tabrf_smoke.csv $LOCALSUB/submission_v13tabrf_smoke.gate" \
    -- bash repro/test_package.sh kernel sub_v13tabrf
fi

# ---- 16. S1b overlay (kernel sub_v13tabrfs, dataset casmi26-v13te), submitted 2026-11-07 15:07:29 CET ------------------------------------
# docs/RESULTS.md: S1 build 2026-11-07 01:00:12 CET, robustness fold F2-F6 + review fix 09:29:46 (kaggle_infer.py 25574f0c), S1b read-size
# fix stamped 12:28:54 (prefetchd.py d2ce4131); KT-S1b' PASS 12:50:31, KT-S1a' PASS 13:30:06 (S1B_PASS 7/7); KT-S1c' PASS 15:05:16 (sub.py
# 724f419a, its runtime clauses met in a fast session); KT-S1d public .473, the same as v13tabrf. Output-neutral by construction, so P04 also
# requires its submission byte-identical to P02's. Activated 2026-11-07 (docs/REPRO_1101.md, "S1b (kernel sub_v13tabrfs)").
# GB of P04 is an estimate: P02 plus the daemon.
if [ "$S1B_SHIPPED" = 1 ]; then
  section "16. S1b overlay ds_v13te and the sub_v13tabrfs kernel gate (S1B_SHIPPED=1, the default since sub_v13tabrfs was submitted)"
  step P03 ds_v13te MIN=1 GB=1 \
    IN="kaggle/ds_v13td/kaggle_infer.py kaggle/ds_v13td/parent_rerank.py kaggle/ds_v13td/lgb.txt kaggle/ds_v13td/features.json kaggle/ds_v13td/blend/c63m/features.json kaggle/ds_v13td/blend/r800l/features.json kaggle/ds_v13td/blend/sig2/features.json repro/overlays/v13te_s1b.patch repro/overlays/v13te_prefetchd.py" \
    OUT="kaggle/ds_v13te/kaggle_infer.py kaggle/ds_v13te/prefetchd.py kaggle/ds_v13te/parent_rerank.py kaggle/ds_v13te/lgb.txt kaggle/ds_v13te/features.json kaggle/ds_v13te/blend/c63m/features.json kaggle/ds_v13te/blend/r800l/features.json kaggle/ds_v13te/blend/sig2/features.json kaggle/ds_v13te/dataset-metadata.json" \
    -- bash repro/assemble_datasets.sh v13te
  step P04 test_s1b MIN=7 GB=32 GPU=1 \
    IN="$MODELS/code/kaggle_infer.py kaggle/ds_v13te/kaggle_infer.py kaggle/ds_v13te/prefetchd.py kaggle/ds_v13te/lgb.txt kaggle/ds_lib10/spec_mz.npy kaggle/ds_lib10/train_struct_fp_packed.npy kaggle/ds_dreams/dreams_lib.npy $DB data/comp/test.parquet data/comp/sample_submission.csv kaggle/sub_v13tabrfs/sub.py $LOCALSUB/submission_v13tabrf_smoke.csv" \
    OUT="$LOCALSUB/submission_v13tabrfs_smoke.csv $LOCALSUB/submission_v13tabrfs_smoke.gate" \
    -- bash repro/test_package.sh kernel sub_v13tabrfs sub_v13tabrf
fi

# ---- 17. L5p overlay (kernel sub_v13tabrfg, dataset casmi26-v13tg), submitted 2026-11-08 08:09:53 CET ------------------------------------
# docs/RESULTS.md: L5p STAMPED 2026-11-07 12:51:55 CET (work/l5p/STAMP_L5P.md md5 05af2dad); harness amendment GL-FIX 2026-11-08 00:16:14;
# read L5P_PASS 04:31:42, independently VERIFIED 05:33:22 (with amendments R1 / R2); Kaggle smoke L5P_SMOKE_PASS 14/14 05:50:28; R-COMMIT PASS
# under R2 08:07:42 (sub.py 05e1e06b); real attempt public .469, hidden window (4.178, 4.261] h, stamp 7.5 PASS 12:30:57. L5p changes the
# output (the COCONUT parent stratum on top of TOPK 300), so P06 has no byte reference: its gate adds the ONTOP exit line of parent_rerank.py
# (L5p kernel gate K2 with its F4 clause). Activated 2026-11-08 (docs/REPRO_1101.md, "L5p (kernel sub_v13tabrfg)"). MIN and GB of P06 are
# P04's (the local L5p smoke S1g peaked at 10.3 GiB of cgroup memory, its flag-off twin S0g at 9.7 GiB).
if [ "$L5P_SHIPPED" = 1 ]; then
  section "17. L5p overlay ds_v13tg and the sub_v13tabrfg kernel gate (L5P_SHIPPED=1, the default since sub_v13tabrfg was submitted)"
  step P05 ds_v13tg MIN=1 GB=1 \
    IN="kaggle/ds_v13te/kaggle_infer.py kaggle/ds_v13te/prefetchd.py kaggle/ds_v13te/parent_rerank.py kaggle/ds_v13te/lgb.txt kaggle/ds_v13te/features.json kaggle/ds_v13te/blend/c63m/features.json kaggle/ds_v13te/blend/r800l/features.json kaggle/ds_v13te/blend/sig2/features.json repro/overlays/v13tg_l5p.patch" \
    OUT="kaggle/ds_v13tg/kaggle_infer.py kaggle/ds_v13tg/prefetchd.py kaggle/ds_v13tg/parent_rerank.py kaggle/ds_v13tg/lgb.txt kaggle/ds_v13tg/features.json kaggle/ds_v13tg/blend/c63m/features.json kaggle/ds_v13tg/blend/r800l/features.json kaggle/ds_v13tg/blend/sig2/features.json kaggle/ds_v13tg/dataset-metadata.json" \
    -- bash repro/assemble_datasets.sh v13tg
  step P06 test_l5p MIN=7 GB=32 GPU=1 \
    IN="$MODELS/code/kaggle_infer.py kaggle/ds_v13tg/kaggle_infer.py kaggle/ds_v13tg/prefetchd.py kaggle/ds_v13tg/parent_rerank.py kaggle/ds_v13tg/lgb.txt kaggle/ds_lib10/spec_mz.npy kaggle/ds_lib10/train_struct_fp_packed.npy kaggle/ds_dreams/dreams_lib.npy $DB data/comp/test.parquet data/comp/sample_submission.csv kaggle/sub_v13tabrfg/sub.py" \
    OUT="$LOCALSUB/submission_v13tabrfg_smoke.csv $LOCALSUB/submission_v13tabrfg_smoke.gate" \
    -- bash repro/test_package.sh kernel sub_v13tabrfg
fi

# ---- Optional checks: no deployed weight depends on anything below ---------------------------------------------------------------------
if [ "$RUN_EVAL" = 1 ]; then
  section "E. Reproduction check and cross-validation of stage B"
  step E01 genchk_v13def MIN=3 GB=20 GPU=1 \
    IN="$GEN_IN" \
    OUT="work/genchk_v13def.parquet" \
    -- env $ENV_BASE $GEN_V11 GEN_C3_HIDDEN=0 $PM -I $T_V13/gen_stageB_data.py --feats $FEATS --oof work/oofA_v10.parquet --queries $QUERIES --enc $ENC --dreams --c3s --c3l --topk 60 --rankerA work/rankerA_v10 --workers 6 --chunk 120 --only_variants C3S,C3L --sample 200 --out work/genchk_v13def.parquet
  step E02 genchk_compare MIN=2 GB=16 \
    IN="work/genchk_v13def.parquet work/sb_v11.parquet" \
    OUT="" \
    -- $PM -I repro/check_genchk.py work/genchk_v13def.parquet work/sb_v11.parquet
  step E03 cv_v11 MIN=20 GB=39 \
    IN="work/sb_v11.parquet work/glsb_v10.parquet work/glsb_v11_new.parquet work/queries_H.parquet work/queries_R.parquet" \
    OUT="work/cvB2_v11_noc3l_scores.parquet" \
    -- env OMP_WAIT_POLICY=PASSIVE $PM -I $T_V11/train_stageB2.py --sb work/sb_v11.parquet --gl $GL11 $B_ARGS --cv --scores_out work/cvB2_v11_noc3l_scores.parquet
  step E04 cv_v13 MIN=10 GB=39 \
    IN="work/sb_v13.parquet $GL13_FILES work/queries_H.parquet work/queries_R.parquet" \
    OUT="work/cvB2_v13_noc3l_scores.parquet" \
    -- env OMP_WAIT_POLICY=PASSIVE $PM -I $T_V11/train_stageB2.py --sb work/sb_v13.parquet --gl $GL13 $B_ARGS --cv --scores_out work/cvB2_v13_noc3l_scores.parquet
  step E05 v11_folds MIN=10 GB=39 \
    IN="work/sb_v11.parquet work/glsb_v10.parquet work/glsb_v11_new.parquet work/cvB2_v11_noc3l_scores.parquet work/queries_H.parquet work/queries_R.parquet" \
    OUT="work/cvB2_v11_noc3l_folds/fold4.txt" \
    -- env OMP_WAIT_POLICY=PASSIVE $PM -I $T_V13/train_stageB2_2p.py --sb work/sb_v11.parquet --gl $GL11 $B_ARGS --cv --save_folds work/cvB2_v11_noc3l_folds --check_scores work/cvB2_v11_noc3l_scores.parquet
  step E06 v11_on_v13 MIN=7 GB=39 \
    IN="work/cvB2_v11_noc3l_folds/fold4.txt work/sb_v11.parquet work/sb_v13.parquet $GL13_FILES work/queries_H.parquet work/queries_R.parquet" \
    OUT="work/cvB2_v11on13_noc3l_scores.parquet" \
    -- env OMP_WAIT_POLICY=PASSIVE $PM -I $T_V13/train_stageB2_2p.py --sb work/sb_v11.parquet --gl $GL11 $B_ARGS --cv --score_folds work/cvB2_v11_noc3l_folds --eval_sb work/sb_v13.parquet --eval_gl $GL13 --scores_out work/cvB2_v11on13_noc3l_scores.parquet
fi
log "REBUILD_ALL_DONE"
