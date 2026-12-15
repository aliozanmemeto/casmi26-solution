#!/usr/bin/env bash
# Step S20 of repro/rebuild_all.sh (2026-11-01): the three phases of repro/prep_hardneg2_repro.py in order. Each phase call is the one
# repro/run_hn2_proof.sh proved byte-identical to work/hn2_smiles.parquet and work/hn2_fp_packed.npy. Resumable: an existing sample is
# kept, finished fingerprint blocks are kept, and a fingerprint file left without its SMILES table by an interrupted finish is removed.
# Env: CASMI_ROOT (default: current directory), PY (default .venv/bin/python), OUT (default work), PROCS (default 16).
set -euo pipefail
ROOT=$(cd "${CASMI_ROOT:-$PWD}" && pwd); cd "$ROOT"
PY=${PY:-.venv/bin/python}; OUT=${OUT:-work}; PROCS=${PROCS:-16}
[ -e "$OUT/hn2_sampled.parquet" ] || "$PY" -I -B repro/prep_hardneg2_repro.py --phase sample --outdir "$OUT"
"$PY" -I -B repro/prep_hardneg2_repro.py --phase fp --outdir "$OUT" --procs "$PROCS"
if [ ! -e "$OUT/hn2_smiles.parquet" ] && [ -e "$OUT/hn2_fp_packed.npy" ]; then rm -f "$OUT/hn2_fp_packed.npy"; fi
"$PY" -I -B repro/prep_hardneg2_repro.py --phase finish --outdir "$OUT" --layout-chunks 16
