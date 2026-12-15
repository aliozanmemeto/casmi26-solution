#!/usr/bin/env bash
# Rebuild the hard-negative pool from the raw PubChem files and compare it with the existing artifacts.
#   usage: CASMI_ROOT=/path/to/project repro/run_hn2_proof.sh [table|pool|control|all]   (default all)
#
# Each step takes work/.stageb.lock. The long fingerprint step takes it in slices of FP_MINUTES so other jobs can get in between.
# Each step checks MemAvailable first, and a watchdog kills the step if MemAvailable falls under FLOOR_GB. Nothing under work/ is
# written apart from the lock. Outputs go to repro/_proof/hn2 and a step stops on an existing output instead of replacing it.
#
# table    prep_pubchem_1_oldfilter.py --drop-charged, compared with work/pubchem_filtered.parquet
# pool     prep_hardneg2_repro.py on that rebuilt table (sample, fp, finish), compared with work/hn2_smiles.parquet and
#          work/hn2_fp_packed.npy; fingerprints cost about 140 CPU minutes, so 20 minutes on 7 free cores
# control  prep_pubchem_1_oldfilter.py without the flag, compared with work/pubchem_filtered2.parquet
set -u
SELF=$(realpath "$0")
ROOT=$(realpath "${CASMI_ROOT:-$PWD}")
export CASMI_ROOT="$ROOT"
cd "$ROOT" || exit 2
STEP=${1:-all}

if [ "$STEP" = pool ] || [ "$STEP" = all ]; then
  if [ "$STEP" = all ]; then "$SELF" table || exit $?; fi
  [ -e repro/_proof/hn2/hn2_sampled.parquet ] || "$SELF" sample || exit $?
  tries=0
  while :; do
    "$SELF" fp; rc=$?
    case "$rc" in
      0) break ;;
      10) tries=0; sleep 3 ;;   # slice over, blocks remain: let other jobs at the lock
      3|137|143)                # the memory guard stopped it or it could not start: finished blocks are kept
        tries=$((tries + 1))
        [ "$tries" -le "${FP_RETRIES:-30}" ] || exit "$rc"
        sleep 60 ;;
      *) exit "$rc" ;;
    esac
  done
  "$SELF" finish || exit $?
  [ "$STEP" = all ] && exec "$SELF" control
  exit 0
fi

if [ -z "${HN2_UNDER_LOCK:-}" ]; then
  export HN2_UNDER_LOCK=1
  # fingerprint slices are bounded at 7 single-thread workers and at nice 10 they starve on a loaded machine
  [ "$STEP" = fp ] && n=${FP_NICE:-0} || n=10
  exec flock work/.stageb.lock nice -n "$n" bash "$SELF" "$STEP"
fi

PROOF=repro/_proof/hn2
PY=.venv/bin/python
THREADS=${THREADS:-7}        # polars pool and fingerprint workers; the limit on this machine is under 8
CPUSET=${CPUSET:-0-6}        # cap on CPUs for steps that run polars, which starts helper threads of its own
CHUNKS=${CHUNKS:-16}         # chunk layout of the original 16-thread runs, see prep_pubchem_1_oldfilter.py
FLOOR_GB=${FLOOR_GB:-8}
FP_MINUTES=${FP_MINUTES:-20}
mkdir -p "$PROOF"
export POLARS_MAX_THREADS=$THREADS OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

avail_gb() { awk '/^MemAvailable:/ {printf "%d", $2/1048576}' /proc/meminfo; }
swapfree_gb() { awk '/^SwapFree:/ {printf "%.1f", $2/1048576}' /proc/meminfo; }

# guarded NAME NEED_GB command...
guarded() {
  local name=$1 need=$2 a pid wd rc
  shift 2
  a=$(avail_gb)
  if [ "$a" -lt "$need" ]; then
    echo "$name: MemAvailable ${a} GB is under ${need} GB, not starting"
    return 3
  fi
  echo "== $name start $(date '+%F %T %Z') MemAvailable ${a} GB"
  setsid /usr/bin/time -a -v -o "$PROOF/$name.time" "$@" &
  pid=$!
  (
    while kill -0 "$pid" 2>/dev/null; do
      a=$(avail_gb)
      echo "$(date '+%T') $name avail_gb=$a swapfree_gb=$(swapfree_gb)" >> "$PROOF/mem.log"
      if [ "$a" -lt "$FLOOR_GB" ]; then
        echo "MEMORY GUARD: MemAvailable ${a} GB is under ${FLOOR_GB} GB, killing $name"
        kill -TERM -- "-$pid"
        sleep 5
        kill -KILL -- "-$pid" 2>/dev/null
        exit 0
      fi
      sleep 5
    done
  ) &
  wd=$!
  wait "$pid"; rc=$?
  kill "$wd" 2>/dev/null; wait "$wd" 2>/dev/null
  echo "== $name end $(date '+%F %T %Z') exit $rc peak_rss_kb $(awk '/Maximum resident/ {v=$NF} END {print v}' "$PROOF/$name.time")"
  return "$rc"
}

case "$STEP" in
  table)
    guarded table 34 taskset -c "$CPUSET" "$PY" -I repro/prep_pubchem_1_oldfilter.py --drop-charged --layout-chunks "$CHUNKS" "$PROOF/pubchem_filtered.parquet" || exit $?
    if cmp "$PROOF/pubchem_filtered.parquet" work/pubchem_filtered.parquet; then echo "cmp pubchem_filtered.parquet: identical"; else echo "cmp pubchem_filtered.parquet: DIFFERENT"; exit 1; fi
    "$PY" -I repro/compare_hn2.py --out "$PROOF/compare.json" "$PROOF/pubchem_filtered.parquet" work/pubchem_filtered.parquet || exit 1
    ;;
  sample)
    if [ -e "$PROOF/hn2_sampled.parquet" ]; then echo "sample: $PROOF/hn2_sampled.parquet exists, keeping it"; exit 0; fi
    guarded pool_sample 26 taskset -c "$CPUSET" "$PY" -I repro/prep_hardneg2_repro.py --phase sample --table "$PROOF/pubchem_filtered.parquet" --outdir "$PROOF" || exit $?
    ;;
  fp)
    guarded pool_fp 6 "$PY" -I repro/prep_hardneg2_repro.py --phase fp --outdir "$PROOF" --procs "$THREADS" --minutes "$FP_MINUTES"
    exit $?
    ;;
  finish)
    guarded pool_finish 12 taskset -c "$CPUSET" "$PY" -I repro/prep_hardneg2_repro.py --phase finish --outdir "$PROOF" --layout-chunks "$CHUNKS" || exit $?
    if cmp "$PROOF/hn2_smiles.parquet" work/hn2_smiles.parquet; then echo "cmp hn2_smiles.parquet: identical"; else echo "cmp hn2_smiles.parquet: DIFFERENT"; exit 1; fi
    if cmp "$PROOF/hn2_fp_packed.npy" work/hn2_fp_packed.npy; then echo "cmp hn2_fp_packed.npy: identical"; else echo "cmp hn2_fp_packed.npy: DIFFERENT"; exit 1; fi
    "$PY" -I repro/compare_hn2.py --out "$PROOF/compare.json" "$PROOF/hn2_smiles.parquet" work/hn2_smiles.parquet "$PROOF/hn2_fp_packed.npy" work/hn2_fp_packed.npy || exit 1
    ;;
  control)
    guarded control 40 taskset -c "$CPUSET" "$PY" -I repro/prep_pubchem_1_oldfilter.py --layout-chunks "$CHUNKS" "$PROOF/pubchem_filtered2.parquet" || exit $?
    if cmp "$PROOF/pubchem_filtered2.parquet" work/pubchem_filtered2.parquet; then echo "cmp pubchem_filtered2.parquet: identical"; else echo "cmp pubchem_filtered2.parquet: DIFFERENT"; exit 1; fi
    "$PY" -I repro/compare_hn2.py --out "$PROOF/compare.json" "$PROOF/pubchem_filtered2.parquet" work/pubchem_filtered2.parquet || exit 1
    ;;
  *) echo "unknown step $STEP"; exit 2 ;;
esac
