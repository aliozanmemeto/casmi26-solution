#!/usr/bin/env bash
# Proof run for repro/prep_coc_hash.py and for the three steps behind work/hn2_ik14_hash.npy. Rebuilds each file into
# repro/_proof/coc_hash and compares it with the existing work/ file by cmp, md5 and sha256. Nothing under work/ is written except
# that flock opens work/.stageb.lock. Each printed result the session transcript recorded is also checked against the literal line.
#
# Each coc run uses a different interpreter and a different way of giving the root. .venv_kg is the one that ran the original.
# The stream and the hash step run under flock work/.stageb.lock. They need MEM_START_GB of MemAvailable to start and are stopped if
# it falls under MEM_FLOOR_GB.
#
# Usage: repro/prove_coc_hash.sh [root]   (root defaults to env CASMI_ROOT, else the current directory)
# Exit status 0 only if every file is identical and every recorded line matches.
set -uo pipefail

ROOT=$(cd "${1:-${CASMI_ROOT:-$PWD}}" && pwd)
P="$ROOT/repro/_proof/coc_hash"
RP=repro/_proof/coc_hash
LOCK="$ROOT/work/.stageb.lock"
MEM_START_GB=${MEM_START_GB:-20}
MEM_FLOOR_GB=${MEM_FLOOR_GB:-10}
LOCK_WAIT=${LOCK_WAIT:-3600}
export OMP_NUM_THREADS=4 ARROW_IO_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
REFS=(coc_ik14_hash.npy hn2_cids.txt hn2_cid_ik14.tsv hn2_ik14_hash.npy rep_ik14_hash.npy rep_mik14_hash.npy)

mkdir -p "$P/logs" "$P/env_kg" "$P/env_msp" "$P/env_venv"
exec > >(tee "$P/proof.log") 2>&1

same=0; different=0; lines_ok=0; lines_bad=0; fails=0
step_rc() { [ "$2" -eq 0 ] || { echo "$1: STEP FAILED, exit $2"; fails=$((fails + 1)); }; }   # 2026-11-01

mem_gb() { awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo; }

stat_refs() { (cd "$ROOT/work" && stat -c '%n %s %Y' "${REFS[@]}"); }

compare() {  # compare <new file> <reference file>
    local new=$1 ref=$2 name
    name=$(basename "$ref")
    if [ ! -f "$new" ]; then
        echo "$name: MISSING $new"; different=$((different + 1)); return
    fi
    if cmp "$new" "$ref"; then
        echo "$name: IDENTICAL by cmp, $(stat -c %s "$ref") bytes"; same=$((same + 1))
    else
        echo "$name: DIFFERENT, sizes $(stat -c %s "$new") and $(stat -c %s "$ref"), differing bytes $(cmp -l "$new" "$ref" 2>/dev/null | wc -l)"
        different=$((different + 1))
    fi
    md5sum "$new" "$ref"
    sha256sum "$new" "$ref"
}

expect_line() {  # expect_line <log file> <literal line the transcript recorded>
    if grep -qxF -- "$2" "$1"; then
        echo "recorded line matches: $2"; lines_ok=$((lines_ok + 1))
    else
        echo "RECORDED LINE NOT FOUND in $1: $2"; lines_bad=$((lines_bad + 1))
    fi
}

guarded() {  # guarded <name> <command...>: output to logs/<name>.log, lock held, MemAvailable watched
    local name=$1 pid avail status
    shift
    avail=$(mem_gb)
    if [ "$avail" -lt "$MEM_START_GB" ]; then
        echo "$name: not started, MemAvailable $avail GB is under $MEM_START_GB GB"; return 3
    fi
    echo "$name: start $(date), MemAvailable $avail GB"
    setsid /usr/bin/time -f "$name: elapsed %e s, max RSS %M KB, exit %x" flock -w "$LOCK_WAIT" "$LOCK" "$@" > "$P/logs/$name.log" 2>&1 &
    pid=$!
    # Sleep before the first check: the process group does not exist until setsid has run.
    while sleep 5; kill -0 "$pid" 2>/dev/null; do
        avail=$(mem_gb)
        if [ "$avail" -lt "$MEM_FLOOR_GB" ]; then
            echo "$name: stopped, MemAvailable $avail GB fell under $MEM_FLOOR_GB GB"
            kill -TERM -- "-$pid"
            wait "$pid"
            return 4
        fi
    done
    wait "$pid"
    status=$?
    cat "$P/logs/$name.log"
    echo "$name: end $(date), exit $status"
    return "$status"
}

echo "== proof start $(date), root $ROOT"
echo "uname: $(uname -sr), bash ${BASH_VERSION}, awk: $(awk -W version 2>&1 | head -1)"
for e in .venv .venv_kg .venv_msp; do
    "$ROOT/$e/bin/python" -I -c "import sys, numpy, pandas, pyarrow; print('$e', sys.version.split()[0], 'numpy', numpy.__version__, 'pandas', pandas.__version__, 'pyarrow', pyarrow.__version__)"
done
"$ROOT/.venv/bin/python" -I -c "import rdkit; print('.venv rdkit', rdkit.__version__)"
md5sum "$ROOT/src_v10/structdb.py" "$ROOT/src_v10r/structdb.py" "$ROOT/src_v8/prep_hn_ik14.py" "$ROOT/src_v10r/prep_hn_ik14.py"
stat_refs > "$P/logs/refs_before.txt"

echo "== coc hash, inputs work/structdb2"
rm -f "$P/env_kg/coc_ik14_hash.npy" "$P/env_msp/coc_ik14_hash.npy" "$P/env_venv/coc_ik14_hash.npy" "$P/hn2_cids.txt" "$P/hn2_ik14_hash.npy" "$P/rep_ik14_hash.npy" "$P/rep_mik14_hash.npy"
(cd "$ROOT" && .venv_kg/bin/python -I repro/prep_coc_hash.py --out "$RP/env_kg/coc_ik14_hash.npy" --diag --force) 2>&1 | tee "$P/logs/coc_env_kg.log"; step_rc coc_env_kg "${PIPESTATUS[0]}"
(cd / && CASMI_ROOT="$ROOT" "$ROOT/.venv_msp/bin/python" -I "$ROOT/repro/prep_coc_hash.py" --out "$RP/env_msp/coc_ik14_hash.npy" --force) 2>&1 | tee "$P/logs/coc_env_msp.log"; step_rc coc_env_msp "${PIPESTATUS[0]}"
(cd / && "$ROOT/.venv/bin/python" -I "$ROOT/repro/prep_coc_hash.py" --root "$ROOT" --out "$RP/env_venv/coc_ik14_hash.npy" --force) 2>&1 | tee "$P/logs/coc_env_venv.log"; step_rc coc_env_venv "${PIPESTATUS[0]}"
compare "$P/env_kg/coc_ik14_hash.npy" "$ROOT/work/coc_ik14_hash.npy"
compare "$P/env_msp/coc_ik14_hash.npy" "$ROOT/work/coc_ik14_hash.npy"
compare "$P/env_venv/coc_ik14_hash.npy" "$ROOT/work/coc_ik14_hash.npy"
expect_line "$P/logs/coc_env_kg.log" "COCONUT structures in structdb2: 464156"
expect_line "$P/logs/coc_env_kg.log" "hn2 rows 7119099 | training half 5344456 | training rows that are library structures 119730 (0.022) | COCONUT 211277 (0.040) | either 268967"
expect_line "$ROOT/work/enc_v6c.log" "hard negatives: 268967 of 5344456 training rows dropped (--hn_exclude)"

echo "== hn2 CID dump, input work/hn2_smiles.parquet"
"$ROOT/.venv/bin/python" -I "$ROOT/repro/prep_hn2_cids.py" --root "$ROOT" --out "$RP/hn2_cids.txt" --force 2>&1 | tee "$P/logs/hn2_cids.log"; step_rc hn2_cids "${PIPESTATUS[0]}"
compare "$P/hn2_cids.txt" "$ROOT/work/hn2_cids.txt"

echo "== PubChem snapshot against PubChem's own md5 file"
(cd "$ROOT/data/external/pubchem" && md5sum -c CID-InChI-Key.gz.md5); step_rc pubchem_md5 $?

echo "== stream of CID-InChI-Key.gz, using the regenerated CID list"
rm -f "$P/hn2_cid_ik14.tsv"
guarded hn2_awk env CIDS="$P/hn2_cids.txt" OUT="$P/hn2_cid_ik14.tsv" bash "$ROOT/repro/prep_hn2_cid_ik14.sh" "$ROOT"; step_rc hn2_awk $?
compare "$P/hn2_cid_ik14.tsv" "$ROOT/work/hn2_cid_ik14.tsv"
expect_line "$P/logs/hn2_awk.log" "7119099 $P/hn2_cid_ik14.tsv"

echo "== hashes, using the regenerated table"
guarded hn2_hash "$ROOT/.venv/bin/python" -I "$ROOT/repro/prep_hn_ik14.py" --root "$ROOT" --tsv "$RP/hn2_cid_ik14.tsv" --out_dir "$RP" --workers 6 --force; step_rc hn2_hash $?
compare "$P/hn2_ik14_hash.npy" "$ROOT/work/hn2_ik14_hash.npy"
compare "$P/rep_ik14_hash.npy" "$ROOT/work/rep_ik14_hash.npy"
compare "$P/rep_mik14_hash.npy" "$ROOT/work/rep_mik14_hash.npy"
expect_line "$P/logs/hn2_hash.log" "hard negatives 7119099 | PubChem InChIKey found 7119099 | RDKit fallback 0"
expect_line "$P/logs/hn2_hash.log" "hard-negative rows identical (standard InChIKey) to a training structure of their formula: 158644 | identical by metric key: 150117"

echo "== existing work/ files unchanged"
stat_refs > "$P/logs/refs_after.txt"
if cmp "$P/logs/refs_before.txt" "$P/logs/refs_after.txt"; then echo "name, size and mtime of all ${#REFS[@]} reference files unchanged"; else echo "REFERENCE FILES CHANGED"; different=$((different + 1)); fi

echo "== proof end $(date)"
echo "RESULT: $same identical, $different different or missing; $lines_ok recorded lines matched, $lines_bad not found; $fails steps failed"
[ "$different" -eq 0 ] && [ "$lines_bad" -eq 0 ] && [ "$fails" -eq 0 ]
