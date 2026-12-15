#!/usr/bin/env bash
# repro/test_package.sh: run the packaged code on the visible test, the local gate before any kernel push. GPU. Writes only under work/rebuild_localsub.
#
# Usage: repro/test_package.sh full      the models dataset alone, every molecule (the test in work/package_v13t.sh:30-39)
#        repro/test_package.sh overlay   packaged code plus the v13tb overlay with the v13tab settings, 16 molecules (run "all" of work/sb_final/proof.sh,
#                                        in the kernel layout: packaged code plus overlay files, because the source trees hold no ms_pred)
#        repro/test_package.sh kernel K  (added 2026-11-06) the kernel kaggle/K exactly as its sub.py sets it up: its overlay folder (casmi26-v13tb
#                                        or casmi26-v13td, read from sub.py), every literal CASMI_* value of sub.py (deadlines, CASMI_GEN_PENALTY_SRC,
#                                        CASMI_FPS), the 3-family blend and the overlay's parent re-rank model; 16 molecules (SMOKE=0: every molecule).
#                                        K = sub_v13tabra is the submitted best recipe; sub_v13tabrf is the pending FPS kernel.
#                                        Gates: the per-source penalty line of sub.py's JSON, blend groups 4, re-rank 16 of 16, the generation
#                                        deadlines of sub.py, and with CASMI_FPS=1 the stamped FPS constants.
#        repro/test_package.sh kernel K SAME_AS   (added 2026-11-07 for the pending S1b kernel sub_v13tabrfs, overlay casmi26-v13te) the same,
#                                        and the submission must be byte-identical to the one 'kernel SAME_AS' wrote with the same SMOKE (an
#                                        output-neutral change: S1b against sub_v13tabrf). sub.py's CASMI_SMOKE (a commit-run length) is not
#                                        passed on: SMOKE sets the length here. With CASMI_STRUCTDB_PREFETCH=1 the daemon logs to
#                                        work/rebuild_localsub/prefetch_<T>, and the run must show: the daemon started, 'prefetch M parity n/n'
#                                        (16/16 in a smoke), a PREFETCH_PLAN with stage-A and parent-pool reads, a last PREFETCH_DONE with bytes =
#                                        planned and gave_up / errors / short / cut 0, no PREFETCH_ERROR / PREFETCH_GIVEUP, and 'structdb prefetch
#                                        at exit: daemon exit 0'. With CASMI_PR_GL_DEADLINE_H set (fold F2), no GLACIER deadline line and no
#                                        'parent re-rank fallback' may appear.
#        repro/test_package.sh kernel sub_v13tabrfg   (added 2026-11-08 for the L5p kernel, overlay casmi26-v13tg) the same, and with
#                                        sub.py's CASMI_PARENT_ONTOP=1 the ONTOP line clause: the run must print exactly one line 'ONTOP: molecules
#                                        M, rows added A, failed 0, wall W s, CPU C s' (the exit line of parent_rerank.py), with M = n of the one
#                                        'parent re-rank: n of N molecules' line (every re-ranked molecule went through the ONTOP re-rank) and
#                                        A > 0, and no 'ONTOP failed' message (the L5p kernel gate K2 with its F4 clause; docs/REPRO_1101.md,
#                                        section 'L5p (kernel sub_v13tabrfg)'). L5p changes the output, so this kernel has no SAME_AS reference.
# The root is env CASMI_ROOT, else the current directory. A gate file is written only when the run passes.
set -euo pipefail
ROOT=$(cd "${CASMI_ROOT:-$PWD}" && pwd)
cd "$ROOT"
D=kaggle/ds_models13_v13t
O=work/rebuild_localsub
mkdir -p "$O"
COMMON=(CASMI_MODELS=$D CASMI_LIB=kaggle/ds_lib10 CASMI_STRUCTDB=work/structdb2 CASMI_DREAMS_LIB=kaggle/ds_dreams/dreams_lib.npy
        CASMI_TEST=data/comp/test.parquet CASMI_SAMPLE=data/comp/sample_submission.csv CASMI_WORKERS=4
        TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
case "${1:?usage: test_package.sh full|overlay|kernel KERNEL [SAME_AS]}" in
  full)
    T=v13t
    env "${COMMON[@]}" CASMI_SMOKE=0 CASMI_CODE=$D/code CASMI_OUT=$O/submission_$T.csv CASMI_DUMP=$O/dump_$T.parquet CASMI_EXTRA_LISTS=gen_only,lib_only \
      .venv_msp/bin/python $D/code/kaggle_infer.py > $O/$T.log 2>&1
    find $D/code -name __pycache__ -type d -prune -exec rm -rf {} +
    .venv/bin/python -I src_v13t/score_visible.py $O/submission_$T.csv $O/submission_${T}_gen_only.csv $O/submission_${T}_lib_only.csv | tee $O/$T.score
    full=$(awk '/visible MRR/ {print $4; exit}' $O/$T.score)
    sb=$(grep -c "fell back to stage A 0 | filled missing feature columns 0" $O/$T.log || true)
    if ! awk -v m="${full:-0}" -v s="$sb" 'BEGIN {exit !(m >= 0.87 && s == 1)}'; then
      echo "sanity failed: visible MRR ${full:-none}, clean stage-B lines $sb" >&2; exit 1
    fi
    echo "visible MRR $full, clean stage B" > $O/submission_$T.gate
    ;;
  overlay)
    T=v13tab_smoke
    CODE=$O/code_b
    if [ -e "$CODE" ]; then echo "refusing to overwrite $CODE" >&2; exit 1; fi
    cp -r $D/code "$CODE"
    cp kaggle/ds_v13tb/kaggle_infer.py kaggle/ds_v13tb/parent_rerank.py "$CODE/"
    BL=kaggle/ds_v13tb/blend/c63m,kaggle/ds_v13tb/blend/r800l,kaggle/ds_v13tb/blend/sig2
    env "${COMMON[@]}" CASMI_SMOKE=1 CASMI_CODE=$CODE CASMI_OUT=$O/submission_$T.csv CASMI_DUMP=$O/dump_$T.parquet \
      CASMI_STAGEB_BLEND=$BL CASMI_PARENT_RERANK_MODEL=kaggle/ds_v13tb/lgb.txt 'CASMI_GEN_PENALTY_SRC={"0":0.5,"1":1.25,"2":0.5,"3":0.5}' \
      .venv_msp/bin/python "$CODE/kaggle_infer.py" > $O/$T.log 2>&1
    for line in 'per-source penalties: {0: 0.5, 1: 1.25, 2: 0.5, 3: 0.5}' 'stage-B blend groups 4' 'parent re-rank: 16 of 16'; do
      if ! grep -q -F "$line" $O/$T.log; then echo "gate failed: no line '$line' in $O/$T.log" >&2; exit 1; fi
    done
    echo "penalty override, blend groups 4 and re-rank on 16 of 16 confirmed" > $O/submission_$T.gate
    ;;
  kernel)
    K=${2:?usage: test_package.sh kernel KERNEL [SAME_AS] (folders under kaggle/, e.g. sub_v13tabra)}
    SAME=${3:-}
    S=kaggle/$K/sub.py
    [ -f "$S" ] || { echo "no $S" >&2; exit 2; }
    slug=$(sed -n "s/^pr = find_dir('\(casmi26-[a-z0-9]*\)', 'parent_rerank.py')$/\1/p" "$S")
    case "$slug" in
      casmi26-v13tb) OV=kaggle/ds_v13tb ;;
      casmi26-v13td) OV=kaggle/ds_v13td ;;
      casmi26-v13te) OV=kaggle/ds_v13te ;;   # pending S1b (sub_v13tabrfs)
      casmi26-v13tg) OV=kaggle/ds_v13tg ;;   # L5p (sub_v13tabrfg)
      *) echo "$S: overlay '$slug' has no local folder here" >&2; exit 2 ;;
    esac
    grep -q -F "('c63m', 'r800l', 'sig2')" "$S" || { echo "$S: not the 3-family blend this mode reproduces" >&2; exit 2; }
    KENV=()
    # literal values only: a computed line such as CASMI_STAGEB_BLEND = ','.join(...) does not match, the mode sets those itself.
    # CASMI_SMOKE of sub.py sets the length of a Kaggle commit run ('0' in sub_v13tabrfs: the KT-S1c' full visible commit) and is left out:
    # SMOKE below sets the length of this run.
    while IFS= read -r kv; do
      case "$kv" in CASMI_SMOKE=*) ;; *) KENV+=("$kv") ;; esac
    done < <(sed -n "s/^os\.environ\['\(CASMI_[A-Z0-9_]*\)'\] = '\([^']*\)'[[:space:]]*\(#.*\)\{0,1\}$/\1=\2/p" "$S")
    kv() { printf '%s\n' "${KENV[@]}" | sed -n "s/^$1=//p" | tail -1; }
    sfx=smoke
    [ "${SMOKE:-1}" = 1 ] || sfx=full
    T=${K#sub_}_$sfx
    REF=
    if [ -n "$SAME" ]; then   # the output-neutral case: the reference is SAME's gate output of the same length
      REF=$O/submission_${SAME#sub_}_$sfx.csv
      [ -f "$REF" ] || { echo "no $REF: run 'test_package.sh kernel $SAME' first, with the same SMOKE" >&2; exit 1; }
    fi
    CODE=$O/code_$K
    if [ -e "$CODE" ]; then echo "refusing to overwrite $CODE" >&2; exit 1; fi
    PF=
    PFENV=()
    if [ "$(kv CASMI_STRUCTDB_PREFETCH)" = 1 ]; then   # S1: prefetch.log and prefetch_M.npy of the daemon go to a folder of this run
      PF=$O/prefetch_$T
      if [ -e "$PF" ]; then echo "refusing to overwrite $PF" >&2; exit 1; fi
      PFENV=(CASMI_PREFETCH_DIR=$PF)
    fi
    cp -r $D/code "$CODE"
    find "$CODE" -name __pycache__ -type d -prune -exec rm -rf {} +
    cp $OV/*.py "$CODE/"
    if [ -n "$PF" ]; then mkdir -p "$PF"; fi
    BL=$OV/blend/c63m,$OV/blend/r800l,$OV/blend/sig2
    env "${COMMON[@]}" "${KENV[@]}" "${PFENV[@]}" CASMI_SMOKE=${SMOKE:-1} CASMI_CODE=$CODE CASMI_OUT=$O/submission_$T.csv CASMI_DUMP=$O/dump_$T.parquet \
      CASMI_STAGEB_BLEND=$BL CASMI_PARENT_RERANK_MODEL=$OV/lgb.txt \
      .venv_msp/bin/python "$CODE/kaggle_infer.py" > $O/$T.log 2>&1
    want=('stage-B blend groups 4')
    [ "${SMOKE:-1}" = 1 ] && want+=('parent re-rank: 16 of 16')
    psrc=$(kv CASMI_GEN_PENALTY_SRC)
    if [ -n "$psrc" ]; then
      want+=("per-source penalties: $(.venv_msp/bin/python -I -c 'import json, sys; print({int(k): float(v) for k, v in json.loads(sys.argv[1]).items()})' "$psrc")")
    fi
    g1=$(kv CASMI_GEN_DEADLINE_H); g2=$(kv CASMI_GEN2_DEADLINE_H)
    if [ -n "$g1" ] && [ -n "$g2" ]; then
      want+=("generation pools: deadlines $(.venv_msp/bin/python -I -c 'import sys; print(float(sys.argv[1]), "h /", float(sys.argv[2]), "h")' "$g1" "$g2")")
    fi
    if [ "$(kv CASMI_FPS)" = 1 ]; then
      want+=('FPS detail: lam 0.75, beta 1.7223, lw [1.652, 0.504, 0.285, 0.048, -0.345, -0.774], depth 20')
    fi
    refuse=()
    if [ -n "$PF" ]; then   # S1 / S1b: the daemon started, planned with the run's masses and exited 0 (it never changes the outputs)
      want+=('structdb prefetch daemon started: pid' 'structdb prefetch at exit: daemon exit 0')
      if [ "$sfx" = smoke ]; then want+=('prefetch M parity 16/16'); fi
      refuse+=('structdb prefetch daemon not started' 'prefetch M parity failed' 'structdb prefetch stop failed')
    fi
    if [ -n "$(kv CASMI_PR_GL_DEADLINE_H)" ]; then   # s1fold F2 watchdog and the review fix's fallback: neither may act in a gate run
      refuse+=('parent re-rank fallback' 'GLACIER ladder stopped' 'GLACIER full call stopped at the deadline' 'already reached: no GLACIER predictions')
    fi
    ONT=$(kv CASMI_PARENT_ONTOP)
    if [ "$ONT" = 1 ]; then refuse+=('ONTOP failed'); fi   # L5p: a molecule whose stratum step failed would keep the flag-off pool
    for line in "${want[@]}"; do
      if ! grep -q -F "$line" $O/$T.log; then echo "gate failed: no line '$line' in $O/$T.log" >&2; exit 1; fi
    done
    if grep -q -F 'FPS DISABLED' $O/$T.log; then echo "gate failed: FPS disabled itself in $O/$T.log" >&2; exit 1; fi
    for line in "${refuse[@]}"; do
      if grep -q -F "$line" $O/$T.log; then echo "gate failed: '$line' in $O/$T.log" >&2; exit 1; fi
    done
    pfdone=
    if [ -n "$PF" ]; then
      pm=$(sed -n 's/.*prefetch M parity \([0-9]*\)\/\([0-9]*\)$/\1\/\2/p' $O/$T.log | tail -1)
      if [ -z "$pm" ] || [ "${pm%/*}" != "${pm#*/}" ]; then echo "gate failed: prefetch M parity '${pm:-none}' in $O/$T.log, expected n/n" >&2; exit 1; fi
      # the daemon's own log, as KT-S1a' D1 / KT-S1b' K9 read it: a plan with stage-A and parent-pool reads (a silent no-op daemon plans no
      # parent-pool read), the whole plan read without a fault, and no error or give-up line
      if ! pfdone=$(.venv_msp/bin/python -I - "$PF/prefetch.log" <<'PY'
import re, sys
t = open(sys.argv[1], errors='replace').read().splitlines()
bad = [x for x in t if 'PREFETCH_ERROR' in x or 'PREFETCH_GIVEUP' in x]
pl = [m for m in (re.search(r'\(a\) stage A: reads (\d+), bytes (\d+) \| \(b\) parent pools: reads (\d+), bytes (\d+)', x) for x in t if 'PREFETCH_PLAN' in x) if m]
dn = [x for x in t if 'PREFETCH_DONE' in x]
d = dict(re.findall(r'(\w+)=([^\s|]+)', dn[-1])) if dn else {}
ok = (not bad and bool(pl) and int(pl[-1].group(1)) > 0 and int(pl[-1].group(3)) > 0 and bool(d)
      and d.get('bytes') == d.get('planned') != '0' and all(d.get(k) == '0' for k in ('gave_up', 'errors', 'short', 'cut')))
msg = ('PREFETCH_PLAN stage A reads %s, bytes %s, parent pools reads %s, bytes %s' % pl[-1].groups() if pl else 'no PREFETCH_PLAN line')
msg += ' | ' + (dn[-1].split('] ', 1)[-1] if dn else 'no PREFETCH_DONE line') + (' | ' + bad[0].split('] ', 1)[-1][:200] if bad else '')
print(msg)
sys.exit(0 if ok else 1)
PY
      ); then echo "gate failed: daemon log $PF/prefetch.log: $pfdone" >&2; exit 1; fi
    fi
    ontop=
    if [ "$ONT" = 1 ]; then   # L5p kernel gate K2 with its F4 clause (docs/REPRO_1101.md, L5p section): parent_rerank.py's exit line once, failed 0,
      # every re-ranked molecule through the ONTOP re-rank (M = n of 'parent re-rank: n of N molecules') and rows added by the stratum (A > 0)
      if ! ontop=$(.venv_msp/bin/python -I - "$O/$T.log" <<'PY'
import re, sys
t = open(sys.argv[1], errors='replace').read().splitlines()
on = [m for m in (re.match(r'ONTOP: molecules (\d+), rows added (\d+), failed (\d+), wall ([\d.]+) s, CPU ([\d.]+) s$', x) for x in t) if m]
pr = [m for m in (re.search(r'\] parent re-rank: (\d+) of (\d+) molecules \|', x) for x in t) if m]
ok = len(on) == 1 and len(pr) == 1 and on[0].group(3) == '0' and on[0].group(1) == pr[0].group(1) and int(on[0].group(2)) > 0
msg = ' | '.join(m.group(0) for m in on) if on else 'no ONTOP line'
msg += (' (%d ONTOP lines)' % len(on) if len(on) > 1 else '') + ' | '
msg += '; '.join('parent re-rank: %s of %s molecules' % m.groups() for m in pr) if pr else 'no parent re-rank line'
print(msg)
sys.exit(0 if ok else 1)
PY
      ); then echo "gate failed: ONTOP line in $O/$T.log: $ontop" >&2; exit 1; fi
    fi
    rows=$(($(wc -l < $O/submission_$T.csv) - 1))
    [ "$rows" = 400 ] || { echo "gate failed: $rows submission rows, expected 400" >&2; exit 1; }
    if [ -n "$REF" ] && ! cmp -s $O/submission_$T.csv "$REF"; then echo "gate failed: $O/submission_$T.csv differs from $REF ($SAME)" >&2; exit 1; fi
    { echo "kernel $K: overlay $OV, settings ${KENV[*]}"; printf 'confirmed: %s\n' "${want[@]}"
      if [ -n "$PF" ]; then echo "confirmed: daemon log $pfdone"; fi
      if [ -n "$ontop" ]; then echo "confirmed: $ontop"; fi
      if [ -n "$REF" ]; then echo "confirmed: submission byte-identical to $REF (md5 $(md5sum < "$REF" | cut -d' ' -f1))"; fi
    } > $O/submission_$T.gate
    ;;
  *) echo "unknown mode $1" >&2; exit 2 ;;
esac
echo "test_package $1 passed"
