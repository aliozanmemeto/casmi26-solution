# repro/lib_step.sh: the step runner of repro/rebuild_all.sh. Sourced by the driver, never run alone.
#
#   step ID NAME MIN=<expected minutes> GB=<MemAvailable to start, GiB> [GPU=1] [CWD=dir] [RETRY=n] [RESUME=1] [MKDIR="dirs"] \
#        IN="files" OUT="files" -- command...
#
# IN and OUT are paths from the project root, separated by spaces, with no globs.
#   All OUT files exist    -> the step is skipped.
#   Some OUT files exist   -> the driver stops, because a step could overwrite them. Move them aside, or mark the step RESUME=1
#                             when its script continues from partial work.
#   An IN file is missing  -> the driver stops and names every missing file.
#   After the run          -> every OUT file must exist, or the driver stops.
#   Interrupted run        -> $LOGS/<ID>.running stays behind, because a killed step can leave a truncated or partial output that looks
#                             finished. The next run repeats a RESUME step and stops at any other step until the outputs and the marker are gone.
#
# A step with MIN above 10 or GB above 6 is heavy. A heavy step takes the lock file, then waits for GB + MEM_MARGIN_GB of MemAvailable
# (at most MEM_WAIT_S seconds, then the driver stops). Every step is stopped if MemAvailable falls under MEM_STOP_GB. A stopped step
# runs again up to RETRY times; only RESUME steps set RETRY.
#
# The runner creates only the folders named in MKDIR. It must not create the folders of OUT: Lightning numbers its version_N folders from
# what it finds, so an empty work/glacier_ft/version_0 would send the checkpoint to version_1.
#
# Controls, all optional: FROM=ID, TO=ID, ONLY="ID ID", LOGS=dir, LOCK=file, MEM_MARGIN_GB, MEM_STOP_GB, MEM_WAIT_S, POLL_S.
# Each step logs to $LOGS/<ID>_<NAME>.log and adds one line to $LOGS/steps.tsv.

LOGS=${LOGS:-work/rebuild_logs}
LOCK=${LOCK:-work/.stageb.lock}
MEM_MARGIN_GB=${MEM_MARGIN_GB:-4}
MEM_STOP_GB=${MEM_STOP_GB:-6}
MEM_WAIT_S=${MEM_WAIT_S:-14400}
POLL_S=${POLL_S:-5}
__MEM_STOPPED=250
__from_seen=0
__to_passed=0

log() { printf '[%s] %s\n' "$(date '+%F %T %Z')" "$*"; }
die() { printf '[%s] STOP: %s\n' "$(date '+%F %T %Z')" "$*" >&2; exit 1; }
avail_gb() { awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo; }
section() { log "=== $*"; }

__in_range() {
  local id=$1 x
  if [ -n "${ONLY:-}" ]; then
    for x in $ONLY; do
      if [ "$x" = "$id" ]; then return 0; fi
    done
    return 1
  fi
  if [ "$__to_passed" = 1 ]; then return 1; fi
  if [ -n "${FROM:-}" ] && [ "$__from_seen" = 0 ]; then
    if [ "$id" != "$FROM" ]; then return 1; fi
    __from_seen=1
  fi
  if [ -n "${TO:-}" ] && [ "$id" = "$TO" ]; then __to_passed=1; fi
  return 0
}

__wait_mem() {
  local need=$1 waited=0
  while [ "$(avail_gb)" -lt "$need" ]; do
    if [ "$waited" -ge "$MEM_WAIT_S" ]; then
      die "MemAvailable $(avail_gb) GiB stayed under $need GiB for $MEM_WAIT_S s"
    fi
    if [ $((waited % 600)) -eq 0 ]; then log "waiting for $need GiB of MemAvailable, now $(avail_gb) GiB"; fi
    sleep 20
    waited=$((waited + 20))
  done
}

__run_watched() {
  local logf=$1 cwd=$2 pid rc=0 stopped=0
  shift 2
  ( cd "$cwd" && exec setsid "$@" ) >> "$logf" 2>&1 9>&- &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    if [ "$(avail_gb)" -lt "$MEM_STOP_GB" ]; then
      log "MemAvailable $(avail_gb) GiB is under $MEM_STOP_GB GiB: stopping PID $pid and its children"
      stopped=1
      kill -TERM -- "-$pid" 2>/dev/null || true
      sleep 10
      kill -KILL -- "-$pid" 2>/dev/null || true
      break
    fi
    sleep "$POLL_S"
  done
  wait "$pid" || rc=$?
  if [ "$stopped" = 1 ]; then return "$__MEM_STOPPED"; fi
  return "$rc"
}

step() {
  local id=$1 name=$2 minutes=1 gb=1 gpu=0 cwd=. retry=1 resume=0 input='' output='' dirs=''
  local f have=0 total=0 heavy=0 rc=0 try=0 t0 logf missing='' marker
  shift 2
  while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do
    case "$1" in
      MIN=*) minutes=${1#MIN=} ;;
      GB=*) gb=${1#GB=} ;;
      GPU=*) gpu=${1#GPU=} ;;
      CWD=*) cwd=${1#CWD=} ;;
      RETRY=*) retry=${1#RETRY=} ;;
      RESUME=*) resume=${1#RESUME=} ;;
      IN=*) input=${1#IN=} ;;
      OUT=*) output=${1#OUT=} ;;
      MKDIR=*) dirs=${1#MKDIR=} ;;
      *) die "$id: unknown key '$1'" ;;
    esac
    shift
  done
  if [ "${1:-}" != "--" ]; then die "$id: no command after the keys"; fi
  shift
  if [ "$#" -eq 0 ]; then die "$id: empty command"; fi
  if ! __in_range "$id"; then return 0; fi

  for f in $output; do
    total=$((total + 1))
    if [ -e "$f" ]; then have=$((have + 1)); fi
  done
  marker=$LOGS/$id.running
  if [ -e "$marker" ]; then
    if [ "$resume" != 1 ]; then
      die "$id $name: an earlier run did not finish, so its outputs cannot be trusted. Remove them ($output) and $marker."
    fi
    log "$id $name: an earlier run did not finish, running it again"
  elif [ "$total" -gt 0 ] && [ "$have" -eq "$total" ]; then
    log "skip $id $name: all $total outputs exist"
    return 0
  fi
  if [ "$have" -gt 0 ] && [ "$resume" != 1 ]; then
    die "$id $name: $have of $total outputs already exist and the step could overwrite them. Move them aside or remove them first."
  fi
  for f in $input; do
    if [ ! -e "$f" ]; then missing="$missing $f"; fi
  done
  if [ -n "$missing" ]; then die "$id $name: missing inputs:$missing"; fi
  for f in $dirs; do mkdir -p "$f"; done

  logf=$LOGS/${id}_${name}.log
  if [ "$minutes" -gt 10 ] || [ "$gb" -gt 6 ]; then heavy=1; fi
  log "start $id $name | expected $minutes min | MemAvailable $(avail_gb) GiB | heavy $heavy | GPU $gpu"
  { printf '[%s] cwd %s\n' "$(date '+%F %T %Z')" "$cwd"; printf '%q ' "$@"; printf '\n'; } >> "$logf"
  if [ "$heavy" = 1 ]; then
    exec 9>>"$LOCK"
    if ! flock -n 9; then
      log "$id $name: waiting for $LOCK"
      flock 9
    fi
    __wait_mem "$((gb + MEM_MARGIN_GB))"
  fi
  t0=$(date +%s)
  : > "$marker"
  while :; do
    try=$((try + 1))
    rc=0
    __run_watched "$logf" "$cwd" "$@" || rc=$?
    if [ "$rc" = 0 ]; then break; fi
    if [ "$rc" = "$__MEM_STOPPED" ] && [ "$try" -lt "$retry" ]; then
      log "$id $name stopped by the memory guard, try $try of $retry"
      __wait_mem "$((gb + MEM_MARGIN_GB))"
      continue
    fi
    tail -n 20 "$logf" >&2 || true
    die "$id $name failed with exit $rc after try $try, log $logf"
  done
  if [ "$heavy" = 1 ]; then
    flock -u 9
    exec 9>&-
  fi
  for f in $output; do
    if [ ! -e "$f" ]; then die "$id $name exit 0 but $f is missing"; fi
  done
  rm -f "$marker"
  printf '%s\t%s\t%s\t%s\n' "$id" "$name" "$minutes" "$((($(date +%s) - t0) / 60))" >> "$LOGS/steps.tsv"
  log "done $id $name in $((($(date +%s) - t0) / 60)) min (expected $minutes)"
}
