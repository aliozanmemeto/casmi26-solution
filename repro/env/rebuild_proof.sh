#!/usr/bin/env bash
# Rebuild one environment and compare it with the recorded one, then delete the rebuild.
#
# Usage: rebuild_proof.sh <.venv|.venv_kg|.venv_msp> [ROOT]
#   ROOT: second argument, else env CASMI_ROOT, else the current working directory.
#   REBUILD_NO_CACHE=1 uses public downloads only (see rebuild_env.sh).
#
# Two comparisons, both byte for byte, and the second is the one that matters:
#   1 uv pip freeze of the rebuild against repro/env/freeze_<env>.txt
#   2 tree_manifest.py of the rebuild against repro/env/tree_manifest.sha256
# Freeze equality alone is not enough: a plain sync of .venv_kg gives an identical freeze
# with different libnccl.so.2 bytes.
#
# Needs under 1 GB of RAM and about 8 GB of disk. A run without cache took about 2 minutes
# on a fast link. Stops if MemAvailable is under 8 GiB.
set -uo pipefail

ENV_NAME="${1:?usage: rebuild_proof.sh <.venv|.venv_kg|.venv_msp> [ROOT]}"
ROOT="$(cd "${2:-${CASMI_ROOT:-$PWD}}" && pwd)"
TAG=cached; [ "${REBUILD_NO_CACHE:-0}" = 1 ] && TAG=nocache
P="$ROOT/repro/_proof/envs"
T="$P/rebuilt/${ENV_NAME#.}_$TAG"
FREEZE_OUT="$P/freeze_rebuilt_${TAG}_$ENV_NAME.txt"
MAN_OUT="$P/manifests/rebuilt_${TAG}_$ENV_NAME.tsv"
LOG="$P/rebuild_${TAG}_$ENV_NAME.log"

export UV_CONCURRENT_DOWNLOADS=4 UV_CONCURRENT_BUILDS=1 UV_CONCURRENT_INSTALLS=4
mkdir -p "$P/rebuilt" "$P/manifests"

AVAIL=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
[ "$AVAIL" -ge 8 ] || { echo "MemAvailable $AVAIL GiB is under 8, stopping" >&2; exit 3; }

rm -rf "$T"
PIN=(); command -v taskset >/dev/null && PIN=(taskset -c 0-5)
if ! timeout 560 "${PIN[@]}" "$ROOT/repro/env/rebuild_env.sh" "$ENV_NAME" "$T" "$ROOT" > "$LOG" 2>&1; then
  echo "$ENV_NAME $TAG: rebuild failed, see $LOG" >&2
  exit 1
fi

uv pip freeze --python "$T/bin/python" 2>/dev/null > "$FREEZE_OUT"
"$ROOT/.venv/bin/python" -I "$ROOT/repro/env/tree_manifest.py" "$T" "$MAN_OUT" > /dev/null

rc=0
if cmp -s "$FREEZE_OUT" "$ROOT/repro/env/freeze_$ENV_NAME.txt"; then F=identical; else F=DIFFERENT; rc=1; fi
WANT=$(awk -v e="$ENV_NAME" '$2==e{print $1}' "$ROOT/repro/env/tree_manifest.sha256")
GOT=$(sha256sum "$MAN_OUT" | cut -d' ' -f1)
if [ "$WANT" = "$GOT" ]; then M=identical; else M=DIFFERENT; rc=1; fi
ROWS=$(($(wc -l < "$MAN_OUT") - 1))
echo "$ENV_NAME $TAG: freeze $F, tree manifest $M ($ROWS files, sha256 $GOT)"
rm -rf "$T"
exit $rc
