#!/usr/bin/env bash
# Rebuild one environment from its freeze file. Touches only TARGET.
#
# Usage: rebuild_env.sh <.venv|.venv_kg|.venv_msp> TARGET [ROOT]
#   ROOT: third argument, else env CASMI_ROOT, else the current working directory.
#   REBUILD_NO_CACHE=1 downloads everything from the public indexes, ignoring the uv
#   cache. Use it to show that public inputs alone give the same bytes.
#
# .venv_kg holds two wheels that write the same 45 paths under nvidia/nccl/: torch needs
# nvidia-nccl-cu12 and xgboost needs nvidia-nccl-cu13. A plain sync installs them in
# parallel, so which one wins varies, and the freeze looks identical either way. The
# original order was cu12 first, cu13 on 2026-10-25, so here cu13 goes on last.
set -euo pipefail

ENV_NAME="${1:?usage: rebuild_env.sh <.venv|.venv_kg|.venv_msp> TARGET [ROOT]}"
TARGET="${2:?usage: rebuild_env.sh <.venv|.venv_kg|.venv_msp> TARGET [ROOT]}"
ROOT="${3:-${CASMI_ROOT:-$PWD}}"
FREEZE="$ROOT/repro/env/freeze_$ENV_NAME.txt"
source "$ROOT/repro/env/indexes.sh"

[ -f "$FREEZE" ] || { echo "missing $FREEZE" >&2; exit 2; }
[ -e "$TARGET" ] && { echo "target exists: $TARGET" >&2; exit 2; }

CACHE=()
[ "${REBUILD_NO_CACHE:-0}" = 1 ] && CACHE=(--no-cache)

uv venv --python "$PY" "$TARGET"
if [ "$ENV_NAME" = .venv_kg ]; then
  LATE=nvidia-nccl-cu13
  TMP="$(mktemp)"
  trap 'rm -f "$TMP"' EXIT
  grep -v "^$LATE==" "$FREEZE" > "$TMP"
  uv pip sync --python "$TARGET/bin/python" "${CACHE[@]}" "${OPTS[@]}" "$TMP"
  uv pip install --python "$TARGET/bin/python" --no-deps --strict "${CACHE[@]}" "${OPTS[@]}" \
    "$(grep "^$LATE==" "$FREEZE")"
else
  uv pip sync --python "$TARGET/bin/python" --strict "${CACHE[@]}" "${OPTS[@]}" "$FREEZE"
fi
