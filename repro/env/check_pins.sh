#!/usr/bin/env bash
# Ask the public indexes whether every pinned version in a freeze still exists.
#
# Usage: check_pins.sh <.venv|.venv_kg|.venv_msp> [ROOT]
#   ROOT: second argument, else env CASMI_ROOT, else the current working directory.
#
# Runs a dry-run install with --no-cache into a throwaway venv, so nothing on this
# machine can stand in for a missing file. Prints what would be installed, one row per
# package, which is then compared row for row with the freeze. Wheels are not downloaded.
# The one git row (pygmtools) is left out here because a dry run would have to build
# it; check its commit on the GitHub API separately.
set -euo pipefail

ENV_NAME="${1:?usage: check_pins.sh <.venv|.venv_kg|.venv_msp> [ROOT]}"
ROOT="${2:-${CASMI_ROOT:-$PWD}}"
FREEZE="$ROOT/repro/env/freeze_$ENV_NAME.txt"
source "$ROOT/repro/env/indexes.sh"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
uv venv --quiet --python "$PY" "$TMP/venv"
grep -v ' @ ' "$FREEZE" > "$TMP/pins.txt"
uv pip install --dry-run --no-cache --no-deps --python "$TMP/venv/bin/python" \
  "${OPTS[@]}" -r "$TMP/pins.txt" 2>&1 \
  | sed -nE 's/^ *\+ ([^ ]+)==(.+)$/\1==\2/p' | LC_ALL=C sort
