#!/usr/bin/env bash
# repro/preflight.sh: stop before the first step when the tree cannot run the rebuild. Reads only; changes nothing.
#
# Usage: repro/preflight.sh [root]   (root defaults to env CASMI_ROOT, else the current directory)
#
# Checks the three interpreters, the tools the runner needs, the pinned ms-pred commit and the local patch (repro/ms-pred-casmi.patch):
# a clean clone of that commit rejects --init-checkpoint, so without the patch every GLACIER fine-tune fails. A missing GPU is a warning,
# because the data-prep sections run without one.
set -uo pipefail
ROOT=$(cd "${1:-${CASMI_ROOT:-$PWD}}" && pwd)
cd "$ROOT" || exit 2
COMMIT=708148c2a8eb0c32120644436fefd2fe90cd2214
bad=0
for p in .venv/bin/python .venv_kg/bin/python .venv_msp/bin/python; do
  if [ ! -x "$p" ]; then echo "missing interpreter $p (repro/env/rebuild_env.sh builds it)"; bad=1; fi
done
for t in flock setsid zcat awk git; do
  if ! command -v "$t" > /dev/null; then echo "missing tool $t"; bad=1; fi
done
head=$(GIT_OPTIONAL_LOCKS=0 git -C ext/ms-pred rev-parse HEAD 2>/dev/null || echo none)
if [ "$head" != "$COMMIT" ]; then echo "ext/ms-pred is at $head, expected $COMMIT"; bad=1; fi
if ! grep -q -- '--init-checkpoint' ext/ms-pred/src/ms_pred/glacier/train_joint.py 2>/dev/null; then
  echo "ext/ms-pred has no --init-checkpoint: apply repro/ms-pred-casmi.patch"; bad=1
fi
if ! command -v nvidia-smi > /dev/null; then echo "warning: no nvidia-smi on PATH; the GPU steps will fail"; fi
if [ "$bad" != 0 ]; then echo "preflight failed"; exit 1; fi
echo "preflight ok: $ROOT"
