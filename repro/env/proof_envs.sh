#!/usr/bin/env bash
# Rerun everything the envs job produced and compare with the recorded files.
#
# Usage: proof_envs.sh [ROOT]
#   ROOT: first argument, else env CASMI_ROOT, else the current working directory.
#
# Writes to repro/_proof/envs/ and ends with RESULT.txt. Light: under 1 GB of RAM. It took
# 5 minutes on a heavily loaded machine, with one Python process at a time. Needs network for GitHub in the
# patch check. For the rebuild proofs see rebuild_proof.sh.
set -uo pipefail

ROOT="$(cd "${1:-${CASMI_ROOT:-$PWD}}" && pwd)"
cd "$ROOT"
P=repro/_proof/envs
PY=.venv/bin/python
OUT="$P/RESULT.txt"
mkdir -p "$P/freeze_rerun" "$P/patch_rerun" "$P/manifests"
: > "$OUT"
FAILED=0

say() { echo "$*" | tee -a "$OUT"; }
same() {  # same LABEL A B
  if cmp -s "$2" "$3"; then say "byte-identical  $1  sha256 $(sha256sum "$2" | cut -c1-16)"
  else say "DIFFERENT       $1"; FAILED=$((FAILED + 1)); fi
}

say "proof_envs started $(date '+%Y-%m-%d %H:%M:%S %Z')"

$PY -I repro/env/freeze_envs.py "$ROOT" --out "$P/freeze_rerun" > /dev/null
for f in freeze_.venv.txt freeze_.venv_kg.txt freeze_.venv_msp.txt versions.json install_history.tsv; do
  same "rerun $f" "$P/freeze_rerun/$f" "repro/env/$f"
done

$PY -I repro/env/parquet_footers.py "$ROOT" --out "$P/parquet_footers_rerun.tsv"
same "rerun parquet_footers.tsv" "$P/parquet_footers_rerun.tsv" repro/env/parquet_footers.tsv

$PY -I repro/env/export_ms_pred_patch.py "$ROOT" --out "$P/patch_rerun/ms-pred-casmi.patch" \
  --blobs "$P/patch_rerun/ms_pred_patch_blobs.tsv" > /dev/null
same "rerun ms-pred-casmi.patch" "$P/patch_rerun/ms-pred-casmi.patch" repro/ms-pred-casmi.patch
same "rerun ms_pred_patch_blobs.tsv" "$P/patch_rerun/ms_pred_patch_blobs.tsv" repro/env/ms_pred_patch_blobs.tsv
say "git rev-parse HEAD in ext/ms-pred: $(GIT_OPTIONAL_LOCKS=0 git -C ext/ms-pred rev-parse HEAD)"

if $PY -I repro/env/verify_ms_pred_patch.py "$ROOT" --work "$P/patch" > "$P/patch_verify.log" 2>&1; then
  say "patch vs public commit: $(tail -1 "$P/patch_verify.log")"
else
  say "PATCH CHECK FAILED: $(tail -1 "$P/patch_verify.log")"; FAILED=$((FAILED + 1))
fi

if $PY -I repro/env/check_step_env.py "$ROOT" > "$P/step_env_check.log" 2>&1; then
  say "step_env.tsv: $(tail -1 "$P/step_env_check.log")"
else
  say "STEP TABLE FAILED: $(tail -1 "$P/step_env_check.log")"; FAILED=$((FAILED + 1))
fi

same "licences/DreaMS.LICENSE vs ext/DreaMS/LICENSE" repro/licences/DreaMS.LICENSE ext/DreaMS/LICENSE
same "licences/ms-pred.LICENSE vs ext/ms-pred/LICENSE" repro/licences/ms-pred.LICENSE ext/ms-pred/LICENSE

for e in .venv .venv_kg .venv_msp; do
  $PY -I repro/env/tree_manifest.py "$e" "$P/manifests/recheck_$e.tsv" > /dev/null
  same "live $e tree manifest vs recorded" "$P/manifests/recheck_$e.tsv" "$P/manifests/orig_$e.tsv"
done
(cd "$P/manifests" && sha256sum "recheck_.venv.tsv" "recheck_.venv_kg.tsv" "recheck_.venv_msp.tsv") \
  | sed -E 's/recheck_//; s/\.tsv$//' > "$P/tree_manifest_rerun.sha256"
same "rerun tree_manifest.sha256" "$P/tree_manifest_rerun.sha256" repro/env/tree_manifest.sha256

say "proof_envs finished $(date '+%Y-%m-%d %H:%M:%S %Z'), $FAILED failed"
exit $((FAILED > 0))
