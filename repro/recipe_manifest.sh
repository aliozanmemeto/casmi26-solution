#!/usr/bin/env bash
# repro/recipe_manifest.sh: md5 manifests of a submitted kernel and of the local copies of the datasets it mounts, and the check of a
# tree against them. Written 2026-11-06 for the v13tabra recipe (docs/REPRO_1101.md, section "Current best recipe").
#
# Usage: repro/recipe_manifest.sh write KERNEL   write repro/manifests/<folder>.tsv for the kernel folder and for every dataset folder
#                                                the kernel mounts. Never overwrites: a folder whose manifest exists is skipped.
#        repro/recipe_manifest.sh check KERNEL   exit 0 only when every file of the kernel and of its datasets exists with the listed
#                                                bytes and md5, and no folder holds a file its manifest does not list.
#        QUICK=1 ... check KERNEL                the same, but files over 64 MiB are checked by size only.
# KERNEL is a folder under kaggle/: sub_v13tabra (the submitted best recipe) or sub_v13tabrf (pending FPS kernel, not submitted).
# (2026-11-07) Also sub_v13tabrfs, the pending S1b kernel (overlay casmi26-v13te = kaggle/ds_v13te), not submitted.
# (2026-11-08) Also sub_v13tabrfg, the L5p kernel (overlay casmi26-v13tg = kaggle/ds_v13tg), submitted 2026-11-08: the current best recipe.
# The root is env CASMI_ROOT, else the current directory.
#
# Reads only. Files over 64 MiB are read with O_DIRECT (dd iflag=direct), so the page cache of other jobs is not evicted.
# Run it as: nice -n 15 ionice -c3 bash repro/recipe_manifest.sh ...
# Left out on purpose: __pycache__ folders, *.pyc and numba caches (*.nbi, *.nbc). Local test runs write them into
# kaggle/ds_models13_v13t/code; they are not part of the recipe, and an upload of that folder must leave them out.
# Third-party datasets (metric/rdkit-2026-3-3-wheel) have no local folder: the kernel manifest names them only.
#
# Manifest format: '#' comment lines, then md5 <TAB> bytes <TAB> path from the root, sorted by path (LC_ALL=C). The '# digest' line is
# the md5 of the folder's sorted "md5  relative-path" lines: compute the same over a fresh download of the dataset version to compare.
set -euo pipefail
ROOT=$(cd "${CASMI_ROOT:-$PWD}" && pwd)
cd "$ROOT"
M=repro/manifests
declare -A FOLDER=([casmi26-structdb]=kaggle/ds_structdb2 [casmi26-lib10]=kaggle/ds_lib10 [casmi26-models13t]=kaggle/ds_models13_v13t
  [casmi26-wheels]=kaggle/ds_wheels [casmi26-dreams]=kaggle/ds_dreams [casmi26-parentrr]=kaggle/ds_parentrr [casmi26-v13tb]=kaggle/ds_v13tb
  [casmi26-v13td]=kaggle/ds_v13td [casmi26-v13te]=kaggle/ds_v13te [casmi26-v13tg]=kaggle/ds_v13tg)

hash1() {   # hash1 FILE: md5 of FILE
  if [ "$(stat -c %s "$1")" -gt 67108864 ]; then dd if="$1" iflag=direct bs=8M status=none | md5sum | cut -d' ' -f1
  else md5sum < "$1" | cut -d' ' -f1; fi
}
files_of() {   # files_of DIR: the recipe files of DIR, sorted
  find "$1" -type f -not -path '*/__pycache__/*' -not -name '*.pyc' -not -name '*.nbi' -not -name '*.nbc' | LC_ALL=C sort
}
own_datasets() { grep -o '"aliozanmemetoglu/casmi26-[^"]*"' "kaggle/$1/kernel-metadata.json" | tr -d '"' | cut -d/ -f2 | grep -v '^casmi26-sub-' || true; }
other_datasets() {
  sed -n '/"dataset_sources"/,/\]/p' "kaggle/$1/kernel-metadata.json" | grep -o '"[^"]*/[^"]*"' | tr -d '"' | grep -v '^aliozanmemetoglu/' || true
}
digest_of() {   # digest_of MANIFEST DIR
  grep -v '^#' "$1" | awk -F'\t' -v n=$(( ${#2} + 2 )) '{print $1 "  " substr($3, n)}' | md5sum | cut -d' ' -f1
}

write_folder() {   # write_folder DIR ROLE
  local d=$1 role=$2 out tmp f n bytes dg
  out=$M/$(basename "$d").tsv
  if [ -e "$out" ]; then echo "kept $out (exists)"; return 0; fi
  [ -d "$d" ] || { echo "missing folder $d" >&2; return 1; }
  mkdir -p "$M"; tmp=$(mktemp "$M/.tmp.XXXXXX")
  while IFS= read -r f; do printf '%s\t%s\t%s\n' "$(hash1 "$f")" "$(stat -c %s "$f")" "$f"; done < <(files_of "$d") > "$tmp"
  n=$(wc -l < "$tmp"); bytes=$(awk -F'\t' '{s += $2} END {printf "%.0f", s}' "$tmp")
  dg=$(digest_of "$tmp" "$d")
  { echo "# $d ($role): md5 manifest written $(date '+%F %T %Z') by repro/recipe_manifest.sh"
    echo "# digest $dg files $n bytes $bytes"
    cat "$tmp"; } > "$out"
  rm -f "$tmp"
  echo "wrote $out: $n files, $bytes bytes, digest $dg"
}

check_folder() {   # check_folder DIR: compare DIR with its manifest; prints one line, returns 1 on any difference
  local d=$1 man bad=0 f m s got listed
  man=$M/$(basename "$d").tsv
  if [ ! -e "$man" ]; then echo "FAIL $d: no manifest $man"; return 1; fi
  listed=$(mktemp); grep -v '^#' "$man" | cut -f3 > "$listed"
  while IFS=$'\t' read -r m s f; do
    if [ ! -f "$f" ]; then echo "  missing $f"; bad=1; continue; fi
    if [ "$(stat -c %s "$f")" != "$s" ]; then echo "  size differs $f"; bad=1; continue; fi
    if [ "${QUICK:-0}" = 1 ] && [ "$s" -gt 67108864 ]; then continue; fi
    got=$(hash1 "$f"); if [ "$got" != "$m" ]; then echo "  md5 differs $f"; bad=1; fi
  done < <(grep -v '^#' "$man")
  while IFS= read -r f; do
    if ! grep -qxF "$f" "$listed"; then echo "  not in the manifest: $f"; bad=1; fi
  done < <(files_of "$d")
  rm -f "$listed"
  if [ "$bad" = 0 ]; then echo "ok   $d: $(grep -v '^#' "$man" | wc -l) files, $(sed -n 's/^# digest \([0-9a-f]*\).*/digest \1/p' "$man")"; else echo "FAIL $d"; fi
  return $bad
}

cmd=${1:?usage: recipe_manifest.sh write|check KERNEL}
K=${2:?usage: recipe_manifest.sh write|check KERNEL}
[ -f "kaggle/$K/kernel-metadata.json" ] || { echo "no kaggle/$K/kernel-metadata.json" >&2; exit 2; }
DS=$(own_datasets "$K")
for s in $DS; do [ -n "${FOLDER[$s]:-}" ] || { echo "no local folder known for dataset $s" >&2; exit 2; }; done
case "$cmd" in
  write)
    write_folder "kaggle/$K" "kernel"
    for s in $DS; do write_folder "${FOLDER[$s]}" "dataset aliozanmemetoglu/$s"; done
    ;;
  check)
    rc=0
    check_folder "kaggle/$K" || rc=1
    for s in $DS; do check_folder "${FOLDER[$s]}" || rc=1; done
    for o in $(other_datasets "$K"); do echo "note $o: third-party dataset, no local copy, not checked"; done
    if [ "$rc" = 0 ]; then echo "RECIPE_MANIFEST_OK $K"; else echo "RECIPE_MANIFEST_FAIL $K"; fi
    exit $rc
    ;;
  *) echo "unknown command $cmd" >&2; exit 2 ;;
esac
