#!/usr/bin/env bash
# Write work/hn2_cid_ik14.tsv (CID, first 14 characters of the InChIKey) for the hard-negative CIDs by streaming PubChem's
# CID-InChI-Key.gz once. Second of three steps behind work/hn2_ik14_hash.npy; see repro/prep_hn2_cids.py.
#
# Origin: the awk command at session transcript line 15981 (2026-10-24 17:34:22 CEST). src_v10r/prep_hn_ik14.py:30-32 keeps it as a
# comment only. The awk program is unchanged. New: the paths, the overwrite guard, the temporary file, and the check of zcat's exit
# status, because a truncated download would otherwise pass as a short table.
#
# Usage: repro/prep_hn2_cid_ik14.sh [root]
#   root defaults to env CASMI_ROOT, else the current directory.
#   Env overrides: CIDS (default <root>/work/hn2_cids.txt), GZ (<root>/data/external/pubchem/CID-InChI-Key.gz),
#   OUT (<root>/work/hn2_cid_ik14.tsv). An existing OUT is never replaced.
#
# PubChem replaces this file between releases, so the result is tied to the snapshot. The one used here came from
# https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/ on 2026-10-23, server date 2026-10-22, md5 f08f527a8ddc818bd78a44b14f5aab5b.
# Expected output: 7119099 rows in the order of the PubChem file, md5 caf42a689e80ae4df4fc912001d8901c.
set -euo pipefail

ROOT=$(cd "${1:-${CASMI_ROOT:-$PWD}}" && pwd)
CIDS=${CIDS:-$ROOT/work/hn2_cids.txt}
GZ=${GZ:-$ROOT/data/external/pubchem/CID-InChI-Key.gz}
OUT=${OUT:-$ROOT/work/hn2_cid_ik14.tsv}

[ -s "$CIDS" ] || { echo "missing or empty: $CIDS" >&2; exit 1; }
[ -s "$GZ" ] || { echo "missing or empty: $GZ" >&2; exit 1; }
[ ! -e "$OUT" ] || { echo "refusing to overwrite $OUT (set OUT elsewhere)" >&2; exit 1; }

TMP="$OUT.partial.$$"
trap 'rm -f "$TMP"' EXIT
awk -F'\t' 'NR==FNR {want[$1]=1; next} ($1 in want) {print $1"\t"substr($3,1,14)}' "$CIDS" <(zcat "$GZ") > "$TMP"
wait $!
mv "$TMP" "$OUT"
wc -l "$OUT"
