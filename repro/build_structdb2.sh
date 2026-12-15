#!/usr/bin/env bash
# Rebuild of the deployed candidate database: work/structdb2, assembled as kaggle/ds_structdb2, published as the Kaggle dataset
# casmi26-structdb. It holds the exact commands, in order, that built the table on 2026-10-23. "# L1234" is the line of the session
# transcript (work/keep_out/transcript_1101.jsonl.gz, uncompressed) where the command ran.
#
# Usage. Run it only in a fresh root, never in the tree that holds the deployed table:
#   F=/path/to/fresh; O=/path/to/original/checkout
#   mkdir -p "$F/data/external" "$F/kaggle" "$F/work"
#   ln -s "$O/.venv" "$O/.venv_kg" "$O/.venv_msp" "$F/"
#   ln -s "$O/src_v7_bak_20261024" "$F/src"
#   ln -s "$O/data/comp" "$F/data/comp"
#   ln -s "$O/data/external/pubchem" "$O/data/external/coconut" "$F/data/external/"
#   CASMI_LOCK="$O/work/.stageb.lock" bash repro/build_structdb2.sh "$F"
# The root comes from the first argument, else CASMI_ROOT, else the current directory. Set CASMI_LOCK to the lock of the machine's
# running work; the default is work/.stageb.lock under the root, which protects nothing if other jobs lock elsewhere.
# Needs about 25 GB of free disk. Time: minutes up to step 6, then 5.6 h for MACCS and 55 min for NP-likeness (the 10-23 durations).
#
# Raw inputs (repro/structdb2.manifest.tsv, role input, gives their sha256; the preflight below checks them):
#   data/comp/train.parquet                  competition data
#   data/external/pubchem/CID-*.gz           https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/, fetched 2026-10-23 (L820), file dates
#                                            2026-10-22 except CID-PMID.gz (2025-08-29). The site is replaced over time, so this snapshot
#                                            may no longer be downloadable; without it the table cannot be rebuilt.
#   data/external/coconut/coconut_csv-10-2026.csv   from https://coconut.s3.uni-jena.de/prod/downloads/2026-10/coconut_csv-10-2026.zip (L845)
#
# The script stops if any output exists, because here that causes silent damage: column files in work/structdb2 are hard links into
# kaggle/ds_structdb2, so np.save would overwrite both through one name; prep_pubchem_2.py silently reuses an existing ikmap; and
# precompute_* silently reuses existing part files.
#
# Source tree. src/ must be the build-time tree: src_v7_bak_20261024 is the one tree holding all twelve pinned files, and it must be
# named src because prep_structures.py, prep_spectra.py and prep_meta2.py do sys.path.insert(0, 'src').
# Do not substitute src_v13t. Its chem_utils.py carries the 2026-10-25 parse_formula fix, which moves 11 additions to their true
# masses and adds one structure, so the table gains a row and row numbers shift. The deployed table has the build-time masses
# (for example C12H14N2+2 at 466.177, true mass 186.116). See repro/_proof/structdb/link_rows.log.
# prep_meta2.py ran at 03:36 with the chem_utils of 03:30, before the formula_mass edit of 04:13 pinned here. Both give the same
# M_true on every training formula, which link_rows.log confirms. train_meta2.parquet is built by the same commands either way.
#
# What a rebuild can match. The row order inside equal masses cannot be reproduced. prep_pubchem_2.py aggregates with group_by without
# maintain_order, and the sort after it keeps the order that gives. That order changes from one process to the next on identical input,
# even on one thread, which points to a hash seed drawn per process (repro/_proof/structdb/tie_order.log). Isomers share a mass, so
# this reaches nearly every row. A rebuild will therefore not be byte identical on 20 of the 23 columns, and no thread setting changes
# that. Step 9 compares those 20 row for row through row_sha256; see repro/structdb2_manifest.py. mono.npy, f_in_pc.npy and
# formula_vocab.txt do not depend on that order and must match byte for byte.
# Anything that stores row numbers of this table (db_idx in feature tables) is valid only for the deployed order, so use the published
# dataset for chains that depend on it.
# This script has not been run as a whole. The evidence behind it is in repro/_proof/structdb/.
#
# Do not use package_kaggle.py --what structdb for this table: it links the older work/structdb (86.4 M rows) into kaggle/ds_structdb.
# prep_pubchem_specsrc.py and prep_pubchem_vendor.py match the same glob but are not on this chain.

set -euo pipefail

ROOT=$(cd "${1:-${CASMI_ROOT:-$PWD}}" && pwd -P)
REPRO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
MANIFEST="$REPRO/structdb2.manifest.tsv"
TOOL="$REPRO/structdb2_manifest.py"
cd "$ROOT"

step() { printf '\n== %s  %s\n' "$(date '+%F %T')" "$*"; }

need_mem() {  # need_mem GiB: stop unless MemAvailable covers the step
  local have
  have=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
  if [ "$have" -lt "$1" ]; then
    echo "MemAvailable ${have} GiB is below the ${1} GiB this step needs; stopping" >&2
    exit 1
  fi
}

gate() {  # gate PATH...: row counts against the manifest
  .venv/bin/python -I "$TOOL" --root "$ROOT" --manifest "$MANIFEST" --gate "$@"
}

# ---- Preflight: all of this runs before anything is written.
for f in work/structdb2 kaggle/ds_structdb2 \
         work/train_meta.parquet work/train_structures.parquet work/spec_mz.npy work/spec_int.npy work/spec_off.npy work/train_meta2.parquet \
         work/pc_n_pmid.parquet work/pc_n_sid.parquet work/pc_n_syn.parquet work/pc_parent.parquet work/pc_n_patent.parquet \
         work/pubchem_filtered2.parquet work/pc_ikmap2.parquet work/pubchem_ik14_2.parquet; do
  if [ -e "$f" ]; then
    echo "refusing to run: $ROOT/$f exists; use a fresh root (see the header)" >&2
    exit 1
  fi
done

# The build-time code. Each file's mtime matches the transcript line that last wrote it.
sha256sum --quiet -c - <<'EOF'
5b1f77ce39ea1c314cb2dbbc1e951fad52ffdd48ef96ea443e2b75d1addf0947  src/eda_meta.py
7600d08e9e371f06f04209a8bfe663336966d40a771b6c788f6c2ed6e2d8ca01  src/metric.py
025481e5489cef96152c6d8f131469e4fdb5b8a2773e18a15887f11f97068706  src/prep_structures.py
47fa9d5793dde76226b67db048388f12c31d8ee88e29f3092170c2ab2dc34ee0  src/prep_spectra.py
67908aab4e3cd0cdb0723f6678a0937852e60ec8183dd50f9a81418f8468a7b5  src/prep_meta2.py
bfdba6d0e5b27ee0729ae21b96d34b8d900344fd1b1d9e53c3a2880f69ead3c4  src/chem_utils.py
e37879d902e23651491eec7bd8fa506cb2a1a01639447178546312893197e55f  src/prep_pubchem_counts.py
527e2342c4a6bd1bba6c9550aa7f59fbc4a060ee2635fc7c468f03fbc422ad9b  src/prep_pubchem_1.py
38d751749a18289b1953ef36a0ab46b813942a84f2b61ec3833d6812d0fd05b8  src/prep_pubchem_2.py
b3478f2eae13cbfaa734d6d05fb37968940c480d65e12ea09872910ea365d2b9  src/build_structdb2.py
7fea5ab452216db1c5efcb45eec11b927c7607bcc890c2f4476de08ef590e6c3  src/precompute_maccs.py
ff755f4dd19b62907d457a360576d21e83851d101579a16f958974b007897d7a  src/precompute_npl.py
EOF

# Environments as of 2026-10-23: RDKit decides f_maccs and f_npl, polars wrote the parquet files (footers name 2.0.0).
.venv/bin/python -I -c '
import rdkit, polars, numpy, pandas, pyarrow
v = (rdkit.__version__, polars.__version__, numpy.__version__, pandas.__version__, pyarrow.__version__)
assert v == ("2026.03.3", "2.0.0", "2.5.4", "3.1.0", "26.0.0"), v'
.venv_kg/bin/python -I -c '
import rdkit, numpy
v = (rdkit.__version__, numpy.__version__)
assert v == ("2026.03.3", "2.1.3"), v'
.venv_msp/bin/python -I -c '
import rdkit, numpy
v = (rdkit.__version__, numpy.__version__)
assert v == ("2026.03.3", "2.1.3"), v'

# The exact inputs. An upstream file that changed gives a different table, so a mismatch stops here.
# prep_pubchem_counts.py and prep_pubchem_2.py skip a missing synonym or patent file without an error, which this also prevents.
awk -F'\t' '$1 == "input" {print $7 "  " $2}' "$MANIFEST" | sha256sum --quiet -c -

# Heavy from here on: one lock around the whole chain, held until the script exits.
mkdir -p work kaggle
LOCK="${CASMI_LOCK:-$ROOT/work/.stageb.lock}"
exec 9>>"$LOCK"
flock 9

# ---- Step 1. Training metadata. build_structdb2.py reads work/train_meta2.parquet; prep_meta2.py needs the other three first.
step 'step 1 of 9: training metadata'
need_mem 12
.venv/bin/python -I src/eda_meta.py 2>&1 | tee work/eda_meta.txt # L691
.venv/bin/python -I src/prep_structures.py # L792
.venv/bin/python -I src/prep_spectra.py # L873
.venv/bin/python -I src/prep_meta2.py # L880
gate work/train_meta.parquet work/train_structures.parquet work/spec_mz.npy work/spec_int.npy work/spec_off.npy work/train_meta2.parquet

# ---- Step 2. Popularity counts per CID and the salt-to-parent map. Must precede step 4, which reads them.
# Three calls because the downloads finished one after the other (L820, L1432); the script writes one file per name, independently.
step 'step 2 of 9: PubChem counts'
need_mem 12
.venv/bin/python -I src/prep_pubchem_counts.py pmid sid # L1066
.venv/bin/python -I src/prep_pubchem_counts.py syn parent # L1265
.venv/bin/python -I src/prep_pubchem_counts.py patent # L1511
gate work/pc_n_pmid.parquet work/pc_n_sid.parquet work/pc_n_syn.parquet work/pc_parent.parquet work/pc_n_patent.parquet

# ---- Step 3. Mass and formula filter, SMILES join. The output path is required: the default names the older table.
step 'step 3 of 9: PubChem filter'
need_mem 36
.venv/bin/python -I src/prep_pubchem_1.py work/pubchem_filtered2.parquet # L4474
gate work/pubchem_filtered2.parquet

# ---- Step 4. CID to ik14, aggregation per ik14, lowest CID as representative. All three paths are required: with defaults this
# step would read the older filter and any existing work/pc_ikmap.parquet. The row order of its output is where determinism ends.
step 'step 4 of 9: aggregate per ik14'
need_mem 36
.venv/bin/python -I src/prep_pubchem_2.py work/pubchem_filtered2.parquet work/pc_ikmap2.parquet work/pubchem_ik14_2.parquet # L4487
gate work/pc_ikmap2.parquet work/pubchem_ik14_2.parquet

# ---- Step 5. Merge COCONUT and training structures, write the column files. Recorded peak 32.5 GB RSS, 60 s (L4622). It printed
# pubchem rows 90357405, additions 44259, done 90401664 rows.
step 'step 5 of 9: build the table'
need_mem 36
.venv/bin/python -I src/build_structdb2.py work/pubchem_ik14_2.parquet work/structdb2 # L4621
# Stop here, not after the six hours of steps 7 and 8, if the table is wrong: a wrong parser or input changes these three files.
gate work/structdb2/mono.npy work/structdb2/ik14.npy
awk -F'\t' '$1 == "deployed" && $9 == "byte" {print $7 "  " $2}' "$MANIFEST" | sha256sum --quiet -c -

# ---- Step 6. Kaggle assembly: hard links, then the metadata. The links must come before steps 7 and 8, because this glob cannot take
# the maccs_parts and npl_parts directories those steps create. No file is changed here.
# L4639 copied the metadata from kaggle/ds_structdb; a fresh root has no such directory, so it is written out and checked at step 9.
step 'step 6 of 9: Kaggle assembly'
mkdir -p kaggle/ds_structdb2
( cd kaggle/ds_structdb2
  for f in "$ROOT"/work/structdb2/*; do ln -f "$f" . 2>/dev/null || cp "$f" .; done # L4639
)
cat > kaggle/ds_structdb2/dataset-metadata.json <<'EOF'
{
  "title": "casmi26-structdb",
  "id": "aliozanmemetoglu/casmi26-structdb",
  "licenses": [{"name": "other"}],
  "description": "Mass-sorted candidate structure DB (PubChem subset + COCONUT + CASMI26 train structures) with per-structure popularity counts. PubChem data courtesy of NCBI; COCONUT CC0."
}
EOF

# ---- Step 7. MACCS keys, .venv_kg, 4 workers. L5168 ran this under nohup in the background; here it runs in the foreground.
step 'step 7 of 9: MACCS keys'
need_mem 8
nice -n 15 .venv_kg/bin/python -I src/precompute_maccs.py work/structdb2 4 > work/maccs.log 2>&1 # L5168
ln -f work/structdb2/f_maccs.npy kaggle/ds_structdb2/f_maccs.npy # L8211

# ---- Step 8. NP-likeness, .venv_msp, 5 workers. L8627 ran this under nohup in the background; here it runs in the foreground.
step 'step 8 of 9: NP-likeness'
need_mem 8
nice -n 15 .venv_msp/bin/python -I src/precompute_npl.py work/structdb2 5 > work/npl.log 2>&1 # L8627
ln -f work/structdb2/f_npl.npy kaggle/ds_structdb2/f_npl.npy # L8975

# ---- Step 9. Verdict: each deployed file must meet its match_on in the manifest. Non-zero exit if any does not.
step 'step 9 of 9: compare with the manifest'
need_mem 10
.venv/bin/python -I "$TOOL" --root "$ROOT" --manifest "$MANIFEST" --check

# Upload is deliberately not part of this script. Each stage of the dataset was published as one version on 2026-10-23:
#   .venv/bin/kaggle datasets version -p kaggle/ds_structdb2 -m "v2: keep net-neutral charge-separated structures (nitro, N-oxide); +4.0M PubChem" -q   (L4639)
#   .venv/bin/kaggle datasets version -p kaggle/ds_structdb2 -m "add precomputed packed MACCS keys (f_maccs.npy; verified identical to live RDKit MACCS)"   (L8223)
#   .venv/bin/kaggle datasets version -p kaggle/ds_structdb2 -m "add NP-likeness (Ertl, RDKit Contrib NP_Score) for every structure (f_npl.npy)"   (L8975)
