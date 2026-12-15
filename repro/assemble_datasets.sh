#!/usr/bin/env bash
# repro/assemble_datasets.sh: build the Kaggle dataset folders of the deployed set from finished work/ files, and compare a rebuilt tree
# with the deployed one. No upload: `kaggle datasets create -p <folder>` stays a manual step.
#
# Usage: repro/assemble_datasets.sh structdb2|dreams|wheels|meta|parentrr|v13tb
#        repro/assemble_datasets.sh v13td      PENDING FPS overlay (2026-11-06): ds_v13tb plus repro/overlays/v13td_fps.patch; run by
#                                              rebuild_all.sh only with FPS_SHIPPED=1, i.e. once kaggle/sub_v13tabrf is submitted
#        repro/assemble_datasets.sh v13te      PENDING S1b overlay (2026-11-07): ds_v13td (step P01) plus repro/overlays/v13te_s1b.patch and
#                                              repro/overlays/v13te_prefetchd.py; run by rebuild_all.sh only with S1B_SHIPPED=1, i.e. once
#                                              kaggle/sub_v13tabrfs is submitted
#        repro/assemble_datasets.sh v13tg      L5p overlay (2026-11-08): ds_v13te (step P03) plus repro/overlays/v13tg_l5p.patch on
#                                              parent_rerank.py; run by rebuild_all.sh with L5P_SHIPPED=1, the default since kaggle/sub_v13tabrfg
#                                              was submitted (2026-11-08)
#        repro/assemble_datasets.sh compare [REF_ROOT]
# The root is env CASMI_ROOT, else the current directory. Nothing is overwritten: a command stops if its target file exists.
#
# Origin of each command, all inline until now (session transcript lines):
#   structdb2  L4639, then L8211 and L8975 for f_maccs and f_npl. *_parts folders stay out.
#   dreams     L7437                        wheels  L2504, L2510, L4836
#   parentrr   L69845                       v13tb   L70563
#   v13td      2026-11-06, workflow fps-ship-gate wf_f5b3f722-eba (work/fpsship_1106): ds_v13tb with the FPS step added to
#              kaggle_infer.py (281 added lines, none removed; md5 b06ab735). The patch against src_v13tb/kaggle_infer.py is
#              repro/overlays/v13td_fps.patch, proved to give the same bytes on 2026-11-06 (work/repro_1106/update).
#   v13te      2026-11-07, workflows s1-prefetch-build wf_0ae0bd0e-b9a and s1-robustness-fold wf_e199eed8-907, then the S1b read-size fix
#              (work/s1_1106, work/s1fold_1107, work/s1b_1107): ds_v13td with kaggle_infer.py b06ab735 -> 25574f0c (the S1 prefetch hooks
#              behind CASMI_STRUCTDB_PREFETCH, fold F2-F6 and the review fix; 126 added lines, 16 removed) and the new file prefetchd.py d2ce4131
#              (the S1b daemon). The patch against kaggle/ds_v13td/kaggle_infer.py is repro/overlays/v13te_s1b.patch and prefetchd.py ships whole
#              as repro/overlays/v13te_prefetchd.py (md5s in repro/overlays/v13te_s1b.md5); proved to give the same bytes on 2026-11-07
#              (work/repro_s1b).
#   v13tg      2026-11-07, workflow l5p-build-1107 wf_c4ae9615-ff3 (work/l5p/code/k3_build.sh, gate K3; K3R_PASS in work/l5p/ship): ds_v13te
#              with parent_rerank.py d108eeed -> 1b2e1b2b (the L5p ONTOP branch behind CASMI_PARENT_ONTOP; 296 added lines, none removed; source
#              work/l5p/code/parent_rerank.py). The patch against kaggle/ds_v13te/parent_rerank.py is repro/overlays/v13tg_l5p.patch (md5s in
#              repro/overlays/v13tg_l5p.md5); proved to give the same bytes on 2026-11-08 (work/repro_l5p).
#   meta       the metadata files of kaggle/ds_lib10 and kaggle/ds_models13_v13t, written by hand
set -euo pipefail
ROOT=$(cd "${CASMI_ROOT:-$PWD}" && pwd)
cd "$ROOT"

fresh() {   # fresh FILE: stop if FILE exists, else make its folder
  if [ -e "$1" ]; then echo "refusing to overwrite $1" >&2; exit 1; fi
  mkdir -p "$(dirname "$1")"
}
link() {    # link SRC DST: hard link, or a copy across file systems
  fresh "$2"
  ln "$1" "$2" 2>/dev/null || cp "$1" "$2"
}
copy() {    # copy SRC DST
  fresh "$2"
  cp "$1" "$2"
}

cmd=${1:?usage: assemble_datasets.sh structdb2|dreams|wheels|meta|parentrr|v13tb|v13td|v13te|v13tg|compare [REF_ROOT]}
case "$cmd" in
  structdb2)
    d=kaggle/ds_structdb2
    for f in work/structdb2/*; do
      if [ -f "$f" ]; then link "$f" "$d/$(basename "$f")"; fi
    done
    fresh "$d/dataset-metadata.json"
    cat > "$d/dataset-metadata.json" <<'JSON'
{
  "title": "casmi26-structdb",
  "id": "aliozanmemetoglu/casmi26-structdb",
  "licenses": [{"name": "other"}],
  "description": "Mass-sorted candidate structure DB (PubChem subset + COCONUT + CASMI26 train structures) with per-structure popularity counts. PubChem data courtesy of NCBI; COCONUT CC0."
}
JSON
    ;;
  dreams)
    d=kaggle/ds_dreams
    link work/dreams_lib.npy "$d/dreams_lib.npy"
    fresh "$d/dataset-metadata.json"
    cat > "$d/dataset-metadata.json" <<'JSON'
{"title": "casmi26-dreams", "id": "aliozanmemetoglu/casmi26-dreams", "licenses": [{"name": "CC-BY-4.0"}],
 "description": "DreaMS embeddings (Bushuiev et al. 2025, CC BY 4.0 weights, Zenodo 10997887) of the CASMI 2026 training-library spectra (float16, L2-normalised), computed with our inference port."}
JSON
    ;;
  wheels)
    d=kaggle/ds_wheels
    fresh "$d/dataset-metadata.json"
    cd "$d"
    P=../../.venv_msp/bin/python
    $P -m pip download --no-deps --only-binary=:all: --python-version 3.13 --platform manylinux2014_x86_64 --platform manylinux_2_28_x86_64 --platform linux_x86_64 \
      linsatnet==0.1.3 cairosvg==2.9.1 cairocffi==1.7.1 cssselect2==0.10.1 tinycss2==1.5.1 webencodings==0.6.1 defusedxml==0.7.1 pubchempy==1.0.5 \
      easydict==1.13 appdirs==1.4.4 async-timeout==5.0.1
    $P -m pip download --no-deps --python-version 3.13 --platform linux_x86_64 --only-binary=:all: 'torch_scatter==2.1.2+pt211cu128' -f https://data.pyg.org/whl/torch-2.11.0+cu128.html
    # pygmtools has no cp313 wheel on PyPI. It was built from the git head of 2026-10-23, and that commit was not recorded: see repro/fetch_inputs.md.
    $P -m pip wheel --no-deps -w . 'git+https://github.com/Thinklab-SJTU/pygmtools.git'
    cat > dataset-metadata.json <<'JSON'
{
  "title": "casmi26-wheels",
  "id": "aliozanmemetoglu/casmi26-wheels",
  "licenses": [{"name": "other"}],
  "description": "Offline wheels for GLACIER inference on Kaggle (torch_scatter pt211cu128 cp313, pygmtools, LinSATNet and helpers). Upstream licenses apply."
}
JSON
    ;;
  meta)
    fresh kaggle/ds_lib10/dataset-metadata.json
    echo '{"title": "casmi26-lib10", "id": "aliozanmemetoglu/casmi26-lib10", "licenses": [{"name": "other"}]}' > kaggle/ds_lib10/dataset-metadata.json
    fresh kaggle/ds_models13_v13t/dataset-metadata.json
    echo '{"title": "casmi26-models13t", "id": "aliozanmemetoglu/casmi26-models13t", "licenses": [{"name": "other"}]}' > kaggle/ds_models13_v13t/dataset-metadata.json
    ;;
  parentrr)
    d=kaggle/ds_parentrr
    for f in src_v13tp/kaggle_infer.py src_v13tp/parent_rerank.py work/pg_1101/model/lgb.txt work/pg_1101/model/features.json; do copy "$f" "$d/$(basename "$f")"; done
    fresh "$d/dataset-metadata.json"
    echo '{"title": "casmi26-parentrr", "id": "aliozanmemetoglu/casmi26-parentrr", "licenses": [{"name": "other"}]}' > "$d/dataset-metadata.json"
    ;;
  v13tb)
    d=kaggle/ds_v13tb
    for f in src_v13tb/kaggle_infer.py src_v13tb/parent_rerank.py work/pg_1101/model/lgb.txt work/pg_1101/model/features.json; do copy "$f" "$d/$(basename "$f")"; done
    for a in c63m r800l sig2; do
      for f in features.json lgb_seed0.txt lgb_seed1.txt lgb_seed2.txt; do copy "work/sb_final/$a/$f" "$d/blend/$a/$f"; done
    done
    fresh "$d/dataset-metadata.json"
    echo '{"title": "casmi26-v13tb", "id": "aliozanmemetoglu/casmi26-v13tb", "licenses": [{"name": "other"}]}' > "$d/dataset-metadata.json"
    ;;
  v13td)
    # PENDING until kaggle/sub_v13tabrf is submitted (docs/REPRO_1101.md, section "Pending: FPS"). Same files as v13tb except
    # kaggle_infer.py (src_v13tb/kaggle_infer.py plus the FPS patch, md5 pinned) and the metadata.
    d=kaggle/ds_v13td
    fresh "$d/kaggle_infer.py"
    patch --no-backup-if-mismatch -s -o "$d/kaggle_infer.py" src_v13tb/kaggle_infer.py < repro/overlays/v13td_fps.patch
    got=$(md5sum < "$d/kaggle_infer.py" | cut -d' ' -f1)
    if [ "$got" != b06ab73573fad2b97638709d6d679051 ]; then echo "$d/kaggle_infer.py md5 $got, expected b06ab735: patch did not apply as proved" >&2; exit 1; fi
    for f in src_v13tb/parent_rerank.py work/pg_1101/model/lgb.txt work/pg_1101/model/features.json; do copy "$f" "$d/$(basename "$f")"; done
    for a in c63m r800l sig2; do
      for f in features.json lgb_seed0.txt lgb_seed1.txt lgb_seed2.txt; do copy "work/sb_final/$a/$f" "$d/blend/$a/$f"; done
    done
    fresh "$d/dataset-metadata.json"
    echo '{"title": "casmi26-v13td", "id": "aliozanmemetoglu/casmi26-v13td", "licenses": [{"name": "other"}]}' > "$d/dataset-metadata.json"
    ;;
  v13te)
    # PENDING until kaggle/sub_v13tabrfs is submitted (docs/REPRO_1101.md, section "S1b (kernel sub_v13tabrfs): PENDING"). The files of
    # ds_v13td (built by v13td above, step P01) except kaggle_infer.py (ds_v13td's plus the S1b patch, md5 pinned) and the metadata, plus
    # prefetchd.py (whole file, md5 pinned). Every pin of an input is checked before anything is written.
    d=kaggle/ds_v13te
    s=kaggle/ds_v13td
    for f in kaggle_infer.py parent_rerank.py lgb.txt features.json; do
      if [ ! -f "$s/$f" ]; then echo "$s/$f missing: build ds_v13td first (assemble_datasets.sh v13td, step P01)" >&2; exit 1; fi
    done
    got=$(md5sum < "$s/kaggle_infer.py" | cut -d' ' -f1)
    if [ "$got" != b06ab73573fad2b97638709d6d679051 ]; then echo "$s/kaggle_infer.py md5 $got, expected b06ab735: not the FPS overlay the S1b patch was made against" >&2; exit 1; fi
    got=$(md5sum < repro/overlays/v13te_prefetchd.py | cut -d' ' -f1)
    if [ "$got" != d2ce41312f8a43382a7124c45834095e ]; then echo "repro/overlays/v13te_prefetchd.py md5 $got, expected d2ce4131 (S1b)" >&2; exit 1; fi
    fresh "$d/kaggle_infer.py"
    patch --no-backup-if-mismatch -s -o "$d/kaggle_infer.py" "$s/kaggle_infer.py" < repro/overlays/v13te_s1b.patch
    got=$(md5sum < "$d/kaggle_infer.py" | cut -d' ' -f1)
    if [ "$got" != 25574f0c9f06852618d81bc98f8f15c3 ]; then echo "$d/kaggle_infer.py md5 $got, expected 25574f0c: patch did not apply as proved" >&2; exit 1; fi
    copy repro/overlays/v13te_prefetchd.py "$d/prefetchd.py"
    for f in parent_rerank.py lgb.txt features.json; do copy "$s/$f" "$d/$f"; done
    for a in c63m r800l sig2; do
      for f in features.json lgb_seed0.txt lgb_seed1.txt lgb_seed2.txt; do copy "$s/blend/$a/$f" "$d/blend/$a/$f"; done
    done
    fresh "$d/dataset-metadata.json"
    echo '{"title": "casmi26-v13te", "id": "aliozanmemetoglu/casmi26-v13te", "licenses": [{"name": "other"}]}' > "$d/dataset-metadata.json"
    ;;
  v13tg)
    # L5p (2026-11-08; docs/REPRO_1101.md, section "L5p (kernel sub_v13tabrfg)"). The files of ds_v13te (built by v13te above, step P03)
    # except parent_rerank.py (ds_v13te's plus the L5p patch, md5 pinned) and the metadata. Every pin of an input is checked before anything
    # is written: the patched file, and the S1b code ds_v13tg ships unchanged (kaggle_infer.py 25574f0c, prefetchd.py d2ce4131).
    d=kaggle/ds_v13tg
    s=kaggle/ds_v13te
    for f in kaggle_infer.py prefetchd.py parent_rerank.py lgb.txt features.json; do
      if [ ! -f "$s/$f" ]; then echo "$s/$f missing: build ds_v13te first (assemble_datasets.sh v13te, step P03)" >&2; exit 1; fi
    done
    got=$(md5sum < "$s/parent_rerank.py" | cut -d' ' -f1)
    if [ "$got" != d108eeed294e26bf23ff64947b526783 ]; then echo "$s/parent_rerank.py md5 $got, expected d108eeed: not the file the L5p patch was made against" >&2; exit 1; fi
    got=$(md5sum < "$s/kaggle_infer.py" | cut -d' ' -f1)
    if [ "$got" != 25574f0c9f06852618d81bc98f8f15c3 ]; then echo "$s/kaggle_infer.py md5 $got, expected 25574f0c (S1b), the code L5p was gated on" >&2; exit 1; fi
    got=$(md5sum < "$s/prefetchd.py" | cut -d' ' -f1)
    if [ "$got" != d2ce41312f8a43382a7124c45834095e ]; then echo "$s/prefetchd.py md5 $got, expected d2ce4131 (S1b), the code L5p was gated on" >&2; exit 1; fi
    fresh "$d/parent_rerank.py"
    patch --no-backup-if-mismatch -s -o "$d/parent_rerank.py" "$s/parent_rerank.py" < repro/overlays/v13tg_l5p.patch
    got=$(md5sum < "$d/parent_rerank.py" | cut -d' ' -f1)
    if [ "$got" != 1b2e1b2b0efbf1422a7a40ccd6ba23a5 ]; then echo "$d/parent_rerank.py md5 $got, expected 1b2e1b2b: patch did not apply as proved" >&2; exit 1; fi
    for f in kaggle_infer.py prefetchd.py lgb.txt features.json; do copy "$s/$f" "$d/$f"; done
    for a in c63m r800l sig2; do
      for f in features.json lgb_seed0.txt lgb_seed1.txt lgb_seed2.txt; do copy "$s/blend/$a/$f" "$d/blend/$a/$f"; done
    done
    fresh "$d/dataset-metadata.json"
    echo '{"title": "casmi26-v13tg", "id": "aliozanmemetoglu/casmi26-v13tg", "licenses": [{"name": "other"}]}' > "$d/dataset-metadata.json"
    ;;
  compare)
    ref=${2:-}
    if [ -z "$ref" ]; then echo "REF_ROOT not set: nothing compared"; exit 0; fi
    logs=${LOGS:-work/rebuild_logs}; mkdir -p "$logs"; out=$logs/compare_deployed.tsv
    same=0; differ=0; absent=0
    : > "$out"
    while IFS= read -r f; do
      if [ ! -e "$ref/$f" ]; then r=absent; absent=$((absent + 1))
      elif cmp -s "$f" "$ref/$f"; then r=identical; same=$((same + 1))
      else r=different; differ=$((differ + 1)); fi
      printf '%s\t%s\n' "$r" "$f" >> "$out"
    done < <(find kaggle/ds_structdb2 kaggle/ds_lib10 kaggle/ds_dreams kaggle/ds_wheels kaggle/ds_models13_v13t kaggle/ds_parentrr kaggle/ds_v13tb \
                 $( [ -d kaggle/ds_v13td ] && echo kaggle/ds_v13td ) $( [ -d kaggle/ds_v13te ] && echo kaggle/ds_v13te ) \
                 $( [ -d kaggle/ds_v13tg ] && echo kaggle/ds_v13tg ) \
                 -type f -not -path '*/__pycache__/*' | sort)   # ds_v13td (FPS), ds_v13te (S1b) and ds_v13tg (L5p): when built
    echo "compared with $ref: identical $same, different $differ, absent there $absent (details in $out)"
    ;;
  *) echo "unknown command $cmd" >&2; exit 2 ;;
esac
echo "assemble $cmd done"
