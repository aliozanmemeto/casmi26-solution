"""Check a partial hard-negative rebuild against the existing pool, before all fingerprints exist.

  align    is the existing pool an in-order subset of OUTDIR/hn2_sampled.parquet? This answers whether the seeded shuffle and both
           sorts repeated, with no fingerprints needed. Every sampled row missing from the pool must fail to parse.
  blocks   every finished block under OUTDIR/hn2_fp_parts against the matching rows of the existing hn2_fp_packed.npy.

The final cmp in run_hn2_proof.sh is the proof. This gives the answer early, and blocks run in random order, so a partial run is a
fair sample of the pool. Usage: check_hn2_blocks.py --outdir repro/_proof/hn2 [--pool work/hn2_smiles.parquet --fp work/hn2_fp_packed.npy]
Writes OUTDIR/check_blocks.json. Under 3 GB.
"""
import argparse, glob, json, os, re, sys
import numpy as np, polars as pl, pyarrow.parquet as pq

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--outdir', required=True)
ap.add_argument('--pool', default='work/hn2_smiles.parquet')
ap.add_argument('--fp', default='work/hn2_fp_packed.npy')
ap.add_argument('--code', default='src')
ap.add_argument('--root', default=os.environ.get('CASMI_ROOT', os.getcwd()), help='project root (default: CASMI_ROOT, else the current directory)')
a = ap.parse_args()
sys.path.insert(0, os.path.join(a.root, a.code))
from fingerprints import fp_from_smiles, N_FP
NB = (N_FP + 7) // 8
OUT = os.path.join(a.root, a.outdir)

S = pl.read_parquet(f'{OUT}/hn2_sampled.parquet').with_row_index('s_idx')
E = pl.read_parquet(os.path.join(a.root, a.pool)).with_row_index('e_idx')
r = {'sampled_rows': S.height, 'pool_rows': E.height, 'cids_unique_sampled': S['cid'].n_unique() == S.height, 'cids_unique_pool': E['cid'].n_unique() == E.height}
m = S.join(E, on='cid', how='left', suffix='_e', maintain_order='left').sort('s_idx')
kept = m.filter(pl.col('e_idx').is_not_null())
r['pool_rows_found_in_sample'] = kept.height
r['pool_order_preserved'] = bool((kept['e_idx'].cast(pl.Int64).to_numpy() == np.arange(E.height)).all()) if kept.height == E.height else False
r['pool_columns_equal'] = {c: bool((kept[c] == kept[f'{c}_e']).all()) for c in ('formula', 'smiles', 'is_eval')}
miss = m.filter(pl.col('e_idx').is_null())
r['sampled_rows_missing_from_pool'] = miss.height
r['missing_rows_that_parse'] = sum(fp_from_smiles(s) is not None for s in miss['smiles'].to_list())
r['align_ok'] = r['pool_rows_found_in_sample'] == E.height and r['pool_order_preserved'] and all(r['pool_columns_equal'].values()) and r['missing_rows_that_parse'] == 0

meta = pq.ParquetFile(f'{OUT}/hn2_sampled.parquet').metadata
off = np.concatenate([[0], np.cumsum([meta.row_group(i).num_rows for i in range(meta.num_row_groups)])])
eidx = m['e_idx'].cast(pl.Int64, strict=False).fill_null(-1).to_numpy()
files = sorted(glob.glob(f'{OUT}/hn2_fp_parts/[0-9]*.npy'))
rows, bad, flag_bad = 0, 0, 0
for f in files:
    i = int(re.search(r'(\d+)\.npy$', f).group(1))
    b = np.load(f)
    e = eidx[off[i]:off[i + 1]]
    flag_bad += int(((b[:, NB] == 1) != (e >= 0)).sum())
    k = (e >= 0) & (b[:, NB] == 1)
    if k.any():
        idx = e[k]
        fp = np.load(os.path.join(a.root, a.fp), mmap_mode='r')   # mapped per block so resident pages do not pile up
        bad += int((np.asarray(fp[idx.min():idx.max() + 1])[idx - idx.min()] != b[k, :NB]).any(axis=1).sum())
        del fp
    rows += int(k.sum())
r.update(blocks_total=len(off) - 1, blocks_checked=len(files), fingerprint_rows_compared=rows, fingerprint_rows_differing=bad, parse_flags_differing=flag_bad)
print(json.dumps(r, indent=1))
with open(f'{OUT}/check_blocks.json', 'w') as f:
    json.dump(r, f, indent=1)
