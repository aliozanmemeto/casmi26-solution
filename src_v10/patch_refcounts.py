"""Close the reference-count leak (review 2026-10-25, confirmed bug): in C1/C1s the truth's library-reference counts (lib_nref = tr_nspec,
tr_nlib) are taken after the condition's exclusion, while decoys - and every candidate at inference (kaggle_infer, excl_rows=None) -
carry full counts. Rows whose post-exclusion count is > 0 get the structure's full counts (what inference computes); rows with 0
remaining references (class-2-like truths) stay 0, as for real class-2 molecules. Writes patched copies of the given tables.
Usage: python patch_refcounts.py IN.parquet OUT.parquet [IN2 OUT2 ...]"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from structdb import StructDB
W = 'work'
ds = pd.read_parquet(f'{W}/train_ds.parquet', columns=['spec_idx', 'lib'])   # keyed exactly like pipeline.Library.by_ik (standard IK14)
ds['std_ik14'] = pd.read_parquet(f'{W}/train_meta2.parquet', columns=['inchikey14']).inchikey14.values[ds.spec_idx.values]
full_n = ds.groupby('std_ik14').size()
full_l = ds.groupby('std_ik14').lib.nunique()
DB = StructDB(f'{W}/structdb2')
args = sys.argv[1:]
assert len(args) % 2 == 0
for src, dst in zip(args[::2], args[1::2]):
    d = pd.read_parquet(src)
    has = d.lib_nref.fillna(0).values > 0
    ik = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in np.asarray(DB.ik14[d.db_idx.values[has].astype(np.int64)])])
    fn = pd.Series(ik).map(full_n).values; fl = pd.Series(ik).map(full_l).values
    ok = ~pd.isna(fn)
    old_n = d.lib_nref.values[has].astype(float)
    new_n = np.where(ok, fn, old_n).astype(np.float64)
    new_l = np.where(ok, fl, d.tr_nlib.values[has]).astype(np.float64)
    changed = new_n != old_n
    lab = d.label.values[has].astype(bool)
    print(f'{os.path.basename(src)}: rows with refs {has.sum()} | count changed {changed.sum()} (truth rows {int((changed & lab).sum())} of {int(lab.sum())},'
          f' decoys {int((changed & ~lab).sum())} of {int((~lab).sum())}) | unmapped {int((~ok).sum())}', flush=True)
    for c, v in (('lib_nref', new_n), ('tr_nspec', new_n), ('tr_nlib', new_l)):
        if c in d:
            arr = d[c].values.astype(np.float64).copy(); arr[has] = v; d[c] = arr.astype(d[c].dtype)
    d.to_parquet(dst)
    for side in [src.replace('.parquet', '.fcfg.json')]:
        if os.path.exists(side):
            cfg = json.load(open(side)); cfg.setdefault('cv', {})['refcounts'] = 'full'
            json.dump(cfg, open(dst.replace('.parquet', '.fcfg.json'), 'w'), indent=1)
print('done')
