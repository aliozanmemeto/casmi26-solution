"""Reproduction check of the v13 generator: at the v11 settings it must give the rows of work/sb_v11.parquet for the sampled C3S and C3L tasks.

The check of work/run_rebuild_v13.sh:37-56, unchanged apart from the arguments. There it sat in a pipe to tee with no pipefail, so a failed check only reached the log;
here the exit status stops the driver (audit gap 26). The deployed run logged: tasks 218, rows 65645 65645, keys equal True, max |diff| 0.0.

Usage, from the project root (or set CASMI_ROOT):
    .venv_msp/bin/python -I repro/check_genchk.py work/genchk_v13def.parquet work/sb_v11.parquet
"""
import os, sys
import pandas as pd, numpy as np, pyarrow.parquet as pq

os.chdir(os.environ.get('CASMI_ROOT') or os.getcwd())
chk, ref = sys.argv[1], sys.argv[2]
b = pd.read_parquet(chk)
keys = set(zip(b.qid, b['cond']))
cols = [c for c in b.columns if c in set(pq.read_schema(ref).names)]
a = pd.read_parquet(ref, columns=cols, filters=[('qid', 'in', sorted(set(b.qid)))])
a = a[[k in keys for k in zip(a.qid, a['cond'])]]
k = ['qid', 'cond', 'smiles', 'is_gen']
a = a.sort_values(k).reset_index(drop=True); b = b[cols].sort_values(k).reset_index(drop=True)
ok = len(a) == len(b) and bool((a[k].astype(str).values == b[k].astype(str).values).all())
dev = 0.0; worst = ''
if ok:
    for c in [c for c in cols if c not in k and pd.api.types.is_numeric_dtype(a[c])]:
        x, y = a[c].astype(float).values, b[c].astype(float).values
        if (np.isnan(x) != np.isnan(y)).any(): dev = float('inf'); worst = c; break
        m = ~np.isnan(x); d = float(np.abs(x[m] - y[m]).max()) if m.any() else 0.0
        if d > dev: dev, worst = d, c
print('reproduction check vs sb_v11: tasks', len(keys), '| rows', len(a), len(b), '| keys equal', ok, '| max |diff|', dev, worst)
sys.exit(0 if ok and dev <= 1e-4 else 1)
