"""Recompute query-specific library-membership features (in_tr, tr_nspec, tr_nlib, tr_e180) for an existing feature table."""
import sys, os, argparse
sys.path.insert(0, 'src')
import numpy as np, pandas as pd
from structdb import StructDB
from pipeline import Library
p = argparse.ArgumentParser(); p.add_argument('--feats'); p.add_argument('--queries'); p.add_argument('--cond'); a = p.parse_args()
DB = StructDB('work/structdb'); LIB = Library('work')
DS = pd.read_parquet('work/train_ds.parquet', columns=['spec_idx', 'lib'])
META_STD = pd.read_parquet('work/train_meta2.parquet', columns=['inchikey14']).inchikey14.values
q = pd.read_parquet(a.queries).set_index('qid')
d = pd.read_parquet(a.feats)
out = np.zeros((len(d), 4), np.float32)
for qid, idx in d.groupby('qid').indices.items():
    rows = np.asarray(q.loc[qid, 'rows'])
    truth_std = META_STD[DS.spec_idx.values[rows[0]]]
    excl = LIB.by_ik.get(truth_std, np.zeros(0, int))
    if a.cond == 'C1':
        excl = excl[DS.lib.values[excl] == q.loc[qid, 'src_lib']]
    elif a.cond == 'C1s':
        excl = np.zeros(0, int)
    excl = np.union1d(excl, rows)
    for i in idx:
        dbi = d.db_idx.values[i]
        if DB.f['in_tr'][dbi]:
            n, nl, e = LIB.remaining(DB.ik14[dbi].decode(), excl)
            out[i] = (n > 0, n, nl, e)
d['in_tr'], d['tr_nspec'], d['tr_nlib'], d['tr_e180'] = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
d.to_parquet(a.feats)
print('patched', a.feats, 'truth in_tr rate:', d[d.label].in_tr.mean(), 'nontruth in_tr rate:', d[~d.label].in_tr.mean())
