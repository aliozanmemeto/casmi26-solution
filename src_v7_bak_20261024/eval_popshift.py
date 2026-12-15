"""Class-1 and class-2 CV MRR of out-of-fold stage-B scores (train_stageB2 --scores_out), NP splits, with class 2 also
reweighted to the expected popularity mix of real class-2 molecules (train_ranker_utils.SID_TARGET).
Usage: python eval_popshift.py scores.parquet [scores2.parquet ...]"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from train_ranker_utils import SID_BINS, SID_TARGET

NP = {'H_np', 'H_coc', 'R_nl'}


def per_query(path):
    d = pd.read_parquet(path, columns=['qkey', 'cond', 'split', 'label', 'in_tr', 'in_pc', 'in_coc', 'n_sid', 'scoreB', 'is_gen'])
    d = d[d.split.isin(NP)]
    t = d[d.label & d['cond'].isin(['C1', 'C1s', 'C2'])]
    orph = t[(t.in_pc.fillna(0) <= 0) & (t.in_coc.fillna(0) <= 0) & (t.in_tr.fillna(0) <= 0)].qkey.unique()
    d = d[~d.qkey.isin(orph)]   # orphan truths (not in PubChem/COCONUT, no spectra left) cannot occur in the test
    tr_has = d[d.label].groupby('qkey').in_tr.max().gt(0)
    rows = []
    for qk, g in d.groupby('qkey', sort=False):
        if not g.label.any():
            rows.append(dict(qkey=qk, cond=g['cond'].iloc[0], rr=0.0, sid=np.nan, lib=False))
            continue
        t = g[g.label].iloc[0]; r = 1 + int((g.scoreB > g.scoreB[g.label].max()).sum())
        rows.append(dict(qkey=qk, cond=t['cond'], rr=1.0 / r if r <= 25 else 0.0, sid=t.n_sid, lib=bool(tr_has.get(qk, False))))
    return pd.DataFrame(rows)


for path in sys.argv[1:]:
    r = per_query(path)
    c1 = r[r['cond'].isin(['C1', 'C1s']) & r.lib]
    c2 = r[r['cond'] == 'C2'].copy()
    c2['b'] = pd.cut(c2.sid, SID_BINS, labels=False)
    bm = c2.groupby('b').rr.mean().reindex(range(len(SID_TARGET)))
    tw = float(np.nansum(np.asarray(SID_TARGET) * bm.values) / np.sum(np.asarray(SID_TARGET)[bm.notna().values]))
    c3 = r[r['cond'] == 'C3']
    print(f'{path}: class1 {c1.rr.mean():.4f} (n={len(c1)}) | class2 {c2.rr.mean():.4f} (n={len(c2)}) target-weighted {tw:.4f} | '
          f'class3 {c3.rr.mean() if len(c3) else float("nan"):.4f} | class-2 MRR by SID bin {np.round(bm.values, 3).tolist()}')
