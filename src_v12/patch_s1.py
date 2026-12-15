"""Stage-A tables with the learned stage-1 score as features (s1_rk, s1_z within the shortlist), out-of-sample everywhere:
rows of queries whose structure was in the stage-1 training windows are re-scored by the fold model that held it out;
the other queries keep the full-model score already in the table (that model never saw them).
Usage: python patch_s1.py <stage1_dir> in1.parquet:out1.parquet [...]"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, lightgbm as lgb
from featurize import W1_FEATS, add_s1_feats

d1 = sys.argv[1]
fold_of = json.load(open(f'{d1}/folds/struct_fold.json'))
fm = {k: lgb.Booster(model_file=f'{d1}/folds/lgb_fold{k}.txt') for k in range(5)}
for pair in sys.argv[2:]:
    src, dst = pair.split(':')
    d = pd.read_parquet(src)
    st = d.qid.str.rsplit('_', n=1).str[0]
    f = st.map(fold_of)
    n_re = 0
    for k in range(5):
        m = (f == k).values
        if m.any():
            d.loc[m, 's1'] = fm[k].predict(d.loc[m, W1_FEATS].values.astype(np.float32)); n_re += int(m.sum())
    d = pd.concat([add_s1_feats(g.copy()) for _, g in d.groupby(['qid', 'cond'], sort=False)], ignore_index=True)
    d.to_parquet(dst)
    print(src, '->', dst, 'rows', len(d), 're-scored rows', n_re, 'queries re-scored', st[f.notna().values].nunique())
