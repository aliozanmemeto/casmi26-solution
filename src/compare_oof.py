"""Compare two OOF stage-A runs on the same query set (the queries of the baseline tables), MRR@25 per (cond, split).
Usage: python compare_oof.py baseline_oof.parquet new_oof.parquet feat1.parquet,feat2.parquet,... (baseline tables)"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from train_ranker_utils import _split_map

qm = _split_map()
oa, ob = pd.read_parquet(sys.argv[1]), pd.read_parquet(sys.argv[2])
d = pd.concat([pd.read_parquet(f, columns=['qid', 'cond', 'db_idx', 'label']) for f in sys.argv[3].split(',')], ignore_index=True)
d = d.merge(oa.rename(columns={'stageA': 'a'}), on=['qid', 'cond', 'db_idx']).merge(ob.rename(columns={'stageA': 'b'}), on=['qid', 'cond', 'db_idx'])
rows = []
for (q, c), g in d.groupby(['qid', 'cond'], sort=False):
    r = {'cond': c, 'split': qm.get(q, '?')}
    for col in ['a', 'b']:
        if g.label.any():
            s = g[col].values; t = s[g.label.values].max(); k = 1 + int((s > t).sum()); r[col] = 1 / k if k <= 25 else 0.0
        else:
            r[col] = 0.0
    rows.append(r)
r = pd.DataFrame(rows)
t = r.groupby(['cond', 'split'])[['a', 'b']].mean().round(4); t['diff'] = (t.b - t.a).round(4); t['n'] = r.groupby(['cond', 'split']).size()
print(t.to_string()); print('overall', round(r.a.mean(), 4), '->', round(r.b.mean(), 4), '| paired better/worse', int((r.b > r.a).sum()), int((r.b < r.a).sum()))
