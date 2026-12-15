"""Twin sensitivity of the stage-A fold models (audit critic finding: v8 CV removes the truth's references at entropy >= 0.97 but
keeps decoys', so lib_max >= 0.97 may have become decoy evidence). C1/C1s queries whose truth is the top library match with lib_max in
[0.80, 0.965): the truth rows' lib_max / lib_same are set to x (as an independent same-lab re-measurement would score), query context
recomputed, rows re-scored by the fold model that holds the structure out; truth MRR per x, without and with a cap on lib_max /
lib_same of all rows (inference-side fix). Also the label rate per lib_max bin of the tables.
Usage: python twin_check.py --feats a.parquet,... --rankerA work/rankerA_v8r [--cap 0.965]"""
import sys, os, argparse, json, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, lightgbm as lgb
from train_ranker_utils import add_query_context_df, struct_fold

p = argparse.ArgumentParser()
p.add_argument('--feats', required=True)
p.add_argument('--rankerA', required=True)
p.add_argument('--cap', type=float, default=0.965)
a = p.parse_args()
cfg = json.load(open(f'{a.rankerA}/features.json')); feats = cfg['features']
models = [lgb.Booster(model_file=f) for f in sorted(glob.glob(f'{a.rankerA}/lgb_seed*.txt'))]
d = pd.concat([pd.read_parquet(f) for f in a.feats.split(',')], ignore_index=True)
d = d[d['cond'].isin(['C1', 'C1s'])].reset_index(drop=True)
d['qkey'] = d.qid + '|' + d['cond'].astype(str)
b = pd.cut(d.lib_max, [0, 0.8, 0.9, 0.95, 0.965, 0.97, 0.99, 1.0001], right=False)
print(d[d.lib_max > 0].groupby(b[d.lib_max > 0], observed=False).label.agg(['size', 'mean']).rename(columns={'mean': 'truth_rate'}).round(3).to_string())
g = d.groupby('qkey')
tmax = d.lib_max.where(d.label).groupby(d.qkey).transform('max')
qmax = g.lib_max.transform('max')
sel = d.qkey[(tmax >= 0.80) & (tmax < 0.965) & (tmax >= qmax - 1e-9)].unique()
x = d[d.qkey.isin(set(sel))].copy()
x['struct'] = x.qid.str.rsplit('_', n=1).str[0]
fold = struct_fold(x.struct.unique(), cfg.get('folds', 5), cfg.get('fold_seed', 0))
fm = dict(zip(x.struct.unique(), fold))
print(f'queries {len(sel)} (truth = top library match, lib_max in [0.80, 0.965)); rows {len(x)}', flush=True)


def truth_mrr(df):
    df = add_query_context_df(df.copy(), 'qkey')
    s = np.zeros(len(df))
    for k, m in enumerate(models):
        mk = (df.struct.map(fm) == k).values
        if mk.any():
            s[mk] = m.predict(df.loc[mk, feats])
    df['s'] = s
    rr = []
    for _, q in df.groupby('qkey'):
        t = q.s[q.label].max(); r = 1 + int((q.s > t).sum()); rr.append(1 / r if r <= 25 else 0.0)
    return float(np.mean(rr))


base = truth_mrr(x)
print(f'as built: truth MRR {base:.4f}')
for val in [0.90, 0.95, 0.965, 0.99, 1.0]:
    y = x.copy()
    y['lib_max'] = y['lib_max'].astype(np.float64); y['lib_same'] = y['lib_same'].astype(np.float64)
    y.loc[y.label, 'lib_max'] = val; y.loc[y.label, 'lib_same'] = val
    r0 = truth_mrr(y)
    yc = y.copy(); yc['lib_max'] = yc.lib_max.clip(upper=a.cap); yc['lib_same'] = yc.lib_same.clip(upper=a.cap)
    r1 = truth_mrr(yc)
    print(f'truth lib_max = {val:.3f}: truth MRR {r0:.4f} | with cap {a.cap}: {r1:.4f}', flush=True)
xc = x.copy(); xc['lib_max'] = xc.lib_max.clip(upper=a.cap); xc['lib_same'] = xc.lib_same.clip(upper=a.cap)
print(f'as built with cap {a.cap} (in-distribution check): truth MRR {truth_mrr(xc):.4f}')
