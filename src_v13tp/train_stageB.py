"""Stage-B ranker: re-rank the top-K (by out-of-fold stage-A score) with GLACIER features added.
Usage: python train_stageB.py --feats a.parquet,b.parquet --oof oofA.parquet --gl gl1.parquet,gl2.parquet --out work/ranker_b [--cv]"""
import sys, os, argparse, json
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd, lightgbm as lgb
from glacier_feat import add_derived
from train_ranker_utils import query_weights, NON_FEAT, mrr_table

p = argparse.ArgumentParser()
p.add_argument('--feats', required=True)
p.add_argument('--oof', required=True)
p.add_argument('--gl', required=True)
p.add_argument('--out', default='work/ranker_b')
p.add_argument('--topk', type=int, default=60)
p.add_argument('--folds', type=int, default=5)
p.add_argument('--seeds', type=int, default=3)
p.add_argument('--rounds', type=int, default=400)
p.add_argument('--cv', action='store_true')
p.add_argument('--drop', default='')
p.add_argument('--splits', default='', help='keep only queries of these splits (comma-separated)')
p.add_argument('--no_qw', action='store_true')
a = p.parse_args()

d = pd.concat([pd.read_parquet(f) for f in a.feats.split(',')], ignore_index=True)
oof = pd.read_parquet(a.oof)
from train_ranker_utils import add_query_context_df
d['_qk'] = d.qid + '|' + d['cond'].astype(str)
d = add_query_context_df(d, '_qk').drop(columns=['_qk'])
d = d.merge(oof, on=['qid', 'cond', 'db_idx'], how='inner')
if a.splits:
    from train_ranker_utils import _split_map
    _qm = _split_map(); _keep = set(a.splits.split(','))
    d = d[d.qid.map(_qm).isin(_keep)].reset_index(drop=True)
    print('kept splits', _keep, 'rows', len(d))
d['qkey'] = d.qid + '|' + d['cond'].astype(str)
d = d.sort_values(['qkey', 'stageA'], ascending=[True, False])
d = d.groupby('qkey', sort=False).head(a.topk).copy()
gl = pd.concat([pd.read_parquet(f) for f in a.gl.split(',')], ignore_index=True).drop_duplicates(['qid', 'db_idx'])
d = d.merge(gl, on=['qid', 'db_idx'], how='left')
for c in ['gl_mean', 'gl_max', 'gl_n', 'gl_exact']:
    d[c] = d[c].fillna(0.0)
d = d.groupby('qkey', group_keys=False, sort=False).apply(add_derived)
drop = set(x for x in a.drop.split(',') if x)
feats = [c for c in d.columns if c not in NON_FEAT and c not in drop and d[c].dtype != object and not c.startswith('diag_') and not c.startswith('label')]
print('rows', len(d), 'queries', d.qkey.nunique(), 'features', len(feats), 'glacier-scored frac', (d.gl_n > 0).mean().round(3))


def fit(tr, seed):
    tr = tr[tr.groupby('qkey').label.transform('any')].sort_values('qkey', kind='stable')
    m = lgb.LGBMRanker(objective='lambdarank', n_estimators=a.rounds, learning_rate=0.05, num_leaves=31, min_child_samples=40,
                       subsample=0.8, subsample_freq=1, colsample_bytree=0.7, verbose=-1, random_state=seed, lambdarank_truncation_level=30)
    m.fit(tr[feats], tr.label.astype(int), group=tr.groupby('qkey', sort=False).size().values, sample_weight=None if a.no_qw else query_weights(tr, 'qkey'))
    return m


if a.cv:
    d['struct'] = d.qid.str.rsplit('_', n=1).str[0]
    structs = d.struct.unique(); rng = np.random.default_rng(0); rng.shuffle(structs)
    fold = d.struct.map({s: i % a.folds for i, s in enumerate(structs)})
    d['scoreB'] = np.nan
    for k in range(a.folds):
        m = fit(d[fold != k], k)
        d.loc[fold == k, 'scoreB'] = m.predict(d.loc[fold == k, feats])
    print(mrr_table(d, ['scoreB', 'stageA', 'gl_mean']))
else:
    os.makedirs(a.out, exist_ok=True)
    ms = [fit(d, s) for s in range(a.seeds)]
    for s, m in enumerate(ms):
        m.booster_.save_model(f'{a.out}/lgb_seed{s}.txt')
    json.dump({'features': feats, 'topk': a.topk}, open(f'{a.out}/features.json', 'w'))
    imp = pd.Series(np.mean([m.booster_.feature_importance('gain') for m in ms], 0), index=feats).sort_values(ascending=False)
    print((imp / imp.sum()).head(20).round(4).to_string())
