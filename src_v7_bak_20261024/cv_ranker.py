"""Query-grouped K-fold CV of the LambdaRank ranker on one or more feature tables (quick diagnostics)."""
import sys, os, argparse, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, lightgbm as lgb


def query_weights(df, key):
    """C2 (no-library) queries are reweighted toward obscure truths (real class-2 molecules have no public spectra,
    hence are rarely famous); C1 queries keep weight 1. Returns a row-aligned weight vector."""
    t = df[df.label].groupby(key).n_pmid.first()
    w = pd.Series(1.0, index=t.index)
    cond = df.groupby(key)['cond'].first() if 'cond' in df else pd.Series('C2', index=t.index)
    c2 = cond.reindex(t.index) == 'C2'
    w[c2 & (t > 2)] = 0.25
    w[c2 & (t > 20)] = 0.08
    return df[key].map(w).fillna(1.0).values
p = argparse.ArgumentParser()
p.add_argument('--feats', required=True)
p.add_argument('--drop', default='')
p.add_argument('--folds', type=int, default=5)
p.add_argument('--rounds', type=int, default=400)
p.add_argument('--qw', action='store_true')
p.add_argument('--oof_out', default='')
p.add_argument('--save_models', default='', help='save the fold models here (lgb_seed<k>.txt + features.json); at inference their\n'
               'average matches the out-of-fold score distribution that stage B is trained on')
p.add_argument('--splits', default='', help='keep only queries of these splits (comma-separated)')
p.add_argument('--no_qw', action='store_true')
p.add_argument('--extra', default='', help='parquet keyed by (qid, cond, db_idx) with extra features (plus within-query ranks)')
a = p.parse_args()
NON = {'qid', 'db_idx', 'label', 'label_std', 'smiles', 'formula_id', 'truth_in_window', 'fr_ok', 's1', 'cid', 'cond'}
d = pd.concat([pd.read_parquet(f) for f in a.feats.split(',')], ignore_index=True)
drop = set(x for x in a.drop.split(',') if x)
if a.extra:
    _ex = pd.read_parquet(a.extra)
    _cols = [c for c in _ex.columns if c not in ('qid', 'cond', 'db_idx')]
    d = d.merge(_ex, on=['qid', 'cond', 'db_idx'], how='left')
    _gk = d.qid + '|' + d['cond'].astype(str)
    for _c in _cols:
        d[_c + '_rk'] = d.groupby(_gk)[_c].rank(ascending=False, method='min', pct=True)
    print('extra features', len(_cols), 'x2; available for', round(float(d[_cols[0]].notna().mean()), 4), 'of rows', flush=True)
feats = [c for c in d.columns if c not in NON and c not in drop and d[c].dtype != object and not c.startswith('diag_') and not c.startswith('label')]
qm = {}
for qf in ['work/queries_H.parquet', 'work/queries_R.parquet']:
    qq = pd.read_parquet(qf, columns=['qid', 'split']); qm.update(dict(zip(qq.qid, qq.split)))
if a.splits:
    keep = set(a.splits.split(','))
    d = d[d.qid.map(qm).isin(keep)].reset_index(drop=True)
    print('kept splits', keep, 'rows', len(d))
d['qkey'] = d.qid + '|' + d.get('cond', pd.Series('x', index=d.index)).astype(str)
from train_ranker_utils import add_query_context_df
d = add_query_context_df(d, 'qkey')
feats = [c for c in d.columns if c not in NON and c not in drop and d[c].dtype != object and not c.startswith('diag_') and not c.startswith('label')]
d['struct'] = d.qid.str.rsplit('_', n=1).str[0]
structs = d.struct.unique(); rng = np.random.default_rng(0); rng.shuffle(structs)
fold_of = {s: i % a.folds for i, s in enumerate(structs)}
d['fold'] = d.struct.map(fold_of)
d['score'] = np.nan
imps = []
for k in range(a.folds):
    tr = d[(d.fold != k)]
    tr = tr[tr.groupby('qkey').label.transform('any')].sort_values('qkey', kind='stable')
    m = lgb.LGBMRanker(objective='lambdarank', n_estimators=a.rounds, learning_rate=0.05, num_leaves=31, min_child_samples=50, subsample=0.8,
                       subsample_freq=1, colsample_bytree=0.7, verbose=-1, random_state=k, lambdarank_truncation_level=30)
    m.fit(tr[feats], tr.label.astype(int), group=tr.groupby('qkey', sort=False).size().values, sample_weight=query_weights(tr, 'qkey') if (a.qw and not a.no_qw) else None)
    te = d.fold == k
    d.loc[te, 'score'] = m.predict(d.loc[te, feats])
    imps.append(m.booster_.feature_importance('gain'))
    if a.save_models:
        os.makedirs(a.save_models, exist_ok=True)
        m.booster_.save_model(f'{a.save_models}/lgb_seed{k}.txt')
if a.save_models:
    json.dump({'features': feats, 'kind': 'cv_fold_models'}, open(f'{a.save_models}/features.json', 'w'))
if a.oof_out:
    d[['qid', 'cond', 'db_idx', 'score']].rename(columns={'score': 'stageA'}).to_parquet(a.oof_out)
    print('wrote OOF stage-A scores to', a.oof_out)
def mrr(g, col):
    if not g.label.any(): return 0.0
    s = g[col].values; t = s[g.label.values].max(); r = 1 + (s > t).sum()
    return 1 / r if r <= 25 else 0.0
res = d.groupby('qkey').apply(lambda g: pd.Series({'mrr': mrr(g, 'score'), 's1': mrr(g, 's1'), 'split': qm.get(g.qid.iloc[0], '?'), 'cond': g['cond'].iloc[0] if 'cond' in g else '?'}), include_groups=False)
print(res.groupby(['cond', 'split'])[['mrr', 's1']].agg(['mean', 'count']).round(4))
print('overall', res.mrr.mean().round(4))
imp = pd.Series(np.mean(imps, 0), index=feats).sort_values(ascending=False); print((imp / imp.sum()).head(20).round(3).to_string())
# popularity-stratified view (truth's n_pmid)
tp = d[d.label].groupby('qkey').n_pmid.first()
res['truth_pmid'] = tp.reindex(res.index).fillna(-1)
res['pop_bin'] = pd.cut(res.truth_pmid, [-2, -0.5, 0.5, 5, 50, 1e9], labels=['notInShortlist', '0', '1-5', '6-50', '>50'])
print(res.groupby(['split', 'pop_bin'], observed=True).mrr.agg(['mean', 'count']).round(3))
