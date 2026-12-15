"""Train a LightGBM LambdaRank ranker on ranker-training query features; evaluate MRR@25 on holdout features.
Usage: python train_ranker.py --train work/feat_R.parquet --evals work/feat_H_C1.parquet,work/feat_H_C2.parquet --out work/ranker_v1"""
import argparse, os, json, sys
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
p.add_argument('--train', required=True)
p.add_argument('--evals', default='')
p.add_argument('--out', default='work/ranker_v1')
p.add_argument('--drop', default='', help='comma-separated features to drop')
p.add_argument('--seeds', type=int, default=3)
p.add_argument('--rounds', type=int, default=600)
p.add_argument('--splits', default='', help='keep only queries of these splits (comma-separated)')
p.add_argument('--no_qw', action='store_true')
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

NON_FEAT = {'qid', 'db_idx', 'label', 'label_std', 'smiles', 'formula_id', 'truth_in_window', 'fr_ok', 's1', 'cid', 'cond', 'qkey'}


def feature_cols(df):
    drop = set(x for x in args.drop.split(',') if x)
    return [c for c in df.columns if c not in NON_FEAT and c not in drop and df[c].dtype != object and not c.startswith('diag_') and not c.startswith('label')]


def mrr_from_scores(df, score_col, k=25):
    rr = {}
    for q, g in df.groupby('qid', sort=False):
        if not g.label.any():
            rr[q] = 0.0; continue
        s = g[score_col].values; t = s[g.label.values].max()
        r = 1 + (s > t).sum()
        rr[q] = 1.0 / r if r <= k else 0.0
    return pd.Series(rr)


def split_of(qid_series, qmeta):
    return qid_series.map(qmeta)


tr = pd.concat([pd.read_parquet(f) for f in args.train.split(',')], ignore_index=True)
if args.splits:
    from train_ranker_utils import _split_map
    _qm = _split_map(); _keep = set(args.splits.split(','))
    tr = tr[tr.qid.map(_qm).isin(_keep)].reset_index(drop=True)
    print('kept splits', _keep, 'rows', len(tr))
tr['qkey'] = tr.qid + '|' + tr['cond'].astype(str)
from train_ranker_utils import add_query_context_df
tr = add_query_context_df(tr, 'qkey')
feats = [c for c in feature_cols(tr) if c != 'qkey']
print('features', len(feats))
# keep only queries where the truth is in the shortlist for training (others carry no ranking signal)
has = tr.groupby('qkey').label.transform('any')
trn = tr[has].sort_values('qkey', kind='stable')
grp = trn.groupby('qkey', sort=False).size().values
wts = None if args.no_qw else query_weights(trn, 'qkey')
models = []
for seed in range(args.seeds):
    m = lgb.LGBMRanker(objective='lambdarank', n_estimators=args.rounds, learning_rate=0.03, num_leaves=63, min_child_samples=50,
                       subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, random_state=seed, verbose=-1,
                       lambdarank_truncation_level=30, label_gain=[0, 1])
    m.fit(trn[feats], trn.label.astype(int), group=grp, sample_weight=wts)
    models.append(m)
    m.booster_.save_model(f'{args.out}/lgb_seed{seed}.txt')
json.dump({'features': feats}, open(f'{args.out}/features.json', 'w'))
imp = pd.Series(np.mean([m.booster_.feature_importance('gain') for m in models], 0), index=feats).sort_values(ascending=False)
print('top importances:\n', (imp / imp.sum()).head(25).round(4).to_string())

qmeta = {}
for qf in ['work/queries_H.parquet', 'work/queries_R.parquet']:
    if os.path.exists(qf):
        qq = pd.read_parquet(qf, columns=['qid', 'split'])
        qmeta.update(dict(zip(qq.qid, qq.split)))

for ev in [e for e in args.evals.split(',') if e]:
    d = pd.read_parquet(ev)
    d['score'] = np.mean([m.predict(d[feats]) for m in models], 0)
    res = mrr_from_scores(d, 'score')
    base = {c: mrr_from_scores(d, c) for c in ['s1', 'pop', 'z_mean']}
    sp = pd.Series(res.index.map(lambda q: qmeta.get(q, '?')), index=res.index)
    inwin = d.groupby('qid').truth_in_window.first(); insl = d.groupby('qid').label.any()
    print(f'\n== {ev}: n={len(res)}  MRR@25 ranker={res.mean():.4f}  ' + '  '.join(f'{k}={v.mean():.4f}' for k, v in base.items()))
    for s in sorted(sp.unique()):
        ix = sp.index[sp == s]
        print(f'   {s:8s} n={len(ix):5d} ranker={res[ix].mean():.4f} top1={(res[ix] == 1).mean():.3f} s1={base["s1"][ix].mean():.4f} '
              f'pop={base["pop"][ix].mean():.4f} | truth_in_window={inwin[ix].mean():.3f} in_shortlist={insl[ix].mean():.3f}')
