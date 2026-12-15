"""Second-stage parent model (2026-11-01). Features come from src_v13tp/parent_rerank.features, the function inference calls, so training and serving cannot drift. Reports 5-fold out-of-fold recall, then fits on every task."""
import sys, json, hashlib, numpy as np, pandas as pd, lightgbm as lgb
import os
ROOT = os.path.abspath(os.environ.get('CASMI_ROOT') or os.getcwd())   # project root: env CASMI_ROOT, else the current directory
sys.path.insert(0, os.path.join(ROOT, 'src_v13tp'))
import parent_rerank as PR
O = os.path.join(ROOT, 'work/pg_1101/'); SC = 2293 / 3662
M = os.environ.get('PG_MODEL_DIR') or O + 'model'   # model directory; PG_MODEL_DIR lets a proof run write beside the deployed model
A = pd.read_parquet(O + 'all_rows.parquet', columns=['task', 'qid', 'db_row', 'label', 'oof', 'rk', 'lib1']); F = pd.read_parquet(O + 'feats.parquet'); tasks = F.task.unique(); A = A[A.task.isin(tasks)]
T = A[A.rk <= PR.TOPK].merge(F, on=['task', 'db_row'], how='left').sort_values(['task', 'rk']).reset_index(drop=True); g = T.groupby('task', sort=False); X = []; Y = []; S = []; N = []
assert (g.rk.apply(lambda r: (r.values == np.arange(1, len(r) + 1)).all())).all(), 'ranks not consecutive'
for tid, d in g:
    X.append(PR.features(d.oof.values, np.vstack([d.cos.values, d.ent.values, d.hyb.values]))); Y.append(d.label.astype(int).values); N.append(len(d)); S.append(d.qid.iloc[0].rsplit('_', 1)[0])
X = np.vstack(X).astype(np.float32); Y = np.concatenate(Y); N = np.array(N); S = np.array(S); fold = np.array([int(hashlib.md5(f'pgfold:{x}'.encode()).hexdigest()[:8], 16) % 5 for x in S]); ti = np.repeat(np.arange(len(N)), N)
P = dict(objective='lambdarank', lambdarank_truncation_level=80, learning_rate=.05, num_leaves=15, min_data_in_leaf=30, feature_fraction=.8, bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=6, label_gain=[0, 1], seed=0); R_ = 200
print('tasks', len(N), 'rows', len(X), 'positives', int(Y.sum()), flush=True)
o = np.zeros(len(X))
for f in range(5):
    tr = fold != f; m = tr[ti]; b = lgb.train(P, lgb.Dataset(X[m], label=Y[m], group=N[tr], feature_name=PR.FEATS, free_raw_data=True), num_boost_round=R_); o[~m] = b.predict(X[~m])
base = A[A.label].groupby('task').rk.min().reindex(tasks).values; d = T.assign(s=o); d['r'] = d.groupby('task').s.rank(method='first', ascending=False); new = d[d.label].groupby('task').r.min().reindex(tasks); new = new.fillna(pd.Series(base, index=tasks)).values
lib = A.groupby('task').lib1.first().reindex(tasks).astype(bool).values
for k in (40, 80, 160):
    x = (new <= k).astype(float) - (base <= k).astype(float); idx = np.random.default_rng(0).integers(0, len(x), (4000, len(x))); m = x[idx].mean(1)
    print(f'@{k}: {(base <= k).mean():.4f} to {(new <= k).mean():.4f} | 0.525-scale {x.mean() * SC:+.4f} [{np.quantile(m, .025) * SC:+.4f}, {np.quantile(m, .975) * SC:+.4f}] z {x.mean() / m.std():.2f} | no-lib {x[~lib].mean() * SC:+.4f} | up {int((x > 0).sum())} down {int((x < 0).sum())}', flush=True)
os.makedirs(M, exist_ok=True); b = lgb.train(P, lgb.Dataset(X, label=Y, group=N, feature_name=PR.FEATS, free_raw_data=True), num_boost_round=R_); b.save_model(M + '/lgb.txt')
imp = pd.Series(b.feature_importance('gain'), index=PR.FEATS); json.dump(dict(features=PR.FEATS, topk=PR.TOPK, params=P, rounds=R_, tasks=len(N), importance=(imp / imp.sum()).round(4).to_dict()), open(M + '/features.json', 'w'), indent=1); print('saved', (imp / imp.sum()).round(3).sort_values(ascending=False).head(5).to_dict(), 'PG_FIT_DONE', flush=True)
