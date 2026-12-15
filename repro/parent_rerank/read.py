"""Read of the GLACIER parent feature kill test (2026-11-01, written before the features finished; rule in docs/RESULTS.md). Cross-fit re-rank of the top rows; gains reported on the sample scale and on the record's 0.525 scale (x 2293 / 3662)."""
import hashlib, numpy as np, pandas as pd, lightgbm as lgb
import os
O = os.path.join(os.path.abspath(os.environ.get('CASMI_ROOT') or os.getcwd()), 'work/pg_1101/'); SC = 2293 / 3662   # project root: env CASMI_ROOT, else the current directory
A = pd.read_parquet(O + 'all_rows.parquet', columns=['task', 'qid', 'db_row', 'label', 'oof', 'rk', 'lib1']); F = pd.read_parquet(O + 'feats.parquet')
tasks = F.task.unique(); A = A[A.task.isin(tasks)]; print('tasks with features', len(tasks), flush=True)
T = A[A.rk <= 300].merge(F, on=['task', 'db_row'], how='left').sort_values(['task', 'rk']).reset_index(drop=True); print('rows', len(T), 'unscored rows', int(T.hyb.isna().sum()), flush=True)
def z(c):
    g = T.groupby('task')[c]; return ((T[c] - g.transform('mean')) / g.transform('std').replace(0, 1)).fillna(0).values
for c in ('oof', 'cos', 'ent', 'hyb'):
    T['z_' + c] = z(c)
T['gain'] = T.hyb - T.ent; T['z_gain'] = z('gain'); T['lrk'] = np.log(T.rk)
S = T.task.map(dict(zip(A.task, A.qid))).str.rsplit('_', n=1).str[0]; T['fold'] = S.map(lambda x: int(hashlib.md5(f'pgfold:{x}'.encode()).hexdigest()[:8], 16) % 5).values
FE = ['z_oof', 'lrk', 'z_cos', 'z_ent', 'z_hyb', 'z_gain', 'cos', 'ent', 'hyb', 'gain']; P = dict(objective='lambdarank', lambdarank_truncation_level=80, learning_rate=.05, num_leaves=15, min_data_in_leaf=30, feature_fraction=.8, bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=4, label_gain=[0, 1], seed=0)
def cv(feats):
    o = np.zeros(len(T)); X = T[feats].values.astype(np.float32); y = T.label.astype(int).values
    for f in range(5):
        tr = (T.fold.values != f); gtr = T.task[tr].value_counts(sort=False).reindex(pd.unique(T.task[tr])).values
        b = lgb.train(P, lgb.Dataset(X[tr], label=y[tr], group=gtr, feature_name=feats, free_raw_data=True), num_boost_round=200); te = ~tr; o[te] = b.predict(X[te])
        if f == 0:
            imp = pd.Series(b.feature_importance('gain'), index=feats); print('importance', (imp / imp.sum()).round(3).sort_values(ascending=False).to_dict(), flush=True)
    return o
def first(s):
    """Position of the first true parent after re-ordering the top rows by s; a parent past row 300 keeps its rank."""
    d = T.assign(s=s); d['r'] = d.groupby('task').s.rank(method='first', ascending=False); fp = d[d.label].groupby('task').r.min().reindex(tasks); base = A[A.label].groupby('task').rk.min().reindex(tasks); return fp.fillna(base).values, base.values
lib = A.groupby('task').lib1.first().reindex(tasks).astype(bool).values
def rep(lab, s):
    new, base = first(s); out = []
    for k in (40, 80, 160):
        d = (new <= k).astype(float) - (base <= k).astype(float); rng = np.random.default_rng(0); idx = rng.integers(0, len(d), (4000, len(d))); m = d[idx].mean(1); se = m.std(); out.append(f'@{k} {(base <= k).mean():.4f} to {(new <= k).mean():.4f}, sample {d.mean():+.4f}, 0.525-scale {d.mean() * SC:+.4f} [{np.quantile(m, .025) * SC:+.4f}, {np.quantile(m, .975) * SC:+.4f}] z {d.mean() / se if se else 0:.2f}')
    d = (new <= 80).astype(float) - (base <= 80).astype(float); print(lab, '|', ' | '.join(out), f'| no-lib @80 {d[~lib].mean() * SC:+.4f} n {int((~lib).sum())} | up {int((d > 0).sum())} down {int((d < 0).sum())}', flush=True)
rep('identity (deployed order)', T.oof.values)
rep('hyb only added', cv(['z_oof', 'lrk', 'z_hyb', 'hyb']))
rep('ent only added (no shift)', cv(['z_oof', 'lrk', 'z_ent', 'ent']))
rep('primary: all features', cv(FE))
print('PG_READ_DONE', flush=True)
