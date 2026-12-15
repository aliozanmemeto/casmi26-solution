"""Learned database-edit parent ranker — cross-validated potential (2026-10-26). Data from parent_ranker_data.py. LightGBM LambdaRank
grouped by task, 5 structure-disjoint folds (md5 of the truth IK14). Per task: is any true parent among the top-N parents under
(a) production simll (z Morgan + z ll over the per-window MACCS top-40; strict: z recomputed after removing parents with Morgan >= 0.7
to the truth) and (b) the out-of-fold model score over all per-window top-K candidates (strict: same removal). Recall@40/80/160 for
all tasks with a true parent among the candidates and for the no-library subset, paired bootstrap over tasks; feature importance.
Training can subsample negatives per task (--neg_top hardest by z Morgan / z ll / simll + --neg_rand random; all positives kept);
evaluation always ranks every candidate of the held-out fold.
Usage: python parent_ranker_cv.py work/pr_data_*.parquet [--neg_top 0 --neg_rand 0] [--threads 8]"""
import sys, os, argparse
import numpy as np, pandas as pd, lightgbm as lgb
ap = argparse.ArgumentParser(); ap.add_argument('files', nargs='+'); ap.add_argument('--neg_top', type=int, default=0)
ap.add_argument('--neg_rand', type=int, default=0); ap.add_argument('--pool', type=int, default=0); ap.add_argument('--threads', type=int, default=8); ap.add_argument('--rounds', type=int, default=300)
A = ap.parse_args()
FEATS = ['maccs_sim', 'maccs_rk', 'log_win', 'edit_id', 'edit_sign', 'edit_dm', 'nl_sup', 'mll', 'mll_z', 'mor_max', 'mor_mean3', 'mor_A1',
         'mor_an1', 'mor_z', 'n_heavy', 'n_sid', 'n_pmid', 'in_pc', 'in_coc', 'in_tr', 'tr_nlib', 'np_likeness', 'coc_annot', 'n_org', 'll',
         'll_z', 'll_rk', 'simll']
COLS = FEATS + ['label', 'qid', 'lib1', 't_tan', 'fold']


def pool_filter(D):
    """Consistent candidate pool (training, evaluation and production alike): union of the per-task top-N by z Morgan, z ll and
    simll, plus production's per-window top-40 (always kept)."""
    hard0 = pd.concat([D.groupby('qid').mor_z.rank(ascending=False, method='first'), D.groupby('qid').ll_z.rank(ascending=False, method='first'),
                       D.groupby('qid').simll.rank(ascending=False, method='first').fillna(1e9)], axis=1).min(1)
    return D[(hard0.values <= A.pool) | (D.maccs_rk.values < 40)]


parts, tp0, n_raw = [], 0, 0
for f in A.files:   # per file (tasks never span files): only the needed columns, pool filter, float32 -> low peak memory
    d = pd.read_parquet(f, columns=COLS)
    n_raw += len(d); tp0 += int(d.groupby('qid').label.any().sum())
    if A.pool:
        d = pool_filter(d)
    fl = [c for c in d.columns if d[c].dtype == np.float64]
    d[fl] = d[fl].astype(np.float32)
    parts.append(d.reset_index(drop=True))
D = pd.concat(parts, ignore_index=True); del parts
if A.pool:
    print(f'pool {A.pool}: rows {len(D)} of {n_raw} | tasks with a true parent in the pool {D.groupby("qid").label.any().sum()} of {tp0}', flush=True)
has_tp = D.groupby('qid').label.transform('any')
D = D[has_tp].reset_index(drop=True)
print(f'tasks {D.qid.nunique()} (with a true parent among the candidates) | rows {len(D)} | positives {int(D.label.sum())}', flush=True)
D = D.sort_values(['qid', 'maccs_rk']).reset_index(drop=True)
D['oof'] = np.nan
params = dict(objective='lambdarank', learning_rate=0.05, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambdarank_truncation_level=200, verbose=-1, seed=0, num_threads=A.threads)
D['train_keep'] = True
if A.neg_top or A.neg_rand:   # training subsample: positives + hardest negatives (best rank under z Morgan, z ll or simll) + random ones
    hard = pd.concat([D.groupby('qid').mor_z.rank(ascending=False), D.groupby('qid').ll_z.rank(ascending=False),
                      D.groupby('qid').simll.rank(ascending=False).fillna(1e9)], axis=1).min(1)
    rnd = np.random.default_rng(0).random(len(D))
    rr = pd.Series(rnd).groupby(D.qid.values).rank().values
    D['train_keep'] = D.label.values | (hard.values <= A.neg_top) | (rr <= A.neg_rand)
    print(f'training rows kept {int(D.train_keep.sum())} of {len(D)}', flush=True)
imp = np.zeros(len(FEATS))
for k in range(5):
    tr = (D.fold != k) & D.train_keep; te = D.fold == k
    if not te.any():
        continue
    gtr = D[tr].groupby('qid', sort=False).size().values
    m = lgb.train(params, lgb.Dataset(D.loc[tr, FEATS], D.loc[tr, 'label'].astype(int), group=gtr, categorical_feature=['edit_id']), num_boost_round=A.rounds)
    print(f'fold {k} trained', flush=True)
    D.loc[te, 'oof'] = m.predict(D.loc[te, FEATS]); imp += m.feature_importance('gain')


def z(x):
    return (x - x.mean()) / (x.std() + 1e-6)


rows = []
for q, g in D.groupby('qid', sort=False):
    rec = dict(qid=q, lib1=bool(g.lib1.iloc[0]))
    for ex in ['loose', 'strict']:
        h = g if ex == 'loose' else g[g.t_tan < 0.7]
        lab = h.label.values
        if not lab.any():
            for nm in ['prod', 'model']:
                rec[f'{ex}_{nm}'] = np.inf
            continue
        p40 = h.maccs_rk.values < 40
        sp = np.full(len(h), -np.inf)
        if p40.any():
            llv = h.ll.values[p40]; okk = np.isfinite(llv)
            zl = np.where(okk, (llv - llv[okk].mean()) / (llv[okk].std() + 1e-6), -np.inf) if okk.any() else np.zeros(len(llv))
            sp[p40] = zl + z(h.mor_max.values[p40])
        o = np.argsort(-sp, kind='stable'); pos = np.flatnonzero(lab[o] & np.isfinite(sp[o]))
        rec[f'{ex}_prod'] = pos[0] if len(pos) else np.inf
        o = np.argsort(-h.oof.values, kind='stable'); pos = np.flatnonzero(lab[o])
        rec[f'{ex}_model'] = pos[0] if len(pos) else np.inf
    rows.append(rec)
Rk = pd.DataFrame(rows); rng = np.random.default_rng(1)
for ex in ['loose', 'strict']:
    for N in [40, 80, 160]:
        for sub, msk in [('all', np.ones(len(Rk), bool)), ('no-lib', ~Rk.lib1.values)]:
            a_ = (Rk[f'{ex}_prod'].values[msk] < N).astype(float); b_ = (Rk[f'{ex}_model'].values[msk] < N).astype(float); dd = b_ - a_
            bs = np.array([dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(2000)])
            print(f'{ex:6s} recall@{N:<3d} {sub:6s} (n={msk.sum()}): production {a_.mean():.3f} | learned {b_.mean():.3f} | diff {dd.mean():+.3f} '
                  f'[{np.quantile(bs, .025):+.3f}, {np.quantile(bs, .975):+.3f}]')
print('feature importance (gain share):', ', '.join(f'{f} {v:.3f}' for f, v in sorted(zip(FEATS, imp / imp.sum()), key=lambda x: -x[1])[:14]))
