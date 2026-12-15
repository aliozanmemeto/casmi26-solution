"""Query-grouped K-fold CV of the LambdaRank ranker on one or more feature tables (quick diagnostics)."""
import sys, os, argparse, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, lightgbm as lgb


from train_ranker_utils import query_weights, query_weights_docshift   # shared definitions (class-2-like C1/C1s queries included)
p = argparse.ArgumentParser()
p.add_argument('--feats', required=True)
p.add_argument('--drop', default='')
p.add_argument('--folds', type=int, default=5)
p.add_argument('--fold_seed', type=int, default=0)
p.add_argument('--lgb_params', default='', help='JSON dict overriding LGBMRanker parameters (capacity sweeps)')
p.add_argument('--swap_fr', default='', help='F1 tuning: side.parquet:cell from patch_frag.py replaces the fragmentation features')
p.add_argument('--qc_extra', default='', help='A2 screening: comma-separated bundles of extra query-context features (qc,qf);\n'
               'not computed at inference yet, so models trained with them are not deployable')
p.add_argument('--staged', default='', help='comma-separated iteration counts: one fit with max rounds, OOF written per count\n'
               '(<oof_out stem>_k<count>.parquet), for learning-rate x rounds curves')
p.add_argument('--seed_offset', type=int, default=0, help='added to the LightGBM random_state of every fold (seed-noise checks)')
p.add_argument('--rounds', type=int, default=400)
p.add_argument('--qw', action='store_true')
p.add_argument('--qw_mode', default='pmid', choices=['pmid', 'docshift'], help='class-2 query weighting with --qw: pmid (popularity\n'
               'down-weighting) or docshift (importance weights to the documentation of real class-2 molecules, work/docshift_w.parquet)')
p.add_argument('--oof_out', default='')
p.add_argument('--save_models', default='', help='save the fold models here (lgb_seed<k>.txt + features.json); at inference their\n'
               'average matches the out-of-fold score distribution that stage B is trained on')
p.add_argument('--splits', default='', help='keep only queries of these splits (comma-separated)')
p.add_argument('--no_qw', action='store_true')
p.add_argument('--drop_orphans', action='store_true', help='drop orphan-truth queries from TRAINING too (default: keep them for training;\n'
               'dropping measured -0.0039 +- 0.0024 on realistic queries); they are always excluded from the reported OOF MRR')
p.add_argument('--keep_c1_dups', action='store_true', help='keep C1/C1s copies of C2 queries (default: drop)')
p.add_argument('--extra', default='', help='parquet keyed by (qid, cond, db_idx) with extra features (plus within-query ranks)')
p.add_argument('--algo', default='lgb', choices=['lgb', 'cb', 'xgb'], help='ranker family: LightGBM lambdarank (default), CatBoost\n'
               '(YetiRank unless --algo_params sets loss_function), XGBoost (rank:ndcg); same features, folds and query weights')
p.add_argument('--algo_params', default='', help='JSON overrides for the CatBoost / XGBoost ranker')
p.add_argument('--ns_weight', action='store_true', help='multiply query weights by the spectra-per-query factor (train_ranker_utils.ns_query_factor)')
a = p.parse_args()
NON = {'qid', 'db_idx', 'label', 'label_std', 'smiles', 'formula_id', 'truth_in_window', 'fr_ok', 's1', 's1_rk', 's1_z', 'cid', 'cond'}
d = pd.concat([pd.read_parquet(f) for f in a.feats.split(',')], ignore_index=True)
from train_ranker_utils import read_fcfg
FCFG = read_fcfg(a.feats.split(','))
drop = set(x for x in a.drop.split(',') if x)
from train_ranker_utils import training_hygiene
d = training_hygiene(d, drop_orphans=a.drop_orphans, drop_c1_dups=not a.keep_c1_dups).reset_index(drop=True)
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
if a.swap_fr:
    from train_ranker_utils import swap_fr
    d = swap_fr(d, a.swap_fr, 'qkey'); print('fragmentation features swapped:', a.swap_fr, flush=True)
d = add_query_context_df(d, 'qkey', extra=tuple(x for x in a.qc_extra.split(',') if x))
feats = [c for c in d.columns if c not in NON and c not in drop and d[c].dtype != object and not c.startswith('diag_') and not c.startswith('label')]
d['struct'] = d.qid.str.rsplit('_', n=1).str[0]
from train_ranker_utils import struct_fold
structs = d.struct.unique()
fold_of = dict(zip(structs, struct_fold(structs, a.folds, a.fold_seed)))   # shared deterministic map (stage 1, A, B agree)
d['fold'] = d.struct.map(fold_of)
d['score'] = np.nan
STAGED = [int(x) for x in a.staged.split(',') if x]
LGB = dict(objective='lambdarank', n_estimators=max(STAGED + [a.rounds]) if STAGED else a.rounds, learning_rate=0.05, num_leaves=31,
           min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, verbose=-1, lambdarank_truncation_level=30)
LGB.update(json.loads(a.lgb_params) if a.lgb_params else {})
print('LightGBM parameters', LGB, flush=True)
imps = []
ALGO = {}
if a.algo == 'cb':
    ALGO = dict(loss_function='YetiRank', iterations=a.rounds, learning_rate=0.05, depth=8, verbose=200, thread_count=-1)
elif a.algo == 'xgb':
    ALGO = dict(objective='rank:ndcg', n_estimators=a.rounds, learning_rate=0.05, max_depth=8, tree_method='hist', device='cuda', subsample=0.8,
                colsample_bytree=0.7, lambdarank_pair_method='topk', lambdarank_num_pair_per_sample=30, eval_metric='ndcg@25')
ALGO.update(json.loads(a.algo_params) if a.algo_params else {})
if a.algo != 'lgb':
    assert not STAGED, '--staged is LightGBM only'
    print(a.algo, 'parameters', ALGO, flush=True)
for k in range(a.folds):
    tr = d[(d.fold != k)]
    tr = tr[tr.groupby('qkey').label.transform('any')].sort_values('qkey', kind='stable')
    qw = (query_weights_docshift if a.qw_mode == 'docshift' else query_weights)(tr, 'qkey') if (a.qw and not a.no_qw) else None
    if a.ns_weight:
        from train_ranker_utils import ns_query_factor
        nsf = ns_query_factor(tr, 'qkey'); qw = nsf if qw is None else qw * nsf
    te = d.fold == k
    if a.algo == 'lgb':
        m = lgb.LGBMRanker(**dict(LGB, random_state=k + a.seed_offset))
        m.fit(tr[feats], tr.label.astype(int), group=tr.groupby('qkey', sort=False).size().values, sample_weight=qw)
        d.loc[te, 'score'] = m.predict(d.loc[te, feats])
        for ks in STAGED:
            d.loc[te, f'score_k{ks}'] = m.predict(d.loc[te, feats], num_iteration=ks)
        imps.append(m.booster_.feature_importance('gain'))
    elif a.algo == 'cb':   # groups are contiguous (sorted by qkey); group weights = the per-row query weights (constant per query)
        from catboost import CatBoostRanker, Pool
        gid = pd.factorize(tr.qkey)[0]
        pool = Pool(tr[feats].values.astype(np.float32), label=tr.label.astype(int).values, group_id=gid,
                    group_weight=None if qw is None else np.asarray(qw, np.float64))
        m = CatBoostRanker(**dict(ALGO, random_seed=k + a.seed_offset))
        m.fit(pool)
        d.loc[te, 'score'] = m.predict(d.loc[te, feats].values.astype(np.float32))
        imps.append(np.asarray(m.get_feature_importance(pool), np.float64))
    else:   # XGBoost ranking: sample weights are per group
        import xgboost as xgb
        gid = pd.factorize(tr.qkey)[0]
        gw = None if qw is None else pd.Series(np.asarray(qw, np.float64)).groupby(gid).first().values
        m = xgb.XGBRanker(**dict(ALGO, random_state=k + a.seed_offset))
        m.fit(tr[feats], tr.label.astype(int), qid=gid, sample_weight=gw)
        d.loc[te, 'score'] = m.predict(d.loc[te, feats])
        bi = m.get_booster().get_score(importance_type='total_gain')
        imps.append(np.array([bi.get(f, 0.0) for f in feats], np.float64))
    if a.save_models:
        os.makedirs(a.save_models, exist_ok=True)
        if a.algo == 'lgb':
            m.booster_.save_model(f'{a.save_models}/lgb_seed{k}.txt')
        elif a.algo == 'cb':
            m.save_model(f'{a.save_models}/cb_fold{k}.cbm')
        else:
            m.save_model(f'{a.save_models}/xgb_fold{k}.json')
if a.save_models:
    assert not a.qc_extra, 'models with A2 screening features cannot be deployed (featurize does not compute them)'
    assert not a.swap_fr, 'models trained on patched fragmentation features need the matching featurize settings first'
    json.dump({'features': feats, 'kind': 'cv_fold_models', 'fcfg': FCFG, 'fold_seed': a.fold_seed, 'folds': a.folds, 'lgb': LGB, 'algo': a.algo, 'algo_params': ALGO},
              open(f'{a.save_models}/features.json', 'w'))
if a.oof_out:
    d[['qid', 'cond', 'db_idx', 'score']].rename(columns={'score': 'stageA'}).to_parquet(a.oof_out)
    print('wrote OOF stage-A scores to', a.oof_out)
    for ks in STAGED:
        f = a.oof_out.replace('.parquet', f'_k{ks}.parquet')
        d[['qid', 'cond', 'db_idx', f'score_k{ks}']].rename(columns={f'score_k{ks}': 'stageA'}).to_parquet(f)
        print('wrote', f)
def mrr(g, col):
    if not g.label.any(): return 0.0
    s = g[col].values; t = s[g.label.values].max(); r = 1 + (s > t).sum()
    return 1 / r if r <= 25 else 0.0
_t = d[d.label & d['cond'].isin(['C1', 'C1s', 'C2']) & (d.in_pc.fillna(0) <= 0) & (d.in_coc.fillna(0) <= 0) & (d.in_tr.fillna(0) <= 0)]
_orph = set(_t.qkey)
print('OOF report excludes orphan-truth queries:', len(_orph))
res = d[~d.qkey.isin(_orph)].groupby('qkey').apply(lambda g: pd.Series({'mrr': mrr(g, 'score'), 's1': mrr(g, 's1'), 'split': qm.get(g.qid.iloc[0], '?'), 'cond': g['cond'].iloc[0] if 'cond' in g else '?'}), include_groups=False)
print(res.groupby(['cond', 'split'])[['mrr', 's1']].agg(['mean', 'count']).round(4))
print('overall', res.mrr.mean().round(4))
imp = pd.Series(np.mean(imps, 0), index=feats).sort_values(ascending=False); print((imp / imp.sum()).head(20).round(3).to_string())
# popularity-stratified view (truth's n_pmid)
tp = d[d.label].groupby('qkey').n_pmid.first()
res['truth_pmid'] = tp.reindex(res.index).fillna(-1)
res['pop_bin'] = pd.cut(res.truth_pmid, [-2, -0.5, 0.5, 5, 50, 1e9], labels=['notInShortlist', '0', '1-5', '6-50', '>50'])
print(res.groupby(['split', 'pop_bin'], observed=True).mrr.agg(['mean', 'count']).round(3))
