"""Stage-B v2: LambdaRank over (top-K DB + generated) candidates with GLACIER features, using stageb.feature_list().
Usage: python train_stageB2.py --sb work/sb.parquet --gl work/glsb.parquet [--cv] [--out work/rankerB2] [--c3_weight 1.0]"""
import sys, os, argparse, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, lightgbm as lgb
from stageb import add_stageB_relative, feature_list
from train_ranker_utils import query_weights, query_weights_sid, query_weights_target, _split_map

p = argparse.ArgumentParser()
p.add_argument('--sb', required=True)
p.add_argument('--gl', required=True)
p.add_argument('--out', default='work/rankerB2')
p.add_argument('--cv', action='store_true')
p.add_argument('--folds', type=int, default=5)
p.add_argument('--seeds', type=int, default=3)
p.add_argument('--rounds', type=int, default=400)
p.add_argument('--c3_weight', type=float, default=1.0)
p.add_argument('--drop_orphans', action='store_true', help='drop C1/C1s/C2 queries whose truth is in neither PubChem nor COCONUT and has no '
               'remaining spectra: impossible in the test (class-2 molecules are in PubChem/COCONUT) and a knockout signature in CV')
p.add_argument('--extra', default='', help='parquet keyed by (qid, cond, db_idx) with extra database-row features, appended to the feature list')
p.add_argument('--c1_weight', type=float, default=1.0, help='weight of C1/C1s (library-available) queries, to move the class mix toward the test')
p.add_argument('--splits', default='')
p.add_argument('--no_qw', action='store_true')
p.add_argument('--rr_out', default='', help='CV: write per-query reciprocal ranks (stage B and stage-A order) here')
p.add_argument('--no_gl2', action='store_true', help='ablation: leave out the additional GLACIER similarity features')
p.add_argument('--scores_out', default='', help='CV: write per-candidate out-of-fold stage-B scores (for restricted-list analyses)')
p.add_argument('--no_gen', action='store_true', help='ablation: database candidates only (generated rows and C3 queries removed)')
p.add_argument('--oof_override', default='', help='replace DB rows\' stageA by these OOF scores (stage A retrained on another mix)')
p.add_argument('--qw_mode', default='pmid', choices=['pmid', 'sid', 'target'], help='class-2 popularity down-weighting scheme')
p.add_argument('--route', default='', help='router dir (route_model.py): adds out-of-fold p_class1 and interaction features')
a = p.parse_args()

sb = pd.concat([pd.read_parquet(f) for f in a.sb.split(',')], ignore_index=True, sort=False)
gl = pd.concat([pd.read_parquet(f) for f in a.gl.split(',')], ignore_index=True).drop_duplicates(['qid', 'smiles'])
GLC = [c for c in gl.columns if c.startswith('gl_')]
sb = sb.drop(columns=[c for c in GLC if c in sb]).merge(gl, on=['qid', 'smiles'], how='left')
for c in GLC:
    sb[c] = sb[c].fillna(0.0)
qm = _split_map()
if a.oof_override:   # keep stacking consistent with the stage-A model that will be used at inference
    ov = pd.read_parquet(a.oof_override).rename(columns={'stageA': 'stageA_ov'})
    sb = sb.merge(ov, on=['qid', 'cond', 'db_idx'], how='left')
    db = sb.is_gen.fillna(0) != 1
    print('stageA override: DB rows with a new score', round(float(sb.loc[db, 'stageA_ov'].notna().mean()), 4), flush=True)
    sb.loc[db, 'stageA'] = sb.loc[db, 'stageA_ov']
    sb = sb.drop(columns='stageA_ov')
if a.no_gen:
    sb = sb[(sb.is_gen.fillna(0) != 1) & (sb['cond'] != 'C3')].reset_index(drop=True)
if a.drop_orphans:
    _k = sb.qid + '|' + sb['cond'].astype(str)
    _t = sb.label & sb['cond'].isin(['C1', 'C1s', 'C2']) & (sb.in_pc.fillna(0) <= 0) & (sb.in_coc.fillna(0) <= 0) & (sb.in_tr.fillna(0) <= 0)
    _orph = set(_k[_t])
    print('dropping orphan-truth queries:', len(_orph), 'of', _k.nunique(), flush=True)
    sb = sb[~_k.isin(_orph)].reset_index(drop=True)
EXTRA = []
if a.extra:
    _ex = pd.read_parquet(a.extra)
    EXTRA = [c for c in _ex.columns if c not in ('qid', 'cond', 'db_idx')]
    sb = sb.merge(_ex, on=['qid', 'cond', 'db_idx'], how='left')
    _gk = sb.qid + '|' + sb['cond'].astype(str)
    for _c in list(EXTRA):   # within-query rank (fraction of candidates scoring higher), like the stage-A rank features
        sb[_c + '_rk'] = sb.groupby(_gk)[_c].rank(ascending=False, method='min', pct=True)
        EXTRA.append(_c + '_rk')
    print('extra features', EXTRA, 'available for', round(float(sb[EXTRA[0]].notna().mean()), 4), 'of rows', flush=True)
if a.route:
    sb = sb.merge(pd.read_parquet(f'{a.route}/oof_p_class1.parquet'), on=['qid', 'cond'], how='left')
    print('router p_class1 available for', round(float(sb.p_class1.notna().mean()), 4), 'of rows', flush=True)
if a.splits:
    sb = sb[sb.qid.map(qm).isin(set(a.splits.split(',')))].reset_index(drop=True)
sb['qkey'] = sb.qid + '|' + sb['cond'].astype(str)
sb = pd.concat([add_stageB_relative(g) for _, g in sb.groupby('qkey', sort=False)], ignore_index=True)
_gcf = a.sb.split(',')[0].replace('.parquet', '.gencfg.json')
_gc = json.load(open(_gcf)) if os.path.exists(_gcf) else {}
FEATS = feature_list(dreams=_gc.get('DREAMS') == '1', npl=_gc.get('NPL') == '1', gl2=('gl_ent' in GLC) and not a.no_gl2, route=bool(a.route))
FEATS = FEATS + [c for c in EXTRA if c not in FEATS]
print('rows', len(sb), 'queries', sb.qkey.nunique(), 'gen frac', round(sb.is_gen.mean(), 3), flush=True)


def weights(df):
    w = np.ones(len(df)) if a.no_qw else {'sid': query_weights_sid, 'target': query_weights_target, 'pmid': query_weights}[a.qw_mode](df, 'qkey')
    return w * np.where(df['cond'].values == 'C3', a.c3_weight, 1.0) * np.where(np.isin(df['cond'].values, ['C1', 'C1s']), a.c1_weight, 1.0)


def fit(tr, seed):
    tr = tr[tr.groupby('qkey').label.transform('any')].sort_values('qkey', kind='stable')
    m = lgb.LGBMRanker(objective='lambdarank', n_estimators=a.rounds, learning_rate=0.05, num_leaves=31, min_child_samples=40, subsample=0.8,
                       subsample_freq=1, colsample_bytree=0.7, verbose=-1, random_state=seed, lambdarank_truncation_level=30)
    m.fit(tr[FEATS], tr.label.astype(int), group=tr.groupby('qkey', sort=False).size().values, sample_weight=weights(tr))
    return m


def query_rr(d, col):
    rows = []
    for qk, g in d.groupby('qkey', sort=False):
        r = 0.0; gen_top = float(g.is_gen.values[np.argmax(g[col].values)])
        if g.label.any():
            s = g[col].values; t = s[g.label.values].max(); rank = 1 + (s > t).sum(); r = 1 / rank if rank <= 25 else 0.0
        rows.append((qk, g['cond'].iloc[0], qm.get(g.qid.iloc[0], '?'), r, bool(g.label.any()), gen_top))
    return pd.DataFrame(rows, columns=['qkey', 'cond', 'split', 'rr', 'has_truth', 'gen_top1'])


def mrr_report(d, col):
    res = query_rr(d, col)
    return res.groupby(['cond', 'split']).agg(mrr=('rr', 'mean'), n=('rr', 'size'), truth_avail=('has_truth', 'mean'),
                                              gen_top1=('gen_top1', 'mean')).round(4)


if a.cv:
    sb['struct'] = sb.qid.str.rsplit('_', n=1).str[0]
    structs = sb.struct.unique(); rng = np.random.default_rng(0); rng.shuffle(structs)
    fold = sb.struct.map({s: i % a.folds for i, s in enumerate(structs)})
    sb['scoreB'] = np.nan
    for k in range(a.folds):
        m = fit(sb[fold != k], k)
        sb.loc[fold == k, 'scoreB'] = m.predict(sb.loc[fold == k, FEATS])
    print(mrr_report(sb, 'scoreB').to_string())
    sb['stageA_f'] = sb.stageA.fillna(-1e9)
    print('stage-A order (DB only, gen at bottom):'); print(mrr_report(sb, 'stageA_f').to_string())
    if a.scores_out:
        keep = ['qkey', 'qid', 'cond', 'label', 'is_gen', 'in_tr', 'scoreB', 'db_idx', 'smiles', 'formula_id'] + [c for c in FEATS if c not in ('in_tr', 'is_gen')]
        sb[[c for c in dict.fromkeys(keep) if c in sb]].assign(split=sb.qid.map(qm)).to_parquet(a.scores_out)
    if a.rr_out:
        rb = query_rr(sb, 'scoreB'); ra = query_rr(sb, 'stageA_f')
        rb['rr_stageA'] = ra.rr.values; rb['gen_top1_stageA'] = ra.gen_top1.values
        rb.to_parquet(a.rr_out)
else:
    os.makedirs(a.out, exist_ok=True)
    ms = [fit(sb, s) for s in range(a.seeds)]
    for s, m in enumerate(ms):
        m.booster_.save_model(f'{a.out}/lgb_seed{s}.txt')
    gcf = a.sb.split(',')[0].replace('.parquet', '.gencfg.json')
    gen = json.load(open(gcf)) if os.path.exists(gcf) else None
    assert gen is not None, f'missing generator config {gcf} (inference must regenerate candidates the same way)'
    json.dump({'features': FEATS, 'topk': 40, 'stageb_version': 2, 'c3_weight': a.c3_weight, 'c1_weight': a.c1_weight, 'gen': gen, 'no_gen': bool(a.no_gen),
               'route': bool(a.route)},
              open(f'{a.out}/features.json', 'w'))
    imp = pd.Series(np.mean([m.booster_.feature_importance('gain') for m in ms], 0), index=FEATS).sort_values(ascending=False)
    print((imp / imp.sum()).head(20).round(4).to_string())
