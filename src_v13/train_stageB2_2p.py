"""Stage-B v2: LambdaRank over (top-K DB + generated) candidates with GLACIER features, using stageb.feature_list().
Usage: python train_stageB2.py --sb work/sb.parquet --gl work/glsb.parquet [--cv] [--out work/rankerB2] [--c3_weight 1.0]

2026-10-27 two-pass copy of src_v11/train_stageB2.py (src_v13/train_stageB2_2p.py), for --eval_sb runs that do not fit in memory
(the one-pass v11-on-v13 run was OOM-killed at 61 GB: it holds the training table, the evaluation table and each fold's training copy).
Pass 1 (--cv --save_folds DIR [--check_scores OOF.parquet]): the ordinary CV on --sb; each fold booster is saved to DIR/fold{k}.txt
(reload round trip asserted exact on a sample) with DIR/meta.json; --check_scores compares the out-of-fold scoreB with an earlier
file of the same run (row order asserted). Pass 2 (--cv --score_folds DIR --eval_sb T --eval_gl G --scores_out F): the training table
is not loaded; the saved fold boosters score the evaluation rows of their fold (same struct_fold map), exactly as the one-pass run.
Everything else is unchanged."""
import sys, os, argparse, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, lightgbm as lgb
from stageb import add_stageB_relative, feature_list
from train_ranker_utils import query_weights, query_weights_sid, query_weights_target, query_weights_docshift, _split_map, _truth_and_class2

p = argparse.ArgumentParser()
p.add_argument('--sb', required=True)
p.add_argument('--gl', required=True)
p.add_argument('--out', default='work/rankerB2')
p.add_argument('--cv', action='store_true')
p.add_argument('--folds', type=int, default=5)
p.add_argument('--fold_seed', type=int, default=0)
p.add_argument('--seed_offset', type=int, default=0)
p.add_argument('--topk', type=int, default=40, help='database rows per query kept for stage B (re-selected by stageA from the stored\n'
               'rows, e.g. a top-60 table); recorded in features.json so inference keeps the same number')
p.add_argument('--seeds', type=int, default=3)
p.add_argument('--lgb_params', default='', help='JSON dict overriding LGBMRanker parameters (capacity sweeps)')
p.add_argument('--swap_fr', default='', help='F1 tuning (with --no_gen): side.parquet:cell replaces the DB rows\' fragmentation features')
p.add_argument('--feat_set', default='base', choices=['base', 's2'], help='s2: + within-formula / extra relative stage-B features')
p.add_argument('--drop', default='', help='comma-separated stage-B features to leave out (robustness drops)')
p.add_argument('--staged', default='', help='CV only: comma-separated iteration counts; one fit with max rounds, per-count\n'
               'score files <scores_out stem>_k<count>.parquet (learning-rate x rounds curves)')
p.add_argument('--rounds', type=int, default=400)
p.add_argument('--c3_weight', type=float, default=1.0)
p.add_argument('--c3l_weight', type=float, default=1.0, help='weight of C3L (library-strict class-3) training queries')
p.add_argument('--keep_orphans', action='store_true', help='keep orphan-truth queries (default: drop, see training_hygiene)')
p.add_argument('--keep_c1_dups', action='store_true', help='keep C1/C1s copies of C2 queries (default: drop)')
p.add_argument('--extra', default='', help='parquet keyed by (qid, cond, db_idx) with extra database-row features, appended to the feature list')
p.add_argument('--c1_weight', type=float, default=1.0, help='weight of C1/C1s (library-available) queries, to move the class mix toward the test')
p.add_argument('--c3_reach', type=float, default=0.0, help='>0: reweight class-3 training queries (C3/C3L) so that the share whose truth\n'
               'has a one-edit database parent equals this value (novel-like natural products: 0.50; CV truths 0.86); needs\n'
               'work/class3_reach_struct.parquet')
p.add_argument('--splits', default='')
p.add_argument('--no_qw', action='store_true')
p.add_argument('--rr_out', default='', help='CV: write per-query reciprocal ranks (stage B and stage-A order) here')
p.add_argument('--no_gl2', action='store_true', help='ablation: leave out the additional GLACIER similarity features')
p.add_argument('--scores_out', default='', help='CV: write per-candidate out-of-fold stage-B scores (for restricted-list analyses)')
p.add_argument('--no_gen', action='store_true', help='ablation: database candidates only (generated rows and C3 queries removed)')
p.add_argument('--oof_override', default='', help='replace DB rows\' stageA by these OOF scores (stage A retrained on another mix)')
p.add_argument('--qw_mode', default='pmid', choices=['pmid', 'sid', 'target', 'docshift'], help='class-2 popularity down-weighting scheme')
p.add_argument('--route', default='', help='router dir (route_model.py): adds out-of-fold p_class1 and interaction features')
p.add_argument('--eval_sb', default='', help='CV: score this table\'s rows with the fold models trained on --sb (identical queries,\n'
               'other feature values, e.g. the old models on test-faithful inputs); reports and --scores_out use it')
p.add_argument('--eval_oof_override', default='', help='--oof_override for the --eval_sb table')
p.add_argument('--f32', action='store_true', help='memory: float64 feature columns stored as float32 (stageA / scoreB kept), scores\n'
               'written in row chunks (v11 tables are ~1.5x v10, whose CV peaked at 39 GB)')
p.add_argument('--save_folds', default='', help='CV pass 1: save fold boosters here (two-pass --eval_sb)')
p.add_argument('--score_folds', default='', help='CV pass 2: score --eval_sb rows with the fold boosters saved here (no training)')
p.add_argument('--check_scores', default='', help='CV pass 1: earlier --scores_out file of the same run; out-of-fold scoreB compared')
p.add_argument('--eval_gl', default='', help='GLACIER tables for the --eval_sb rows instead of --gl (frozen-ranker test of another\n'
               'GLACIER checkpoint: fold models trained with --gl features score rows whose gl_* come from these tables)')
a = p.parse_args()

gl = pd.concat([pd.read_parquet(f) for f in a.gl.split(',')], ignore_index=True).drop_duplicates(['qid', 'smiles'])
GLC = [c for c in gl.columns if c.startswith('gl_')]
_glm = [json.load(open(f + '.meta.json')) for f in a.gl.split(',') if os.path.exists(f + '.meta.json')]
assert len(_glm) == len(a.gl.split(',')) and all(m == _glm[0] for m in _glm), 'GLACIER feature tables lack (or disagree on) provenance'
GL_META = _glm[0]
qm = _split_map()
_EX = pd.read_parquet(a.extra) if a.extra else None
EXTRA = [c for c in _EX.columns if c not in ('qid', 'cond', 'db_idx')] if a.extra else []
EXTRA = EXTRA + [c + '_rk' for c in EXTRA]


def prepare(paths, oof_override, gl=gl):
    """Stage-B rows of the given tables: GLACIER columns, stage-A override, top-K database rows, hygiene, extras, relative features."""
    sb = pd.concat([pd.read_parquet(f) for f in paths.split(',')], ignore_index=True, sort=False)
    sb = sb.drop(columns=[c for c in GLC if c in sb]).merge(gl, on=['qid', 'smiles'], how='left')
    for c in GLC:
        sb[c] = sb[c].fillna(0.0)
    if a.no_gen:
        sb = sb[(sb.is_gen.fillna(0) != 1) & ~sb['cond'].isin(['C3', 'C3S', 'C3L'])].reset_index(drop=True)
    if oof_override:   # stage-A variant: its out-of-fold scores replace stageA on every database row (top-K re-selected below)
        ov = pd.read_parquet(oof_override).rename(columns={'stageA': 'stageA_ov'})
        sb = sb.merge(ov[['qid', 'cond', 'db_idx', 'stageA_ov']], on=['qid', 'cond', 'db_idx'], how='left')
        db = sb.is_gen.fillna(0) != 1
        miss = db & sb.stageA_ov.isna()
        # C3/C3S rows need scores re-computed without the truth (gen_stageB_data --rankerA); an OOF file has C1/C1s/C2 rows only
        assert not miss.any(), (f'stage-A override lacks {int(miss.sum())} database rows (conds {sorted(sb.loc[miss, "cond"].unique())}); '
                                'use --no_gen or an override that includes re-scored C3/C3S rows')
        sb.loc[db, 'stageA'] = sb.loc[db, 'stageA_ov']
        sb = sb.drop(columns='stageA_ov')
    if a.swap_fr:
        assert a.no_gen, 'generated rows have no patched fragmentation features: use --no_gen'
        from train_ranker_utils import swap_fr
        sb = swap_fr(sb, a.swap_fr, 'qid', relative=False); print('fragmentation features swapped (raw values):', a.swap_fr, flush=True)
    _db = sb.is_gen.fillna(0).values != 1
    _rk = sb[_db].groupby([sb.qid[_db], sb['cond'][_db]]).stageA.rank(ascending=False, method='first')
    _keep = ~_db; _keep[np.flatnonzero(_db)] = (_rk <= a.topk).values
    print('stage-B rows: database top-%d kept %d of %d database rows' % (a.topk, int((_keep & _db).sum()), int(_db.sum())), flush=True)
    sb = sb[_keep].reset_index(drop=True)
    from train_ranker_utils import training_hygiene
    sb = training_hygiene(sb, drop_orphans=not a.keep_orphans, drop_c1_dups=not a.keep_c1_dups).reset_index(drop=True)
    if a.extra:
        base = EXTRA[:len(EXTRA) // 2]
        sb = sb.merge(_EX, on=['qid', 'cond', 'db_idx'], how='left')
        _gk = sb.qid + '|' + sb['cond'].astype(str)
        for _c in base:   # within-query rank (fraction of candidates scoring higher), like the stage-A rank features
            sb[_c + '_rk'] = sb.groupby(_gk)[_c].rank(ascending=False, method='min', pct=True)
        print('extra features', EXTRA, 'available for', round(float(sb[EXTRA[0]].notna().mean()), 4), 'of rows', flush=True)
    if a.route:
        sb = sb.merge(pd.read_parquet(f'{a.route}/oof_p_class1.parquet'), on=['qid', 'cond'], how='left')
        print('router p_class1 available for', round(float(sb.p_class1.notna().mean()), 4), 'of rows', flush=True)
    if a.splits:
        sb = sb[sb.qid.map(qm).isin(set(a.splits.split(',')))].reset_index(drop=True)
    sb['qkey'] = sb.qid + '|' + sb['cond'].astype(str)
    out = pd.concat([add_stageB_relative(g) for _, g in sb.groupby('qkey', sort=False)], ignore_index=True)
    if a.f32:
        f64 = [c for c in out.columns if out[c].dtype == np.float64 and c not in ('stageA', 'scoreB')]
        out[f64] = out[f64].astype(np.float32)
    return out


assert not (a.save_folds and a.score_folds), 'pass 1 and pass 2 are separate runs'
assert not a.score_folds or (a.cv and a.eval_sb), '--score_folds needs --cv and --eval_sb'
sb = None if a.score_folds else prepare(a.sb, a.oof_override)   # pass 2 never loads the training table
EV = None
if a.eval_sb:   # CV only: fold models trained on --sb score the rows of this table (same queries, e.g. test-faithful patched inputs)
    assert a.cv, '--eval_sb needs --cv'
    _egl = gl
    if a.eval_gl:   # evaluation-only GLACIER features (provenance differs by design; columns must match)
        _egl = pd.concat([pd.read_parquet(f) for f in a.eval_gl.split(',')], ignore_index=True).drop_duplicates(['qid', 'smiles'])
        assert set(c for c in _egl.columns if c.startswith('gl_')) == set(GLC), 'eval GLACIER columns differ'
        print('evaluation rows use GLACIER tables', a.eval_gl, flush=True)
    EV = prepare(a.eval_sb, a.eval_oof_override, gl=_egl)
    print('evaluation table', a.eval_sb, 'rows', len(EV), 'queries', EV.qkey.nunique(), flush=True)
_gcs = [json.load(open(f.replace('.parquet', '.gencfg.json'))) if os.path.exists(f.replace('.parquet', '.gencfg.json')) else {}
        for f in a.sb.split(',')]
assert all(g == _gcs[0] for g in _gcs), f'stage-B tables were generated with different settings: {_gcs}'
_gc = _gcs[0]
FEATS = feature_list(dreams=_gc.get('DREAMS') == '1', npl=_gc.get('NPL') == '1', gl2=('gl_ent' in GLC) and not a.no_gl2, route=bool(a.route),
                     s2=a.feat_set == 's2')
FEATS = FEATS + [c for c in EXTRA if c not in FEATS]
FEATS = [c for c in FEATS if c not in set(x for x in a.drop.split(',') if x)]
if sb is not None:
    print('rows', len(sb), 'queries', sb.qkey.nunique(), 'gen frac', round(sb.is_gen.mean(), 3), flush=True)


def weights(df):
    w = np.ones(len(df)) if a.no_qw else {'sid': query_weights_sid, 'target': query_weights_target, 'pmid': query_weights, 'docshift': query_weights_docshift}[a.qw_mode](df, 'qkey')
    _, c2like = _truth_and_class2(df, 'qkey', 'in_tr')   # C1/C1s queries whose truth has no library spectra left are class 2
    c1 = np.isin(df['cond'].values, ['C1', 'C1s']) & ~df['qkey'].map(c2like).eq(True).values   # unmapped (no DB truth row) -> class 1
    w = w * np.where(df['cond'].values == 'C3', a.c3_weight, 1.0) * np.where(df['cond'].values == 'C3L', a.c3l_weight, 1.0) * np.where(c1, a.c1_weight, 1.0)
    if a.c3_reach > 0:   # class-3 realism: CV truths have database relatives far more often than real novel molecules
        rs = pd.read_parquet('work/class3_reach_struct.parquet').set_index('struct').db1
        c3 = np.isin(df['cond'].values, ['C3', 'C3L'])
        st = df['qid'].str.rsplit('_', n=1).str[0]
        db1 = st.map(rs).eq(True).values
        q3 = pd.DataFrame({'k': df['qkey'].values, 'c3': c3, 'db1': db1}).drop_duplicates('k')
        sh = float(q3[q3.c3].db1.mean()) if q3.c3.any() else a.c3_reach
        f = np.where(db1, a.c3_reach / max(sh, 1e-9), (1 - a.c3_reach) / max(1 - sh, 1e-9))
        w = w * np.where(c3, f, 1.0)
    return w


STAGED = [int(x) for x in a.staged.split(',') if x]
LGB = dict(objective='lambdarank', n_estimators=max(STAGED + [a.rounds]) if STAGED else a.rounds, learning_rate=0.05, num_leaves=31,
           min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, verbose=-1, lambdarank_truncation_level=30)
LGB.update(json.loads(a.lgb_params) if a.lgb_params else {})
print('LightGBM parameters', LGB, flush=True)


def fit(tr, seed):
    tr = tr[tr['cond'] != 'C3S']   # strict class-3 variants are for evaluation only
    if a.c3l_weight == 0:   # C3L evaluated but not trained (A/B of library-strict class-3 training on identical rows)
        tr = tr[tr['cond'] != 'C3L']
    tr = tr[tr.groupby('qkey').label.transform('any')].sort_values('qkey', kind='stable')
    m = lgb.LGBMRanker(**dict(LGB, random_state=seed + a.seed_offset))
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
    from train_ranker_utils import struct_fold
    if not a.score_folds:
        sb['struct'] = sb.qid.str.rsplit('_', n=1).str[0]
        structs = sb.struct.unique()
        fold = sb.struct.map(dict(zip(structs, struct_fold(structs, a.folds, a.fold_seed))))   # same map as stage A and stage 1
    TR = sb
    if a.save_folds:
        os.makedirs(a.save_folds, exist_ok=True)
        json.dump({'features': FEATS, 'lgb': LGB, 'folds': a.folds, 'fold_seed': a.fold_seed, 'seed_offset': a.seed_offset, 'sb': a.sb,
                   'gl': a.gl, 'topk': a.topk, 'drop': a.drop, 'c3_weight': a.c3_weight, 'c3l_weight': a.c3l_weight, 'c1_weight': a.c1_weight,
                   'qw_mode': a.qw_mode, 'no_qw': a.no_qw, 'c3_reach': a.c3_reach, 'f32': a.f32}, open(f'{a.save_folds}/meta.json', 'w'))
    if a.score_folds:
        _meta = json.load(open(f'{a.score_folds}/meta.json'))
        assert _meta['features'] == FEATS, 'saved fold boosters use another feature list'
        assert (_meta['folds'], _meta['fold_seed'], _meta['sb'], _meta['gl'], _meta['topk']) == (a.folds, a.fold_seed, a.sb, a.gl, a.topk), _meta
    if EV is not None:
        sb = EV
        sb['struct'] = sb.qid.str.rsplit('_', n=1).str[0]
        structs = sb.struct.unique()
    efold = sb.struct.map(dict(zip(structs, struct_fold(structs, a.folds, a.fold_seed))))
    sb['scoreB'] = np.nan
    for k in range(a.folds):
        if a.score_folds:   # pass 2: the booster saved by pass 1 for this fold
            bst = lgb.Booster(model_file=f'{a.score_folds}/fold{k}.txt')
            assert bst.feature_name() == FEATS, 'fold booster feature names differ'
            sb.loc[efold == k, 'scoreB'] = bst.predict(sb.loc[efold == k, FEATS])
            continue
        m = fit(TR[fold != k], k)
        if a.save_folds:   # pass 1: save, then assert the reloaded booster predicts identically on a sample of this fold's rows
            m.booster_.save_model(f'{a.save_folds}/fold{k}.txt')
            _smp = sb.loc[efold == k, FEATS].iloc[::97]
            _d = np.abs(lgb.Booster(model_file=f'{a.save_folds}/fold{k}.txt').predict(_smp) - m.predict(_smp)).max()
            assert _d <= 1e-9, f'fold {k}: reloaded booster differs by {_d}'
            print(f'fold {k}: booster saved, reload round trip max |d| {_d:.3g} on {len(_smp)} rows', flush=True)
        sb.loc[efold == k, 'scoreB'] = m.predict(sb.loc[efold == k, FEATS])
        for ks in STAGED:
            sb.loc[efold == k, f'scoreB_k{ks}'] = m.predict(sb.loc[efold == k, FEATS], num_iteration=ks)
    print(mrr_report(sb, 'scoreB').to_string())
    if a.check_scores:   # pass 1: same run as an earlier --scores_out file -> identical rows, (near-)identical scores
        _o = pd.read_parquet(a.check_scores, columns=['qkey', 'db_idx', 'smiles', 'scoreB'])
        assert len(_o) == len(sb) and (_o.qkey.values == sb.qkey.values).all() and (_o.smiles.values == sb.smiles.values).all(), 'row order differs'
        _d = np.abs(_o.scoreB.values.astype(np.float64) - sb.scoreB.values.astype(np.float64))
        print(f'check vs {a.check_scores}: rows {len(sb)} | max |d scoreB| {_d.max():.3g} | mean {_d.mean():.3g} | exact {(_d == 0).mean():.4f}', flush=True)
    sb['stageA_f'] = sb.stageA.fillna(-1e9)
    print('stage-A order (DB only, gen at bottom):'); print(mrr_report(sb, 'stageA_f').to_string())
    if a.scores_out:
        keep = ['qkey', 'qid', 'cond', 'label', 'is_gen', 'in_tr', 'scoreB', 'db_idx', 'smiles', 'formula_id'] + [c for c in FEATS if c not in ('in_tr', 'is_gen')]
        keep += ['n_sid', 'in_pc', 'in_coc', 'n_pmid', 'n_syn', 'lib_max']   # evaluation columns, kept even when dropped from the model
        cols_ = [c for c in dict.fromkeys(keep) if c in sb]
        if a.f32:   # chunked write: no full copy of the frame
            import pyarrow as pa, pyarrow.parquet as pq
            wr = None
            for i0 in range(0, len(sb), 1_000_000):
                ch = sb.iloc[i0:i0 + 1_000_000][cols_].assign(split=lambda x: x.qid.map(qm))
                tb = pa.Table.from_pandas(ch, preserve_index=False)
                wr = wr or pq.ParquetWriter(a.scores_out, tb.schema)
                wr.write_table(tb.cast(wr.schema))
            wr.close()
        else:
            sb[cols_].assign(split=sb.qid.map(qm)).to_parquet(a.scores_out)
        for ks in STAGED:   # same rows, stage-B score after ks rounds
            sb[[c for c in dict.fromkeys(keep) if c in sb and c != 'scoreB'] + [f'scoreB_k{ks}']].rename(columns={f'scoreB_k{ks}': 'scoreB'}) \
                .assign(split=sb.qid.map(qm)).to_parquet(a.scores_out.replace('.parquet', f'_k{ks}.parquet'))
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
    from train_ranker_utils import read_fcfg
    assert not a.swap_fr, 'models trained on patched fragmentation features need the matching featurize settings first'
    json.dump({'features': FEATS, 'fcfg': read_fcfg(a.sb.split(',')), 'lgb': LGB, 'feat_set': a.feat_set, 'topk': a.topk, 'stageb_version': 2, 'c3_weight': a.c3_weight, 'c3l_weight': a.c3l_weight, 'c1_weight': a.c1_weight, 'gen': gen, 'no_gen': bool(a.no_gen),
               'route': bool(a.route), 'glacier': GL_META},
              open(f'{a.out}/features.json', 'w'))
    imp = pd.Series(np.mean([m.booster_.feature_importance('gain') for m in ms], 0), index=FEATS).sort_values(ascending=False)
    print((imp / imp.sum()).head(20).round(4).to_string())
