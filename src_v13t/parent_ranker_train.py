"""Learned database-edit parent ranker (v13) — training + out-of-fold evaluation. Rows: candidate dumps of the production generator
(gen_stageB_data --dump_parents; C3S / C3L tasks) labelled by parent_ranker_label.py. Training and scoring use only the POOL rows
(genpool.dbpar_candidates: union of the task's top-400 by z Morgan / z ll / simll plus production's per-window MACCS top-40), as the
generator scores them. LightGBM LambdaRank with the parameters of parent_ranker_cv.py (300 rounds, 31 leaves, ...; categorical edit_id),
one contiguous group per task (qid, cond) sorted by MACCS rank, tasks without a true parent in the pool left out of training.
Folds = the pipeline's train_ranker_utils.struct_fold(qid prefix, 5, 0) (the dump's fold column, re-checked): fold model k is trained on
the other folds' tasks and is what gen_stageB_data applies to structures of fold k (CV generation, out-of-fold); all.txt is trained on
every task (Kaggle inference only). Writes <out>/fold0..4.txt, all.txt, features.json (feature list, candidate settings, parameters,
training provenance, out-of-fold recall), oof.parquet + oof_tasks.parquet + oof_ranks.parquet.
Evaluation (definitions of parent_ranker_cv.py, per task with a true parent in the pool): position of the first true parent under
(a) production simll (z of the encoder ll + z of Morgan max over the in40 rows; 'strict': z recomputed after removing rows with Morgan
>= 0.7 to the truth) and (b) the out-of-fold model score (strict: same removal); recall@40/80/160 overall and for the no-library subset
(lib1 False), per variant, paired bootstrap 95% CI of the difference; 'no-absent' = tasks in which GEN_C3_HIDDEN removed no window
row (audit F1 check: the gain must not come from the tasks with hidden training-only relatives). The production arm of C3S tasks is
'strict' (C3S excludes those parents), of C3L tasks 'loose'. Dumps must carry feat_code and cand.c3_hidden (gen_stageB_data with
GEN_C3_HIDDEN=1); feat_code is copied into features.json and asserted by genpool.dbpar_model_cfg.
Usage (project root): python src_v13/parent_ranker_train.py --dump D1.parquet[,D2.parquet] --out work/parent_ranker_v13 [--threads 4]"""
import sys, os, argparse, json, time, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('OMP_WAIT_POLICY', 'PASSIVE')   # loaded machine: LightGBM spin-waiting is 10x slower (models identical)
import numpy as np, pandas as pd, lightgbm as lgb
from train_ranker_utils import struct_fold

FEATS = ['maccs_sim', 'maccs_rk', 'log_win', 'edit_id', 'edit_sign', 'edit_dm', 'nl_sup', 'mll', 'mll_z', 'mor_max', 'mor_mean3', 'mor_A1',
         'mor_an1', 'mor_z', 'n_heavy', 'n_sid', 'n_pmid', 'in_pc', 'in_coc', 'in_tr', 'tr_nlib', 'np_likeness', 'coc_annot', 'n_org', 'll',
         'll_z', 'll_rk', 'simll']   # = genpool.DBPAR_FEATS (asserted against the dump sidecar)
CAT = ['edit_id']
PARAMS = dict(objective='lambdarank', learning_rate=0.05, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambdarank_truncation_level=200, verbose=-1, seed=0)   # parent_ranker_cv.py
ap = argparse.ArgumentParser()
ap.add_argument('--dump', required=True, help='comma-separated dumps (gen_stageB_data --dump_parents)')
ap.add_argument('--labels', default='', help='comma-separated label files (default <dump>_labels.parquet)')
ap.add_argument('--out', default='work/parent_ranker_v13')
ap.add_argument('--rounds', type=int, default=300)
ap.add_argument('--threads', type=int, default=4)
ap.add_argument('--conds', default='C3S,C3L', help='task variants used for training and evaluation')
ap.add_argument('--drop_excl', action='store_true', help='leave C3S rows flagged excl (Morgan >= 0.7 to the truth) out of training')
ap.add_argument('--boot', type=int, default=2000)
A = ap.parse_args()


def md5_file(p):
    h = hashlib.md5()
    with open(p, 'rb') as fh:
        for blk in iter(lambda: fh.read(1 << 24), b''):
            h.update(blk)
    return h.hexdigest()


def zs(x):
    return (x - x.mean()) / (x.std() + 1e-6)


def load():
    """Pool rows of every dump with their labels. Labels are aligned with the dump BY POSITION (parent_ranker_label writes them in the
    dump's row order; checked: same row count, db_row and task of every row); per-row strings are avoided (tasks -> integer ids, task
    metadata in a small table), so tens of millions of rows fit in a few GB."""
    import pyarrow.parquet as pq
    dumps = A.dump.split(','); labs = A.labels.split(',') if A.labels else [d.replace('.parquet', '_labels.parquet') for d in dumps]
    assert len(dumps) == len(labs)
    sides = [json.load(open(d.replace('.parquet', '.json'))) for d in dumps]
    for s in sides:
        assert s['feats'] == FEATS, 'dump written with another feature list'
        assert s.get('feat_code'), 'dump written before the candidate-feature code md5 was recorded (and before the audit F1 fix): re-dump'
        assert s['feat_code'] == sides[0]['feat_code'], 'dumps written by different candidate-feature code (genpool.dbpar_feat_md5)'
        assert s['cand'].get('c3_hidden') is True, 'dump written without GEN_C3_HIDDEN=1 (CV-only knockout signature, audit F1): re-dump'
        assert s['cand'] == sides[0]['cand'], f"dumps with different candidate settings: {s['cand']} vs {sides[0]['cand']}"
        assert s['enc_md5'] == sides[0]['enc_md5'], 'dumps written with different encoders (ll features would not be comparable)'
        g0 = {k: v for k, v in sides[0]['gen'].items() if k not in ('GEN_DBPAR_SCORE', 'GEN_DBPAR_PRE', 'GEN_DBPAR_EDIT', 'GEN_DBPAR',
                                                                     'GEN_DBPAR_POOL', 'GEN_DBPAR_K0', 'GEN_DBPAR_MODEL_MD5')}
        g1 = {k: v for k, v in s['gen'].items() if k in g0}
        assert g1 == g0, f"dumps from different generator code / settings: {s['gen']} vs {sides[0]['gen']}"
    conds = set(A.conds.split(','))
    parts, metas, n_task, n_allpos = [], [], 0, 0
    for d, l in zip(dumps, labs):
        X = pq.read_table(d, columns=['qid', 'cond', 'struct', 'fold', 'n_absent', 'db_row', 'in40', 'excl'] + FEATS, filters=[('pool', '==', True)],
                          read_dictionary=['qid', 'cond', 'struct']).to_pandas()
        Lb = pq.read_table(l, columns=['qid', 'cond', 'db_row', 'label', 'near', 'lib1'], filters=[('pool', '==', True)],
                           read_dictionary=['qid', 'cond']).to_pandas()
        assert len(X) == len(Lb) and np.array_equal(X.db_row.values, Lb.db_row.values), f'{l} is not aligned with {d} (relabel this dump)'
        for c in ('qid', 'cond'):   # same task on every row (dictionary codes mapped between the two files; no per-row strings)
            mp = pd.Index(X[c].cat.categories).get_indexer(Lb[c].cat.categories)
            assert (mp[Lb[c].cat.codes.values] == X[c].cat.codes.values).all(), f'{l}: {c} misaligned with {d}'
        tk = pd.read_parquet(l.replace('.parquet', '_tasks.parquet'), columns=['cond', 'n_pos'])
        n_allpos += int((tk.n_pos[tk['cond'].isin(conds)] > 0).sum())   # a true parent among ALL candidates (pool or not)
        keep = X['cond'].isin(conds).values
        X = X[keep].reset_index(drop=True); Lb = Lb[keep].reset_index(drop=True)
        qc, cc = X.qid.cat.codes.values.astype(np.int64), X['cond'].cat.codes.values.astype(np.int64)
        st = np.r_[True, (qc[1:] != qc[:-1]) | (cc[1:] != cc[:-1])]   # tasks are contiguous in a dump
        tid = np.cumsum(st) - 1 + n_task
        M = pd.DataFrame({'task': tid[st], 'qid': X.qid.values[st].astype(str), 'cond': X['cond'].values[st].astype(str),
                          'struct': X.struct.values[st].astype(str), 'fold': X.fold.values[st].astype(int), 'lib1': Lb.lib1.values[st].astype(bool),
                          'n_absent': X.n_absent.values[st].astype(int)})
        assert not M.duplicated(['qid', 'cond']).any(), f'{d}: a task is not contiguous'
        n_task += len(M)
        P = X[['fold', 'db_row', 'in40', 'excl'] + FEATS].copy()
        P['task'] = tid; P['label'] = Lb.label.values.astype(bool); P['near'] = Lb.near.values.astype(bool)
        parts.append(P); metas.append(M); del X, Lb
    D = pd.concat(parts, ignore_index=True); del parts
    T = pd.concat(metas, ignore_index=True)
    assert (T.task.values == np.arange(len(T))).all()
    assert not T.duplicated(['qid', 'cond']).any(), 'the same task appears in more than one dump'
    T = T.sort_values(['qid', 'cond'], kind='stable').reset_index(drop=True)   # task ids in (qid, cond) order: the training row order
    new_id = np.empty(len(T), np.int64); new_id[T.task.values] = np.arange(len(T))   # does not depend on how the dumps were split / ordered
    D['task'] = new_id[D.task.values]; T['task'] = np.arange(len(T))
    fm = dict(zip(T.struct.unique(), struct_fold(T.struct.unique(), 5, 0)))
    assert (T.struct.map(fm).values == T.fold.values).all(), 'dump fold column != struct_fold(qid prefix, 5, 0)'
    assert (T.qid.str.rsplit('_', n=1).str[0] == T.struct).all()
    D['cond_c'] = (T['cond'].values[D.task.values] == 'C3S')   # per-row variant flag (training option --drop_excl)
    D = D.sort_values(['task', 'maccs_rk', 'db_row'], kind='stable').reset_index(drop=True)   # contiguous groups (parent_ranker_cv order)
    return D, T, sides, dumps, labs, n_allpos


def fit(D, m):
    Xt = D.loc[m, FEATS].to_numpy(np.float32)
    grp = D.loc[m].groupby('task', sort=False).size().values   # tasks are contiguous after the sort
    ds = lgb.Dataset(Xt, D.loc[m, 'label'].astype(int).values, group=grp, feature_name=FEATS, categorical_feature=CAT, free_raw_data=True)
    return lgb.train(dict(PARAMS, num_threads=A.threads), ds, num_boost_round=A.rounds)


def evaluate(D, T):
    """parent_ranker_cv.py definitions; rows in ascending db_row order (production's tie order)."""
    rows = []
    for t, g in D.sort_values(['task', 'db_row'], kind='stable').groupby('task', sort=False):
        rec = dict(task=t, qid=T.qid.values[t], cond=T['cond'].values[t], lib1=bool(T.lib1.values[t]), absent=bool(T.n_absent.values[t] > 0))
        for ex in ['loose', 'strict']:
            h = g if ex == 'loose' else g[~g.near.values]
            lab = h.label.values
            if not lab.any():
                rec[f'{ex}_prod'] = rec[f'{ex}_model'] = np.inf
                continue
            p40 = h.in40.values
            sp = np.full(len(h), -np.inf)
            if p40.any():
                llv = h.ll.values[p40]; okk = np.isfinite(llv)
                zl = np.where(okk, (llv - llv[okk].mean()) / (llv[okk].std() + 1e-6), -np.inf) if okk.any() else np.zeros(len(llv))
                sp[p40] = zl + zs(h.mor_max.values[p40])
            o = np.argsort(-sp, kind='stable'); pos = np.flatnonzero(lab[o] & np.isfinite(sp[o]))
            rec[f'{ex}_prod'] = pos[0] if len(pos) else np.inf
            o = np.argsort(-h.oof.values, kind='stable'); pos = np.flatnonzero(lab[o])
            rec[f'{ex}_model'] = pos[0] if len(pos) else np.inf
        rows.append(rec)
    Rk = pd.DataFrame(rows); rng = np.random.default_rng(1); out = []
    for cond in ['all'] + sorted(Rk['cond'].unique()):
        Rc = Rk if cond == 'all' else Rk[Rk['cond'] == cond]
        for ex in ['loose', 'strict']:
            for N in [40, 80, 160]:
                for sub, msk in [('all', np.ones(len(Rc), bool)), ('no-lib', ~Rc.lib1.values), ('no-absent', ~Rc.absent.values)]:
                    if not msk.any():
                        continue
                    a_ = (Rc[f'{ex}_prod'].values[msk] < N).astype(float); b_ = (Rc[f'{ex}_model'].values[msk] < N).astype(float); dd = b_ - a_
                    bs = np.array([dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(A.boot)])
                    out.append(dict(cond=cond, arm=ex, N=N, subset=sub, n=int(msk.sum()), production=round(a_.mean(), 4), learned=round(b_.mean(), 4),
                                    diff=round(dd.mean(), 4), lo=round(float(np.quantile(bs, .025)), 4), hi=round(float(np.quantile(bs, .975)), 4)))
    return Rk, pd.DataFrame(out)


def main():
    t0 = time.time()
    D, T, sides, dumps, labs, n_allpos = load()
    has = D.groupby('task').label.transform('any').values
    trainable = has & ~(A.drop_excl & D.excl.values & D.cond_c.values)
    if A.drop_excl:
        has_tr = pd.Series(D.label.values & trainable).groupby(D.task.values).transform('any').values
        trainable &= has_tr
    print(f'pool rows {len(D)} | tasks {len(T)} | with a true parent: among all candidates {n_allpos}, in the pool '
          f'{D.loc[has, "task"].nunique()} | positives in the pool {int(D.label.sum())} | by variant:', flush=True)
    cv = T['cond'].values[D.task.values]
    print(pd.DataFrame({'cond': cv, 'task': D.task.values, 'label': D.label.values}).groupby('cond').apply(
        lambda g: pd.Series(dict(tasks=g.task.nunique(), tasks_pos=g.loc[g.label, 'task'].nunique(), rows=len(g), pos=int(g.label.sum()))),
        include_groups=False).to_string(), flush=True)
    os.makedirs(A.out, exist_ok=True)
    D['oof'] = np.nan
    imp = np.zeros(len(FEATS))
    for k in range(5):
        tr = trainable & (D.fold.values != k); te = D.fold.values == k
        assert tr.any(), f'fold {k}: no training task with a true parent (too few tasks)'
        m = fit(D, tr)
        m.save_model(f'{A.out}/fold{k}.txt')
        if te.any():
            D.loc[te, 'oof'] = m.predict(D.loc[te, FEATS].to_numpy(np.float32), num_threads=A.threads)
        print(f'fold {k}: trained on {D.loc[tr, "task"].nunique()} tasks, scored {D.loc[te, "task"].nunique()} held-out tasks '
              f'({time.time() - t0:.0f}s)', flush=True)
    ma = fit(D, trainable)
    ma.save_model(f'{A.out}/all.txt')
    imp = ma.feature_importance('gain'); imp = imp / max(imp.sum(), 1e-12)
    Rk, Tb = evaluate(D[has], T)
    D[['task', 'db_row', 'label', 'oof']].to_parquet(f'{A.out}/oof.parquet')   # task ids -> oof_tasks.parquet (qid, cond, struct, fold, lib1)
    T.to_parquet(f'{A.out}/oof_tasks.parquet')
    Rk.to_parquet(f'{A.out}/oof_ranks.parquet')
    pd.set_option('display.width', 200)
    print(Tb.to_string(index=False))
    prod_arm = Tb[((Tb['cond'] == 'C3S') & (Tb.arm == 'strict')) | ((Tb['cond'] == 'C3L') & (Tb.arm == 'loose'))]
    print('production arms (C3S strict, C3L loose):'); print(prod_arm.to_string(index=False))
    top = sorted(zip(FEATS, imp), key=lambda x: -x[1])
    print('feature importance (all-task model, gain share):', ', '.join(f'{f} {v:.3f}' for f, v in top[:14]))
    cfg = dict(features=FEATS, categorical=CAT, folds=5, fold_seed=0, fold_rule='train_ranker_utils.struct_fold(qid prefix, 5, 0)',
               cand=sides[0]['cand'], feat_code=sides[0]['feat_code'],   # asserted by genpool.dbpar_model_cfg (= dbpar_feat_md5 of the generator)
               params=dict(PARAMS, num_threads=A.threads), rounds=A.rounds, group_order='task, maccs_rk, db_row',
               models=[f'fold{k}.txt' for k in range(5)] + ['all.txt'], lightgbm=lgb.__version__, drop_excl=bool(A.drop_excl),
               conds=sorted(set(A.conds.split(','))), enc=sides[0]['enc'], enc_md5=sides[0]['enc_md5'], gen=sides[0]['gen'],
               train=dict(dumps=[dict(path=d, md5=md5_file(d), tasks=s['tasks'], rows=s['rows'], variants=s['variants']) for d, s in zip(dumps, sides)],
                          labels=[dict(path=l, md5=md5_file(l)) for l in labs], pool_rows=int(len(D)), tasks=int(len(T)),
                          tasks_with_parent=int(D.loc[has, 'task'].nunique()), positives=int(D.label.sum()),
                          train_rows_all_model=int(trainable.sum())),
               oof=Tb.to_dict(orient='records'), importance={f: round(float(v), 5) for f, v in top})
    json.dump(cfg, open(f'{A.out}/features.json', 'w'), indent=1)
    print('wrote', A.out, f'({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
