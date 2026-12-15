"""Stage-B table with a retrained stage A (review plan #4 and other stage-A variants), without regenerating candidates:
  C1/C1s/C2 database rows: stageA from the new model's out-of-fold file (cv_ranker --oof_out)
  C3/C3S database rows:    stageA re-computed by the new fold model that holds the query structure out, on the stored truth-removed
                           features (gen_stageB_data.rescore_without stored them; the rows are its top-K)
  generated isomers (gen_src 0): gen_parent_stageA / gen_parent_rank re-mapped to the new score and rank of the same parent row
                           (parent = the database row at that rank in the old order); edits from analogs have no database parent.
Check first: the OLD fold models applied to the stored rows must reproduce the stored stageA (C3/C3S) and the old OOF (C1/C1s/C2).
The generated pool itself still comes from the old stage A's parents (a v10 rebuild regenerates it).
Usage: python sb_override.py --sb sb_patched.parquet --oof oofA_new.parquet --rankerA rankerA_new --old_rankerA rankerA_v9 --out sb_new.parquet"""
import sys, os, argparse, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, lightgbm as lgb
from train_ranker_utils import struct_fold

p = argparse.ArgumentParser()
p.add_argument('--sb', required=True)
p.add_argument('--oof', required=True)
p.add_argument('--rankerA', required=True, help='new fold models; comma-separated dirs = a bag (fold-seed bagging): C3/C3S/C3L rows get\n'
               'the mean of each dir\'s held-out model, matching an OOF file blended by the mean (blend_oof --method mean)')
p.add_argument('--old_rankerA', required=True)
p.add_argument('--old_sb', default='', help='unpatched stage-B table for the reproduction check (default: --sb)')
p.add_argument('--out', required=True)
a = p.parse_args()


def fold_models(d):
    cfg = json.load(open(f'{d}/features.json'))
    return cfg['features'], [lgb.Booster(model_file=f'{d}/lgb_seed{k}.txt') for k in range(cfg.get('folds', 5))], cfg.get('fold_seed', 0)


def predict_oof(df, feats, models, seed):
    s = np.full(len(df), np.nan)
    fk = struct_fold(df.qid.str.rsplit('_', n=1).str[0].values, len(models), seed)
    for k, b in enumerate(models):
        m = fk == k
        if m.any():
            s[m] = b.predict(df.loc[m, feats])
    return s


sb = pd.read_parquet(a.sb)
db = sb.is_gen.fillna(0).values != 1
c3 = db & sb['cond'].isin(['C3', 'C3S', 'C3L']).values
c12 = db & ~c3
print(f'rows {len(sb)} | database {db.sum()} (C1/C1s/C2 {c12.sum()}, C3/C3S {c3.sum()}) | generated {(~db).sum()}', flush=True)

# 1. reproduction check with the old models on the unpatched table
old = pd.read_parquet(a.old_sb) if a.old_sb else sb
assert len(old) == len(sb) and (old.qid.values == sb.qid.values).all() and (old.db_idx.fillna(-1).values == sb.db_idx.fillna(-1).values).all()
fo, mo, so = fold_models(a.old_rankerA)
r3 = predict_oof(old[c3].reset_index(drop=True), fo, mo, so)
dev3 = np.abs(r3 - old.stageA.values[c3])
r12 = predict_oof(old[c12].reset_index(drop=True), fo, mo, so)
dev12 = np.abs(r12 - old.stageA.values[c12])
print(f'old models on stored rows: C3/C3S max |diff| {dev3.max():.3g} (rows > 1e-6: {int((dev3 > 1e-6).sum())}) | '
      f'C1/C1s/C2 max |diff| {dev12.max():.3g} (rows > 1e-6: {int((dev12 > 1e-6).sum())})', flush=True)
assert dev3.max() < 1e-6, 'stored C3/C3S features do not reproduce the stored stage-A scores'

# 2. new scores
BAG = [fold_models(d) for d in a.rankerA.split(',')]


def predict_bag(df):
    return np.mean([predict_oof(df, f_, m_, s_) for f_, m_, s_ in BAG], 0)


new = sb.stageA.values.astype(np.float64).copy()
new[c3] = predict_bag(sb[c3].reset_index(drop=True))
ov = pd.read_parquet(a.oof).rename(columns={'stageA': 'stageA_ov'})
m = sb.loc[c12, ['qid', 'cond', 'db_idx']].merge(ov[['qid', 'cond', 'db_idx', 'stageA_ov']], on=['qid', 'cond', 'db_idx'], how='left')
assert m.stageA_ov.notna().all(), f'OOF lacks {int(m.stageA_ov.isna().sum())} database rows'
new[c12] = m.stageA_ov.values
d12 = predict_bag(sb[c12].reset_index(drop=True))   # stored rows + new models vs the new OOF (same inputs?)
dd = np.abs(d12 - new[c12])
print(f'new models on stored C1/C1s/C2 rows vs new OOF: max |diff| {dd.max():.3g} (rows > 1e-6: {int((dd > 1e-6).sum())})', flush=True)

# 3. parents of generated isomers: old rank -> parent row -> new score and rank
sb['stageA_old'] = sb.stageA.values
sb.loc[db, 'stageA'] = new[db]
dbf = sb[db][['qid', 'cond', 'stageA_old', 'stageA']].copy()
dbf['rk_old'] = dbf.groupby(['qid', 'cond']).stageA_old.rank(ascending=False, method='first')
dbf['rk_new'] = dbf.groupby(['qid', 'cond']).stageA.rank(ascending=False, method='first')
par = dbf[dbf.rk_old <= 10].set_index(['qid', 'cond', 'rk_old'])
g0 = (~db) & (sb.gen_src.values == 0) & sb.gen_parent_rank.notna().values
key = pd.MultiIndex.from_arrays([sb.qid.values[g0], sb['cond'].values[g0], sb.gen_parent_rank.values[g0].astype(float)])
hit = par.reindex(key)
okp = hit.stageA.notna().values
chk = np.abs(hit.stageA_old.values[okp] - sb.gen_parent_stageA.values[g0][okp])
print(f'generated isomers {g0.sum()} | parent found {okp.sum()} | stored parent score reproduced: max |diff| {chk.max() if len(chk) else 0:.3g}, '
      f'rows > 1e-5: {int((chk > 1e-5).sum())}', flush=True)
idx = np.flatnonzero(g0)[okp]
sb.loc[sb.index[idx], 'gen_parent_stageA'] = hit.stageA.values[okp]
sb.loc[sb.index[idx], 'gen_parent_rank'] = hit.rk_new.values[okp]
print('parent rank changes:', int((hit.rk_new.values[okp] != hit.index.get_level_values(2).values[okp]).sum()), 'of', int(okp.sum()), flush=True)
sb = sb.drop(columns='stageA_old')
sb.to_parquet(a.out)
for ext in ('.fcfg.json', '.gencfg.json'):
    src = a.sb.replace('.parquet', ext)
    if os.path.exists(src):
        c = json.load(open(src))
        if ext == '.fcfg.json':
            c.setdefault('cv', {})['stageA_override'] = ','.join(os.path.basename(x) for x in a.rankerA.split(','))
        json.dump(c, open(a.out.replace('.parquet', ext), 'w'), indent=1)
print('wrote', a.out, sb.shape)
