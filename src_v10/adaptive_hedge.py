"""Adaptive hedge test (offline, stage-B CV scores): per query, P3 = out-of-fold probability that the query is class 3 (C3 vs C1/C1s/C2;
LightGBM on list-level features of the unhedged stage-B list), generated rows lose pen(q) = a + b * (1 - P3) within-list SDs. Compared
with the uniform hedge on J_R = 0.164 C1 + 0.335 C2obs + e3R C3R_w (NP splits, lockbox excluded, vs the database-only reference).
Usage: python adaptive_hedge.py GEN_SCORES DB_SCORES [--e3r 0.19]"""
import sys, os, argparse, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, lightgbm as lgb
import compare_paired as CP
from train_ranker_utils import struct_fold
p = argparse.ArgumentParser(); p.add_argument('gen'); p.add_argument('db'); p.add_argument('--e3r', type=float, default=0.19)
a = p.parse_args()
spl = ['H_np', 'H_coc', 'R_nl']
cols = ['qkey', 'qid', 'cond', 'split', 'label', 'in_tr', 'in_pc', 'in_coc', 'n_sid', 'is_gen', 'scoreB', 'gl_max', 'lib_max', 'stageA']
G = pd.read_parquet(a.gen, columns=cols); G = G[G.split.isin(spl) & G['cond'].isin(['C1', 'C1s', 'C2', 'C3'])].copy()
G['is_gen'] = G.is_gen.fillna(0).values == 1
G['sd'] = G.groupby('qkey').scoreB.transform('std').fillna(1.0).clip(lower=1e-6)
G['z'] = (G.scoreB - G.groupby('qkey').scoreB.transform('mean')) / G.sd
# list-level features (no labels): best DB / best generated z-score, gap, generated count in the top 5, best DB library match / GLACIER
def qfeat(g):
    db = g[~g.is_gen]; ge = g[g.is_gen]; o = g.sort_values('scoreB', ascending=False)
    zdb = db.z.max() if len(db) else -9; zge = ge.z.max() if len(ge) else -9
    tdb = db.sort_values('scoreB', ascending=False).head(1)
    return pd.Series({'zdb': zdb, 'zge': zge, 'gap': zge - zdb, 'ngen5': o.head(5).is_gen.sum(), 'ngen1': float(o.is_gen.iloc[0]),
                      'lib_top': float(tdb.lib_max.iloc[0]) if len(tdb) else 0.0, 'gl_dbtop': float(tdb.gl_max.iloc[0]) if len(tdb) else 0.0,
                      'gl_gentop': float(ge.sort_values('scoreB', ascending=False).gl_max.iloc[0]) if len(ge) else 0.0,
                      'sA_top': float(db.stageA.max()) if len(db) else 0.0, 'n': len(g), 'c3': float(g['cond'].iloc[0] == 'C3'),
                      'qid': g.qid.iloc[0]})
Q = G.groupby('qkey').apply(qfeat)
Q['struct'] = Q.qid.str.rsplit('_', n=1).str[0]
F = ['zdb', 'zge', 'gap', 'ngen5', 'ngen1', 'lib_top', 'gl_dbtop', 'gl_gentop', 'sA_top', 'n']
fold = struct_fold(Q.struct.values, 5, 0)
Q['p3'] = np.nan
for k in range(5):
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50, verbose=-1)
    m.fit(Q.loc[fold != k, F], Q.c3[fold != k])
    Q.loc[fold == k, 'p3'] = m.predict_proba(Q.loc[fold == k, F])[:, 1]
from sklearn.metrics import roc_auc_score
print('P3 out-of-fold AUC (C3 vs C1/C1s/C2):', round(roc_auc_score(Q.c3, Q.p3), 4), flush=True)
G = G.merge(Q[['p3']], left_on='qkey', right_index=True)
Dq = CP.per_query(a.db, 'scoreB', spl)
rs = pd.read_parquet('work/class3_reach_struct.parquet').set_index('struct')
def evaluate(score):
    rows = []
    for qk, g in G.groupby('qkey', sort=False):
        if g.label.any():
            s = g[score].values; t = s[g.label.values].max(); r = 1 + int((s > t).sum()); rr = 1.0 / r if r <= 25 else 0.0
        else:
            rr = 0.0
        rows.append((qk, rr))
    Rg = pd.DataFrame(rows, columns=['qkey', 'rr'])
    Gq = CP.per_query(a.gen, 'scoreB', spl)[['qkey', 'struct', 'cls', 'obscure']].merge(Rg, on='qkey')
    A = pd.concat([Dq[['qkey', 'rr']], Gq[~Gq.qkey.isin(set(Dq.qkey))][['qkey']].assign(rr=0.0)])
    m = Gq.merge(A, on='qkey', suffixes=('_b', '_a')); m['d'] = m.rr_b - m.rr_a
    m = m[~m.struct.map(lambda x: int(hashlib.md5(f'lockbox:{x}'.encode()).hexdigest()[:8], 16) % 5 == 0)]
    c1 = m[m.cls == 'class1'].d.mean(); c2o = m[(m.cls == 'class2') & m.obscure.eq(True)].d.mean()
    x = m[(m.cls == 'class3') & m.struct.map(rs.lib1).eq(False).values]
    db1 = x.struct.map(rs.db1).eq(True).values; sh = db1.mean(); w = np.where(db1, 0.5 / sh, 0.5 / (1 - sh))
    c3r = np.average(x.d, weights=w)
    return c1, c2o, c3r, 0.164 * c1 + 0.335 * c2o + a.e3r * c3r
res = []
for pen in [0.5, 1.0, 1.5]:
    G['s'] = G.scoreB - pen * G.sd * G.is_gen
    res.append(('uniform', pen, 0.0) + evaluate('s'))
for a0 in [0.0, 0.5]:
    for b in [1.0, 1.5, 2.0, 3.0]:
        G['s'] = G.scoreB - (a0 + b * (1 - G.p3)) * G.sd * G.is_gen
        res.append(('adaptive', a0, b) + evaluate('s'))
R = pd.DataFrame(res, columns=['kind', 'a', 'b', 'dC1', 'dC2obs', 'dC3R', 'dJR'])
print(R.round(5).sort_values('dJR', ascending=False).to_string(index=False))
