"""Leaderboard predictions from paired CV (written before the results arrive). Hedges stage-B CV score files as deployed (generated rows
-PEN within-list SD), compares B against A with compare_paired.per_query (NP splits, lockbox excluded, true classes) and converts
class differences to LB units with the probe-implied shares: dLB = 0.168 dC1 + 0.33 dC2 (C2 = obscure-truth class 2, the documentation
regime of real class 2) + E3R dC3R (class3R reach-reweighted; E3R = 0.5 x real/CV ratio, 0.19 from v5gen).
Usage: python predict_lb.py A.parquet B.parquet [--pen_a 1.0 --pen_b 1.0] [--drop_gen_src_b 3] [--e3r 0.19]"""
import sys, os, argparse, hashlib, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import compare_paired as CP
p = argparse.ArgumentParser()
p.add_argument('a'); p.add_argument('b')
p.add_argument('--pen_a', type=float, default=1.0); p.add_argument('--pen_b', type=float, default=1.0)
p.add_argument('--drop_gen_src_b', type=int, default=-1, help='remove generated rows of this source from B (generator switched off)')
p.add_argument('--e3r', type=float, default=0.19)
a = p.parse_args()
cols = ['qkey', 'qid', 'cond', 'split', 'label', 'in_tr', 'in_pc', 'in_coc', 'n_sid', 'is_gen', 'scoreB']
rs = pd.read_parquet('work/class3_reach_struct.parquet').set_index('struct')


def hedged(path, pen, drop_src=-1):
    c = cols + (['gen_src'] if drop_src >= 0 else [])
    d = pd.read_parquet(path, columns=c)
    d = d[d.split.isin(['H_np', 'H_coc', 'R_nl'])]
    if drop_src >= 0:
        d = d[~((d.is_gen.fillna(0) == 1) & (d.gen_src.fillna(-1) == drop_src))]
    g = d.is_gen.fillna(0).values == 1
    sd = d.groupby('qkey').scoreB.transform('std').fillna(1.0).clip(lower=1e-6).values
    d = d.assign(scoreB=d.scoreB.values - pen * sd * g)
    f = tempfile.NamedTemporaryFile(suffix='.parquet', delete=False, dir='/tmp/claude-1000').name
    d.drop(columns=[x for x in ['is_gen', 'gen_src'] if x in d]).to_parquet(f)
    q = CP.per_query(f, 'scoreB', ['H_np', 'H_coc', 'R_nl']); os.unlink(f)
    return q


qa = hedged(a.a, a.pen_a); qb = hedged(a.b, a.pen_b, a.drop_gen_src_b)
m = qb.rename(columns={'rr': 'rr_b'}).merge(qa[['qkey', 'rr']].rename(columns={'rr': 'rr_a'}), on='qkey', how='left')
miss = m.rr_a.isna()   # a database-only A has no class-3 queries: its lists cannot contain a class-3 truth (RR 0)
m.loc[miss & m.cls.str.startswith('class3'), 'rr_a'] = 0.0
m = m[m.rr_a.notna()]
m = m[~m.struct.map(lambda x: int(hashlib.md5(f'lockbox:{x}'.encode()).hexdigest()[:8], 16) % 5 == 0)]
m['d'] = m.rr_b - m.rr_a
out = {}
for c in ['class1', 'class2', 'class3']:
    x = m[m.cls == c]; out[c] = (x.rr_a.mean(), x.rr_b.mean(), x.d.mean(), len(x))
x = m[(m.cls == 'class2') & m.obscure.eq(True)]; out['class2_obs'] = (x.rr_a.mean(), x.rr_b.mean(), x.d.mean(), len(x))
x = m[(m.cls == 'class3') & m.struct.map(rs.lib1).eq(False).values]
if len(x):
    db1 = x.struct.map(rs.db1).eq(True).values; sh = db1.mean(); w = np.where(db1, 0.5 / max(sh, 1e-9), 0.5 / max(1 - sh, 1e-9))
    out['class3R_w'] = (np.average(x.rr_a, weights=w), np.average(x.rr_b, weights=w), np.average(x.d, weights=w), len(x))
else:   # database-only lists on both sides: no class-3 queries, no class-3 term
    out['class3R_w'] = (0.0, 0.0, 0.0, 0)
for k, (va, vb, dv, n) in out.items():
    print(f'{k:11s} n={n:5d}  A {va:.4f}  B {vb:.4f}  diff {dv:+.4f}')
dlb = 0.168 * out['class1'][2] + 0.33 * out['class2_obs'][2] + a.e3r * out['class3R_w'][2]
print(f'predicted LB difference B - A: {dlb:+.4f}  (0.168 dC1 + 0.33 dC2obs + {a.e3r} dC3R)')
