"""Absolute CV-to-leaderboard check: a 'test-mimic' CV score for one stage-B CV file (hedged as deployed) = s1 * class 1 + s2 * class 2
(obscure truths, or documentation-shift weighted) + e3R * class3R (reach-reweighted), with the probe-implied shares s1 0.168, s2 0.33 and
e3R = 0.5 x real/CV ratio 0.38. Compared with the submission's actual public score. Usage: python cv_to_lb.py SCORES.parquet [--pen 1.0]"""
import sys, os, argparse, hashlib, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import compare_paired as CP
p = argparse.ArgumentParser(); p.add_argument('f'); p.add_argument('--pen', type=float, default=1.0); p.add_argument('--e3r', type=float, default=0.19)
a = p.parse_args()
cols = ['qkey', 'qid', 'cond', 'split', 'label', 'in_tr', 'in_pc', 'in_coc', 'n_sid', 'is_gen', 'scoreB']
d = pd.read_parquet(a.f, columns=cols); d = d[d.split.isin(['H_np', 'H_coc', 'R_nl'])]
g = d.is_gen.fillna(0).values == 1
sd = d.groupby('qkey').scoreB.transform('std').fillna(1.0).clip(lower=1e-6).values
d = d.assign(scoreB=d.scoreB.values - a.pen * sd * g)
f = tempfile.NamedTemporaryFile(suffix='.parquet', delete=False, dir='/tmp/claude-1000').name
d.drop(columns=['is_gen']).to_parquet(f)
q = CP.per_query(f, 'scoreB', ['H_np', 'H_coc', 'R_nl']); os.unlink(f)
q = q[~q.struct.map(lambda x: int(hashlib.md5(f'lockbox:{x}'.encode()).hexdigest()[:8], 16) % 5 == 0)]
rs = pd.read_parquet('work/class3_reach_struct.parquet').set_index('struct')
dw = pd.read_parquet('work/docshift_w.parquet').set_index('struct').w
c1 = q[q.cls == 'class1'].rr.mean()
x2 = q[q.cls == 'class2']; c2 = x2.rr.mean(); c2o = x2[x2.obscure.eq(True)].rr.mean()
c2d = np.average(x2.rr, weights=x2.struct.map(dw).fillna(1.0).values)
x3 = q[(q.cls == 'class3') & q.struct.map(rs.lib1).eq(False).values]
db1 = x3.struct.map(rs.db1).eq(True).values; sh = db1.mean() if len(x3) else 0.5
c3r = np.average(x3.rr, weights=np.where(db1, 0.5 / sh, 0.5 / (1 - sh))) if len(x3) else 0.0
print(f'{os.path.basename(a.f)} (hedge {a.pen}): class 1 {c1:.4f} | class 2 {c2:.4f} obscure {c2o:.4f} doc-shift-weighted {c2d:.4f} | class3R {c3r:.4f}')
for nm, cc in [('class 2 all', c2), ('class 2 obscure', c2o), ('class 2 doc-shift', c2d)]:
    print(f'   test-mimic score with {nm}: {0.168 * c1 + 0.33 * cc + a.e3r * c3r:.4f}  (class-3 part {a.e3r * c3r:.4f})')
