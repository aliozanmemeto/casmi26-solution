"""CV cross-class loss (LB probe definition) on database-only stage-B lists, by class and truth documentation:
class 1: RR among library structures (in_tr>0) vs full list; class 2: RR among non-library candidates vs full list.
LB-unit loss = 0.168*dC1 + 0.33*dC2 (probe-implied shares). Usage: xclass_obs.py SCORES.parquet [col]"""
import sys, os
sys.path.insert(0, '/home/chi-pc/casmi/src_v10'); os.chdir('/home/chi-pc/casmi')
import numpy as np, pandas as pd
import compare_paired as CP
f = sys.argv[1]; col = sys.argv[2] if len(sys.argv) > 2 else 'scoreB'
S = os.environ.get('S', '/tmp/claude-1000')
d = pd.read_parquet(f, columns=['qkey', 'qid', 'cond', 'split', 'label', 'in_tr', 'in_pc', 'in_coc', 'n_sid', col])
lib = d.in_tr.fillna(0).values > 0
out = {}
for nm, keep in [('full', np.ones(len(d), bool)), ('lib', lib), ('nolib', ~lib)]:
    x = d[keep].copy(); p = f'{S}/_xc_{nm}.parquet'; x.to_parquet(p)
    out[nm] = CP.per_query(p, col, ['H_np', 'H_coc', 'R_nl', 'H_e180', 'R_e180']).set_index('qkey')
q = out['full'][['struct', 'cls', 'cond', 'split', 'rr', 'obscure', 'n_spec']].copy()
q['rr_lib'] = out['lib'].rr.reindex(q.index).fillna(0); q['rr_nolib'] = out['nolib'].rr.reindex(q.index).fillna(0)
q.to_parquet(f'{S}/xclass_q.parquet')
rng = np.random.default_rng(0)
def ci(x, v):
    codes, uq = pd.factorize(x.struct); k = len(uq); s = np.bincount(codes, weights=v, minlength=k); c = np.bincount(codes, minlength=k)
    W = rng.multinomial(k, np.full(k, 1 / k), size=2000).astype(float); b = (W @ s) / (W @ c)
    return f'{v.mean():+.4f} [{np.percentile(b, 2.5):+.4f}, {np.percentile(b, 97.5):+.4f}]'
for grp, sp in [('NP', ['H_np', 'H_coc', 'R_nl']), ('H_np', ['H_np']), ('e180', ['H_e180', 'R_e180'])]:
    x = q[q.split.isin(sp)]
    c1 = x[x.cls == 'class1']; c2 = x[x.cls == 'class2']
    l1 = (c1.rr_lib - c1.rr).values; l2 = (c2.rr_nolib - c2.rr).values
    print(f'== {grp}: class 1 n={len(c1)} full {c1.rr.mean():.4f} lib-only {c1.rr_lib.mean():.4f} loss {ci(c1, l1)}')
    print(f'   class 2 n={len(c2)} full {c2.rr.mean():.4f} nolib {c2.rr_nolib.mean():.4f} loss {ci(c2, l2)}')
    for ob in [False, True]:
        y = c2[c2.obscure == ob]
        if len(y):
            print(f'   class 2 obscure={ob} n={len(y)} full {y.rr.mean():.4f} nolib {y.rr_nolib.mean():.4f} loss {ci(y, (y.rr_nolib - y.rr).values)}')
    ob = c2[c2.obscure == True]
    print(f'   LB-unit cross-class loss: all-truth {0.168 * l1.mean() + 0.33 * l2.mean():.4f}; obscure class 2 {0.168 * l1.mean() + 0.33 * (ob.rr_nolib - ob.rr).mean():.4f}  (LB v8ng: 0.034)')
