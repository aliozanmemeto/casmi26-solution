"""Expected leaderboard probe values from CV, and class shares implied by observed probes (review 2026-10-25 fixes: true classes from
work/true_class.parquet instead of the candidate list; C3S kept apart; window-miss queries left out of the share estimates, since the
host dropped spectra whose precursor did not fit the structure; full linear solve instead of the diagonal one).
Per true class, the MRR of each restricted list on the out-of-fold stage-B scores (NP splits, lockbox excluded, orphans removed):
  lib    = library structures only        (class-1 probe)
  nolib  = database structures without library spectra (class-2 probe)
  gen    = generated candidates only      (class-3 probe)
  full   = the submitted list
Class 2 is reported for all truths and for obscure truths (documentation of real class-2 molecules); shares are solved with both.
Usage: python probe_expect.py SCORES [--probes L,C,G,F]   (G may be omitted for database-only models: use 'nan')"""
import sys, os, argparse, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import compare_paired as CP

p = argparse.ArgumentParser()
p.add_argument('scores')
p.add_argument('--probes', default='')
p.add_argument('--splits', default='H_np,H_coc,R_nl')
a = p.parse_args()
spl = a.splits.split(',')
d = pd.read_parquet(a.scores, columns=['qkey', 'qid', 'cond', 'split', 'label', 'in_tr', 'in_pc', 'in_coc', 'n_sid', 'scoreB', 'is_gen'])
d = d[d.split.isin(spl)].copy()
d['is_gen'] = d.is_gen.fillna(0).values == 1
d['lib'] = (d.in_tr.fillna(0).values > 0) & ~d.is_gen
masks = {'full': None, 'lib': lambda g: g.lib.values, 'nolib': lambda g: (~g.lib.values) & (~g.is_gen.values), 'gen': lambda g: g.is_gen.values}
Q = CP.per_query(a.scores, 'scoreB', spl)   # true class, hygiene, obscure flag, in_window
Q = Q[~Q.struct.map(lambda x: int(hashlib.md5(f'lockbox:{x}'.encode()).hexdigest()[:8], 16) % 5 == 0)]
Q = Q[Q.in_window.astype('boolean').fillna(True).astype(bool)]   # answerable queries only (the host dropped inconsistent precursors)
keep = set(Q.qkey)


def rr(g, mask):
    if mask is not None:
        g = g[mask(g)]
    if len(g) == 0 or not g.label.any():
        return 0.0
    s = g.scoreB.values; t = s[g.label.values].max(); r = 1 + int((s > t).sum())
    return 1.0 / r if r <= 25 else 0.0


R = {}
for qk, g in d[d.qkey.isin(keep)].groupby('qkey', sort=False):
    R[qk] = {k: rr(g, m) for k, m in masks.items()}
R = pd.DataFrame.from_dict(R, orient='index')
Q = Q.set_index('qkey').join(R, how='inner')
Q['cls2'] = np.where((Q.cls == 'class2') & Q.obscure, 'class2_obs', '')
tab = {}
for c in ['class1', 'class2', 'class2_obs', 'class3', 'class3s']:
    x = Q[Q.cls2 == c] if c == 'class2_obs' else Q[Q.cls == c]
    if len(x):
        tab[c] = dict(n=len(x), **{k: float(x[k].mean()) for k in masks})
T = pd.DataFrame(tab).T
print('per true class, MRR of each list (answerable queries, NP splits, lockbox excluded):')
print(T.round(4).to_string())
if a.probes:
    L, C, G, F = [float(x) for x in a.probes.split(',')]
    for c2 in ('class2', 'class2_obs'):
        rows_ = ['class1', c2] + (['class3'] if 'class3' in T.index and np.isfinite(G) else [])
        cols_ = ['lib', 'nolib'] + (['gen'] if len(rows_) == 3 else [])
        A = T.loc[rows_, cols_].values.T   # equations: probe_j = sum_c share_c * MRR(class c, list j)
        b = np.array([L, C] + ([G] if len(rows_) == 3 else []))
        f = np.linalg.solve(A, b)
        pred_full = float(sum(f[i] * T.loc[c, 'full'] for i, c in enumerate(rows_)))
        print(f'[{c2}] implied shares: ' + ', '.join(f'{c} {v:.3f}' for c, v in zip(rows_, f)) +
              (f', class3 (residual) {1 - f.sum():.3f}' if len(rows_) == 2 else '') + f' | predicted full {pred_full:.4f} (observed {F})')
