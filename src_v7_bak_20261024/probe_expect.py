"""Expected leaderboard probe values from CV: per-class MRR of the full list and of the restricted probe lists
(lib_only: candidates with library spectra -> class 1; nolib_db: database candidates without library spectra -> class 2;
gen_only: generated candidates -> class 3), using out-of-fold stage-B scores (train_stageB2 --scores_out).
Given observed probe scores, solves for the implied class shares.
Usage: python probe_expect.py scores.parquet [L C G F]"""
import sys
import numpy as np, pandas as pd

d = pd.read_parquet(sys.argv[1])
NP = {'H_np', 'H_coc', 'R_nl'}
d = d[d.split.isin(NP)]


def mrr(g, mask=None):
    if mask is not None:
        g = g[mask(g)]
    if len(g) == 0 or not g.label.any():
        return 0.0
    s = g.scoreB.values; t = s[g.label.values].max(); r = 1 + int((s > t).sum())
    return 1.0 / r if r <= 25 else 0.0


lib = lambda g: (g.in_tr.fillna(0).values > 0) & (g.is_gen.fillna(0).values != 1)
nolib = lambda g: (g.in_tr.fillna(0).values <= 0) & (g.is_gen.fillna(0).values != 1)
gen = lambda g: g.is_gen.fillna(0).values == 1
# host's classes: 1 = truth has public (library) spectra, 2 = known structure without spectra, 3 = novel. Simulated C1/C1s
# queries whose truth has no remaining library spectra behave as class 2.
tr_has = d[d.label].groupby('qkey').in_tr.max().gt(0)
d['cls'] = np.where(d['cond'].eq('C3'), 'class3', np.where(d['cond'].isin(['C1', 'C1s']) & d.qkey.map(tr_has).fillna(False), 'class1', 'class2'))
res = {}
for c in ['class1', 'class2', 'class3']:
    sub = d[d.cls == c]
    rr = {k: [] for k in ['full', 'lib', 'nolib', 'gen']}
    for _, g in sub.groupby('qkey', sort=False):
        rr['full'].append(mrr(g)); rr['lib'].append(mrr(g, lib)); rr['nolib'].append(mrr(g, nolib)); rr['gen'].append(mrr(g, gen))
    res[c] = {k: float(np.mean(v)) for k, v in rr.items()}
t = pd.DataFrame(res).T.round(4)
print('per-class MRR of each list (rows: true class of the query):'); print(t.to_string())
if len(sys.argv) >= 6:
    L, C, G, F = map(float, sys.argv[2:6])
    f1 = L / t.loc['class1', 'lib']; f2 = C / t.loc['class2', 'nolib']; f3 = G / t.loc['class3', 'gen']
    print(f'implied shares from probes: class1 {f1:.3f} class2 {f2:.3f} class3 {f3:.3f} (sum {f1 + f2 + f3:.3f})')
    print(f'predicted full-list score with those shares: {f1 * t.loc["class1", "full"] + f2 * t.loc["class2", "full"] + f3 * t.loc["class3", "full"]:.4f} (observed {F})')
