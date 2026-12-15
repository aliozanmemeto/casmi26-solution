"""Per-source hedge recalibration under real-like class mixes (2026-10-26, idea panel item 3). Generated candidates lose delta(src)
within-list SDs of the stage-B score (src = gen_src: 0 isomers, 1 analog edits, 2 two-edit chains, 3 database edits); lists re-ranked;
evaluated by J = 0.168 C1 + 0.33 C2obs + e3 C3, e3 in {0.1, 0.19, 0.3}, under two class-2 mixes (CV obscure truths; real-like = 90% of
the weight on obscure truths WITHOUT a library one-edit parent) and two class-3 metrics (class3R_w: C3 tasks without a library parent,
db1 reweighted to 0.5; class3N: the same tasks reweighted to the novel-like (db1, iso1) cells, src_v13/class3n.py caches).
NP splits; lockbox structures excluded from tuning (reported for direction only).
(1) Uniform level u in {0.25, 0.5, 0.75, 1.0}: J for every setting; robust u = within 0.001 of the best in every setting.
(2) Per-source cells (analog edits in {u, 1.5, 3}, database edits in {0.25, 0.5, u}, isomers / chains = u) by split-half cross-fitting
over structures (4 seeds x 2 halves): choose the best cell on one half (primary setting: real-like class-2 mix, class3R_w, e3 0.19),
measure its gain over u on the other. Pre-registered adoption: gain > 0 in >= 7 of 8 halves, mean >= +0.001, and >= 0 (full data) at
every other setting; DB edits >= 0.25, isomers / chains >= u.
Usage: python hedge_src.py --gen work/cvB2_v10_scores.parquet [--u 0.25,0.5,0.75,1.0]"""
import sys, os, argparse, hashlib, itertools
sys.path.insert(0, '/home/chi-pc/casmi/src_v10')
os.chdir('/home/chi-pc/casmi')
import numpy as np, pandas as pd
import compare_paired as CP
p = argparse.ArgumentParser(); p.add_argument('--gen', required=True); p.add_argument('--u', default='0.25,0.5,0.75,1.0')
p.add_argument('--analog', default='1.5,3'); p.add_argument('--dbedit', default='0.25,0.5')
a = p.parse_args()
SPL = ['H_np', 'H_coc', 'R_nl']; E3 = [0.1, 0.19, 0.3]
cols = ['qkey', 'qid', 'cond', 'split', 'label', 'is_gen', 'gen_src', 'scoreB']
G = pd.read_parquet(a.gen, columns=cols); G = G[G.split.isin(SPL)].reset_index(drop=True)
G['gen'] = G.is_gen.fillna(0).values == 1
G['src'] = np.where(G.gen, G.gen_src.fillna(-1).values, -1).astype(int)
G['sd'] = G.groupby('qkey').scoreB.transform('std').fillna(1.0).clip(lower=1e-6)
Q = CP.per_query(a.gen, 'scoreB', SPL).set_index('qkey')   # true class, struct, obscure (compare_paired conventions, hygiene)
G = G[G.qkey.isin(Q.index)].reset_index(drop=True)
lock = Q.struct.map(lambda s: int(hashlib.md5(f'lockbox:{s}'.encode()).hexdigest()[:8], 16) % 5 == 0)
rs = pd.read_parquet('work/class3_reach_struct.parquet').set_index('struct')
cells = pd.read_parquet('work/class3n_cells.parquet').set_index('struct'); nov = pd.read_parquet('work/class3n_novel.parquet')
Q['lib1'] = Q.struct.map(rs.lib1); Q['db1'] = Q.struct.map(rs.db1); Q['iso1'] = Q.struct.map(cells.iso1)
# per-query weights for each metric (0 = not in the metric)
c1 = (Q.cls == 'class1').values
c2o = ((Q.cls == 'class2') & Q.obscure.eq(True)).values
c2_nolib = c2o & Q.lib1.eq(False).values; c2_lib = c2o & Q.lib1.eq(True).values   # obscure class 2 by library-parent reach (unknown: excluded)
c3r = ((Q.cond == 'C3') & Q.lib1.eq(False)).values
W = {}
W['C1'] = c1.astype(float)
W['C2_cv'] = c2o.astype(float)
f_nolib = 0.9
W['C2_real'] = np.where(c2_nolib, f_nolib / max(c2_nolib.sum(), 1), 0.0) + np.where(c2_lib, (1 - f_nolib) / max(c2_lib.sum(), 1), 0.0)
db1 = Q.db1.eq(True).values; sh = db1[c3r].mean()
W['C3R'] = np.where(c3r, np.where(db1, 0.5 / sh, 0.5 / (1 - sh)), 0.0)
ck = np.where(Q.db1.eq(True), 'T', 'F') + '|' + np.where(Q.iso1.eq(True), 'T', 'F')
pn = (np.where(nov.db1, 'T', 'F') + '|' + np.where(nov.iso1, 'T', 'F')); pn = pd.Series(pn).value_counts(normalize=True)
pc = pd.Series(ck[c3r & Q.iso1.notna().values]).value_counts(normalize=True)   # cell shares over the tasks that get a class3N weight
W['C3N'] = np.where(c3r & Q.iso1.notna().values, [pn.get(k, 0.0) / pc.get(k, 1.0) for k in ck], 0.0)
qidx = pd.Series(np.arange(len(Q)), index=Q.index); G['qi'] = G.qkey.map(qidx).values
NQ = len(Q); has_t = np.zeros(NQ, bool); has_t[G.qi[G.label].unique()] = True
print(f'queries {NQ} (lockbox {int(lock.sum())}) | C1 {c1.sum()} | C2 obscure {c2o.sum()} (no-lib {c2_nolib.sum()}, lib {c2_lib.sum()}, unknown '
      f'{c2o.sum() - c2_nolib.sum() - c2_lib.sum()}) | C3R {c3r.sum()} (class3N cells known {int((c3r & Q.iso1.notna().values).sum())})', flush=True)


def rr_of(score):
    """Per-query reciprocal rank (top 25) of the best truth row under `score` (vector aligned with G)."""
    s = pd.Series(score)
    tv = s[G.label.values].groupby(G.qi.values[G.label.values]).max()
    tvq = np.full(NQ, np.inf); tvq[tv.index.values] = tv.values
    above = (score > tvq[G.qi.values]).astype(np.int32)
    r = 1 + np.bincount(G.qi.values, weights=above, minlength=NQ)
    return np.where(has_t & (r <= 25), 1.0 / r, 0.0)


def score_with(d):
    """d: dict src -> delta (SDs)."""
    pen = np.zeros(len(G))
    for src, dl in d.items():
        pen[G.src.values == src] = dl
    return G.scoreB.values - pen * G.sd.values


def J(rr, msk, c2, c3, e3):
    def m(w):
        w = w * msk
        return float((rr * w).sum() / w.sum()) if w.sum() > 0 else 0.0
    return 0.168 * m(W['C1']) + 0.33 * m(W[c2]) + e3 * m(W[c3])


SETTINGS = [(c2, c3, e3) for c2 in ['C2_real', 'C2_cv'] for c3 in ['C3R', 'C3N'] for e3 in E3]
PRIMARY = ('C2_real', 'C3R', 0.19)
inner = (~lock).values.astype(float)
U = [float(x) for x in a.u.split(',')]
cache = {}


def rr_cfg(cfg):
    if cfg not in cache:
        cache[cfg] = rr_of(score_with(dict(cfg)))
    return cache[cfg]


def cfg_of(u, analog=None, dbe=None):
    return tuple(sorted({0: u, 1: u if analog is None else analog, 2: u, 3: u if dbe is None else dbe}.items()))


rr1 = rr_cfg(cfg_of(1.0)); allm = (~lock).values.astype(float)   # lockbox excluded, as cv_to_lb.py
def mm(w, msk):
    w = w * msk
    return float((rr1 * w).sum() / w.sum())
print('validation at uniform 1.0 SD (lockbox excluded; compare work/predict_1027.log hedge 1.0: C1 0.9162, C2obs 0.7308, '
      'class3R_w 0.1358): C1', round(mm(W['C1'], allm), 4), '| C2obs', round(mm(W['C2_cv'], allm), 4), '| class3R_w', round(mm(W['C3R'], allm), 4), flush=True)
print('== (1) uniform level: J by setting (non-lockbox)')
tab = {}
for u in U:
    rr = rr_cfg(cfg_of(u)); tab[u] = {s: J(rr, inner, *s) for s in SETTINGS}
T = pd.DataFrame(tab).T; T.columns = [f'{c2}|{c3}|{e3}' for c2, c3, e3 in SETTINGS]
print((T - T.max(0)).round(4).to_string())
rob = [u for u in U if all(tab[u][s] >= max(tab[v][s] for v in U) - 0.001 for s in SETTINGS)]
print('robust uniform levels (within 0.001 of the best in every setting):', rob, flush=True)
u0 = rob[len(rob) // 2] if rob else max(U, key=lambda u: tab[u][PRIMARY])
print('chosen u (middle of the robust set, else best at the primary setting):', u0)
print('== (2) per-source cells by split-half cross-fitting (primary setting', PRIMARY, ')')
AN = [u0] + [float(x) for x in a.analog.split(',')]; DB = [float(x) for x in a.dbedit.split(',')] + [u0]
grid = [(an, db) for an in AN for db in DB if db >= 0.25]
structs = Q.struct.values; us = np.unique(structs[~lock.values])
gains = []; chosen = []
for seed in range(4):
    rng = np.random.default_rng(seed); half = set(rng.permutation(us)[:len(us) // 2])
    h1 = np.array([s in half for s in structs]) & ~lock.values
    for sel, ev in [(h1, (~h1) & ~lock.values), ((~h1) & ~lock.values, h1)]:
        best = max(grid, key=lambda g: J(rr_cfg(cfg_of(u0, *g)), sel.astype(float), *PRIMARY))
        gain = J(rr_cfg(cfg_of(u0, *best)), ev.astype(float), *PRIMARY) - J(rr_cfg(cfg_of(u0)), ev.astype(float), *PRIMARY)
        gains.append(gain); chosen.append(best)
        print(f'  seed {seed}: chosen analog {best[0]:g} / dbedit {best[1]:g} -> out-of-sample gain over u {gain:+.5f}', flush=True)
gains = np.array(gains)
print(f'out-of-sample gain: positive in {(gains > 0).sum()} of {len(gains)} halves, mean {gains.mean():+.5f}')
best_full = max(grid, key=lambda g: J(rr_cfg(cfg_of(u0, *g)), inner, *PRIMARY))
print('full-data best cell:', best_full, '| gain over u per setting (must be >= 0 everywhere to adopt):')
for s in SETTINGS:
    print(f'   {s}: {J(rr_cfg(cfg_of(u0, *best_full)), inner, *s) - J(rr_cfg(cfg_of(u0)), inner, *s):+.5f}')
lk = lock.values.astype(float)
print(f'lockbox (direction only): best cell vs u {J(rr_cfg(cfg_of(u0, *best_full)), lk, *PRIMARY) - J(rr_cfg(cfg_of(u0)), lk, *PRIMARY):+.5f}; '
      f'u vs 1.0 {J(rr_cfg(cfg_of(u0)), lk, *PRIMARY) - J(rr_cfg(cfg_of(1.0)), lk, *PRIMARY):+.5f}')
adopt = (gains > 0).sum() >= 7 and gains.mean() >= 0.001 and all(
    J(rr_cfg(cfg_of(u0, *best_full)), inner, *s) - J(rr_cfg(cfg_of(u0)), inner, *s) >= 0 for s in SETTINGS)
print('ADOPT per-source cell:', adopt, best_full if adopt else '')
