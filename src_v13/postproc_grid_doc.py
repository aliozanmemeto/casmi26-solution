"""DOCUMENTED-WORLD variant of postproc_grid.py (class-2 term = documented truths instead of obscure ones).
Joint post-processing re-fit (lever map step 2.4, pre-registered 2026-10-27 00:55 in docs/RESULTS.md). On stored stage-B OOF scores,
the inference post-processing is simulated exactly as src_v12/kaggle_infer.py applies it, in order, each scaled by the within-list SD
(ddof=1) of the CURRENT score: (1) generated rows lose pen(gen_src) SDs of the stage-B score (gen_src 0 isomers / 2 chains / 3 database
edits: penalty c; 1 analog edits: penalty a; uniform hedge u = a = c), (2) COCONUT database rows (in_coc > 0, not generated) gain k SDs,
(3) PubChem-only database rows (in_coc <= 0, in_tr <= 0, not generated) lose q SDs (library offset fixed at 0).
Objective TM_mix v2: 0.172 C1 + 0.366 C2mix + e3 C3 (C2mix = obscure class-2 MRR reweighted to a COCONUT share via work/splits.parquet
in_coc, index ik14_metric; C3 = class3R_w (C3 tasks without a library parent, db1 reweighted to 0.5) or class3N (same tasks, novel-like
(db1, iso1) cells)). Scenarios (default until the v10hgen posterior): R e3 {0.1, 0.19, 0.3}, N e3 {0.25, 0.43} x COCONUT share {0.65,
0.72, 0.84}, equal weights. Selection: minimum expected regret over the scenarios; cross-fitted over --seeds structure-disjoint split
seeds x 2 halves. Guards (pre-registered): out-of-sample expected gain over packaged (u 1.0, k 0, q 0) >= +0.002 with a structure-
bootstrap CI lower bound > 0 (full data); >= -0.0005 vs packaged under TM (0.168 / 0.33 / 0.19, CV obscure mix) and under each class-3
metric at e3 0.1; H splits >= 0; every component a positive out-of-sample marginal.
Usage: python postproc_grid.py --gen work/cvB2_v11_noc3l_scores.parquet [--lockbox include|exclude] [--seeds 8] [--validate]"""
import sys, os, argparse, hashlib, itertools, json
sys.path.insert(0, '/home/chi-pc/casmi/src_v10')
os.chdir('/home/chi-pc/casmi')
import numpy as np, pandas as pd
import compare_paired as CP
p = argparse.ArgumentParser(); p.add_argument('--gen', required=True); p.add_argument('--lockbox', default='include', choices=['include', 'exclude'])
p.add_argument('--seeds', type=int, default=8); p.add_argument('--validate', action='store_true', help='print the v10 lever-map reference comparisons')
p.add_argument('--scen', default='', help='JSON list of [metric, e3, share, weight] (default: the 15 equal-weight scenarios)')
p.add_argument('--out', default='')
a = p.parse_args()
SPL = ['H_np', 'H_coc', 'R_nl']
cols = ['qkey', 'qid', 'cond', 'split', 'label', 'is_gen', 'gen_src', 'scoreB', 'in_tr', 'in_coc']
G = pd.read_parquet(a.gen, columns=cols); G = G[G.split.isin(SPL)].reset_index(drop=True)
Q = CP.per_query(a.gen, 'scoreB', SPL).set_index('qkey')
G = G[G.qkey.isin(Q.index)].reset_index(drop=True)
lock = Q.struct.map(lambda s: int(hashlib.md5(f'lockbox:{s}'.encode()).hexdigest()[:8], 16) % 5 == 0).values
use = ~lock if a.lockbox == 'exclude' else np.ones(len(Q), bool)
G['gen'] = G.is_gen.fillna(0).values == 1
src = np.where(G.gen, G.gen_src.fillna(-1).values, -1).astype(int)
GEN = G.gen.values
coc_row = (G.in_coc.fillna(0).values > 0) & ~G.gen.values
pco_row = (G.in_coc.fillna(0).values <= 0) & (G.in_tr.fillna(0).values <= 0) & ~G.gen.values
qidx = pd.Series(np.arange(len(Q)), index=Q.index); qi = G.qkey.map(qidx).values; NQ = len(Q)
lab = G.label.values.astype(bool); has_t = np.zeros(NQ, bool); has_t[np.unique(qi[lab])] = True
order = np.argsort(qi, kind='stable'); qi_s = qi[order]; bounds = np.r_[0, np.flatnonzero(np.diff(qi_s)) + 1, len(qi_s)]
cnt = np.bincount(qi, minlength=NQ).astype(float)


def gstd(v, min_n=2):
    """Within-list SD (ddof=1), broadcast back to rows. kaggle_infer: the hedge uses pandas std (lists of 1 row: nan -> skipped, here 1.0,
    no effect on the rank); the COCONUT / PubChem / library knobs use np.std(ddof=1) if len > 2 else 1.0, and 1.0 when the SD is 0."""
    s1 = np.bincount(qi, weights=v, minlength=NQ); s2 = np.bincount(qi, weights=v * v, minlength=NQ)
    var = (s2 - s1 * s1 / np.maximum(cnt, 1)) / np.maximum(cnt - 1, 1)
    sd = np.sqrt(np.clip(var, 0, None)); sd = np.where(cnt >= min_n, sd, 1.0)
    sd = np.where(sd > 0, sd, 1.0)
    return sd[qi]


SD0 = gstd(G.scoreB.values.astype(float))


def transform(u, an, c, k, q):
    pen = np.zeros(len(G)); pen[GEN & (src != 1)] = c; pen[src == 1] = an   # every generated row is penalised (as inference's gen_pen)
    s = G.scoreB.values.astype(float) - pen * SD0
    if k:
        s = s + k * gstd(s, 3) * coc_row
    if q:
        s = s - q * gstd(s, 3) * pco_row
    return s


def rr_of(s):
    tv = np.full(NQ, np.inf); np.minimum.at(tv, qi[lab], -s[lab]); tv = -tv   # best truth score per query
    above = (s > tv[qi]).astype(np.float64)
    r = 1 + np.bincount(qi, weights=above, minlength=NQ)
    return np.where(has_t & (r <= 25), 1.0 / r, 0.0)


rs = pd.read_parquet('work/class3_reach_struct.parquet').set_index('struct')
cells = pd.read_parquet('work/class3n_cells.parquet').set_index('struct'); nov = pd.read_parquet('work/class3n_novel.parquet')
sp = pd.read_parquet('work/splits.parquet', columns=['in_coc']).in_coc.astype(bool)
st = Q.struct
c1 = (Q.cls == 'class1').values
c2o = ((Q.cls == 'class2') & ~Q.obscure.eq(True)).values   # DOCUMENTED-WORLD copy (2026-10-28): the class-2 term uses documented truths
# (contingency for the 10-29 / 10-30 world probes; selection, guards and scenarios otherwise identical to postproc_grid.py)
coc_t = st.map(sp).fillna(False).values.astype(bool)
lib1 = st.map(rs.lib1); db1 = st.map(rs.db1).eq(True).values; iso1 = st.map(cells.iso1)
c3r = (Q.cond == 'C3').values & lib1.eq(False).values
W = {'C1': c1.astype(float), 'C2cv': c2o.astype(float)}
for share in (0.65, 0.72, 0.84):
    nc, nn = (c2o & coc_t).sum(), (c2o & ~coc_t).sum()
    W[f'C2mix{share}'] = np.where(c2o & coc_t, share / max(nc, 1), 0.0) + np.where(c2o & ~coc_t, (1 - share) / max(nn, 1), 0.0)
sh = db1[c3r].mean()
W['C3R'] = np.where(c3r, np.where(db1, 0.5 / sh, 0.5 / (1 - sh)), 0.0)
ck = np.where(db1, 'T', 'F') + '|' + np.where(iso1.eq(True).values, 'T', 'F')
pn = pd.Series(np.where(nov.db1, 'T', 'F') + '|' + np.where(nov.iso1, 'T', 'F')).value_counts(normalize=True)
known = c3r & iso1.notna().values
pc = pd.Series(ck[known]).value_counts(normalize=True)
W['C3N'] = np.where(known, [pn.get(x, 0.0) / pc.get(x, 1.0) for x in ck], 0.0)
H = Q.split.isin(['H_np', 'H_coc']).values
print(f'queries {NQ} (lockbox {int(lock.sum())}, using {"all" if a.lockbox == "include" else "non-lockbox"}) | C1 {c1.sum()} | C2 obscure {c2o.sum()} '
      f'(COCONUT share {coc_t[c2o].mean():.3f}) | C3R {c3r.sum()} (class3N cells {known.sum()})', flush=True)


def m(rr, w, msk):
    w = w * msk
    return float((rr * w).sum() / w.sum()) if w.sum() > 0 else 0.0


SCEN = json.loads(open(a.scen).read() if os.path.isfile(a.scen) else a.scen) if a.scen else  [[mt, e3, shr, 1.0] for mt, e3s in (('R', (0.1, 0.19, 0.3)), ('N', (0.25, 0.43))) for e3 in e3s
                                         for shr in (0.65, 0.72, 0.84)]


def J(rr, msk, mt, e3, shr):
    return 0.172 * m(rr, W['C1'], msk) + 0.366 * m(rr, W[f'C2mix{shr}'], msk) + e3 * m(rr, W['C3' + mt], msk)


def TM(rr, msk):
    return 0.168 * m(rr, W['C1'], msk) + 0.33 * m(rr, W['C2cv'], msk) + 0.19 * m(rr, W['C3R'], msk)


cache = {}


def RR(cfg):
    if cfg not in cache:
        cache[cfg] = rr_of(transform(*cfg))
    return cache[cfg]


PACK = (1.0, 1.0, 1.0, 0.0, 0.0)
U = [0.25, 0.4, 0.5, 0.6, 0.75, 1.0]
GRID = sorted({(u, an, c, k, q) for u in U for an in (u, 1.5, 3.0) for c in (0.25, 0.5, u) for k in (0.0, 0.25, 0.5) for q in (0.0, 0.25, 0.5)})
print(f'grid configs {len(GRID)}; scenarios {len(SCEN)}', flush=True)
for cfg in GRID:
    RR(cfg)
mask_all = use.astype(float)


def exp_regret(msk):
    """Expected regret per config over the scenarios (weights), on a query mask."""
    vals = {cfg: np.array([J(RR(cfg), msk, mt, e3, shr) for mt, e3, shr, _ in SCEN]) for cfg in GRID}
    best = np.max(np.stack(list(vals.values())), 0); wts = np.array([s[3] for s in SCEN]); wts = wts / wts.sum()
    return {cfg: float(((best - v) * wts).sum()) for cfg, v in vals.items()}, vals


def egain(cfg, ref, msk):
    wts = np.array([s[3] for s in SCEN]); wts = wts / wts.sum()
    return float(sum(w * (J(RR(cfg), msk, mt, e3, shr) - J(RR(ref), msk, mt, e3, shr)) for w, (mt, e3, shr, _) in zip(wts, SCEN)))


if a.validate:   # lever-map synthesis S1/S2 reference numbers (v10 OOF, lockbox excluded, MIX share 0.72)
    print('== validation vs the lever-map synthesis (v10 reference: hedge 0.75 vs 1.0 TM +0.0016 / MIX-R0.19 +0.0014; joint (0.5, 1.5, 0.5, '
          '0.25, 0.25) vs packaged TM +0.0042, MIX R0.19 +0.0081, R0.10 +0.0051, R0.30 +0.0118, N0.25 +0.0072, N0.43 +0.0112)')
    for nm, cfg, ref in [('hedge 0.75 vs 1.0', (0.75, 0.75, 0.75, 0.0, 0.0), PACK), ('joint hedge-0.5 vs packaged', (0.5, 1.5, 0.5, 0.25, 0.25), PACK)]:
        r1, r0 = RR(cfg), RR(ref)
        print(f'  {nm}: TM {TM(r1, mask_all) - TM(r0, mask_all):+.4f} | ' + ' | '.join(
            f'{mt}{e3}: {J(r1, mask_all, mt, e3, 0.72) - J(r0, mask_all, mt, e3, 0.72):+.4f}' for mt, e3 in (('R', 0.19), ('R', 0.1), ('R', 0.3), ('N', 0.25), ('N', 0.43))))
    r1, r0 = RR((0.5, 1.5, 0.5, 0.25, 0.25)), RR(PACK)
    print(f'  joint per class: C1 {m(r1, W["C1"], mask_all) - m(r0, W["C1"], mask_all):+.4f} | C2obs CV {m(r1, W["C2cv"], mask_all) - m(r0, W["C2cv"], mask_all):+.4f} | '
          f'C2mix0.72 {m(r1, W["C2mix0.72"], mask_all) - m(r0, W["C2mix0.72"], mask_all):+.4f} | C3R {m(r1, W["C3R"], mask_all) - m(r0, W["C3R"], mask_all):+.4f} | '
          f'C3N {m(r1, W["C3N"], mask_all) - m(r0, W["C3N"], mask_all):+.4f}  (reference C1 +0.0035, C2obs CV -0.0085, C2 72% +0.0030, C3R +0.0337, C3N +0.0220)')
reg, vals = exp_regret(mask_all)
best_full = min(reg, key=reg.get)
top = sorted(reg, key=reg.get)[:8]
print('== full data: lowest expected regret (u, analog, isomers/chains/DB, COCONUT boost, PubChem demotion)')
for cfg in top + [PACK]:
    print(f'  {cfg}: expected regret {reg[cfg]:.5f} | expected gain vs packaged {egain(cfg, PACK, mask_all):+.5f} | TM {TM(RR(cfg), mask_all) - TM(RR(PACK), mask_all):+.5f}')
# cross-fitting over structure-disjoint halves
structs = st.values; us = np.unique(structs[use])
oos, chosen = [], []; MARG = {}


def revert(cfg, j):
    """cfg with component j set back to its packaged / uniform value (0 hedge u -> 1.0, keeping non-uniform overrides; 1/2 override -> u;
    3/4 knob -> 0)."""
    r = list(cfg)
    if j == 0:
        r[0] = 1.0; r[1] = 1.0 if cfg[1] == cfg[0] else cfg[1]; r[2] = 1.0 if cfg[2] == cfg[0] else cfg[2]
    elif j in (1, 2):
        r[j] = cfg[0]
    else:
        r[j] = 0.0
    r = tuple(r); RR(r)
    return r
for seed in range(a.seeds):
    rng = np.random.default_rng(seed); half = set(rng.permutation(us)[:len(us) // 2])
    h1 = np.array([s_ in half for s_ in structs]) & use
    for sel, ev in ((h1, use & ~h1), (use & ~h1, h1)):
        rg, _ = exp_regret(sel.astype(float)); bc = min(rg, key=rg.get)
        oos.append(egain(bc, PACK, ev.astype(float))); chosen.append(bc)
        for j in range(5):   # out-of-sample marginal of each component of THIS half's choice, measured on the other half
            rev = revert(bc, j)
            if rev != bc:
                MARG.setdefault(j, []).append(egain(bc, rev, ev.astype(float)))
oos = np.array(oos)
print(f'== cross-fit ({a.seeds} seeds x 2 halves): out-of-sample expected gain over packaged mean {oos.mean():+.5f} (min {oos.min():+.5f}, '
      f'positive {(oos > 0).sum()}/{len(oos)}); chosen configs: {pd.Series([str(c) for c in chosen]).value_counts().to_dict()}')
# structure bootstrap of the full-data expected gain of the full-data choice
rr1, rr0 = RR(best_full), RR(PACK); codes, uq = pd.factorize(st.values); B = []
rng = np.random.default_rng(1)
for _ in range(400):
    pick = rng.integers(0, len(uq), len(uq)); wq = np.bincount(pick, minlength=len(uq))[codes].astype(float) * mask_all
    B.append(egain(best_full, PACK, wq))
lo, hi = np.quantile(B, [0.025, 0.975])
print(f'== chosen (full data) {best_full}: expected gain {egain(best_full, PACK, mask_all):+.5f} [{lo:+.5f}, {hi:+.5f}] (structure bootstrap)')
g_tm = TM(rr1, mask_all) - TM(rr0, mask_all)
g_e01 = {mt: J(rr1, mask_all, mt, 0.1, 0.72) - J(rr0, mask_all, mt, 0.1, 0.72) for mt in ('R', 'N')}
g_h = egain(best_full, PACK, (mask_all * H))
print(f'   guards: TM {g_tm:+.5f} (>= -0.0005) | e3 0.1 R {g_e01["R"]:+.5f} N {g_e01["N"]:+.5f} (>= -0.0005) | H splits {g_h:+.5f} (>= 0)')
names = ['hedge u', 'analog edits', 'isomers/chains/DB edits', 'COCONUT boost', 'PubChem demotion']
used = [j for j in range(5) if revert(best_full, j) != best_full]
marg = [(names[j], float(np.mean(MARG[j])) if j in MARG else None, len(MARG.get(j, []))) for j in range(5)]
print('   out-of-sample marginals of the components of each half\'s choice (mean, n halves):',
      ', '.join(f'{nm} {v:+.5f} (n={k})' if v is not None else f'{nm} (never used)' for nm, v, k in marg))
adopt = (oos.mean() >= 0.002 and lo > 0 and g_tm >= -0.0005 and min(g_e01.values()) >= -0.0005 and g_h >= 0
         and all(marg[j][1] is not None and marg[j][1] > 0 for j in used))
print('ADOPT joint post-processing:', adopt, best_full if adopt else '')
if a.out:
    pd.DataFrame([dict(cfg=str(c), regret=reg[c], egain=egain(c, PACK, mask_all)) for c in GRID]).to_parquet(a.out)
