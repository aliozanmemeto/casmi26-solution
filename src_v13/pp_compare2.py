"""pp_compare with the audit's decision views (R5 / B-S7.2, 2026-10-28). Prints exactly pp_compare.py's lines (same code path, checked
by diff), then:
  per split (H_np, H_coc, R_nl): class 1 and class 2 (all) deltas;
  class 2 by documentation: obscure (CV mix), documented, all - with structure-bootstrap 95% CIs;
  documented-world objective E_doc = scenario-weighted 0.172 C1 + 0.366 C2documented + e3 C3 (the world where hidden class 2 looks like
  CV's documented truths), with CI and z, next to the usual E (obscure world);
  e180 view (H_e180, R_e180; drug-like timsTOF, a guard for exact-match library behaviour): class 1 and class 2 with CIs.
Usage: as pp_compare.py: python pp_compare2.py A.parquet "u,an,c,k,q" B.parquet "u,an,c,k,q" [--lockbox include|exclude] [--scen JSON]"""
import sys, os, argparse, hashlib, json
sys.path.insert(0, '/home/chi-pc/casmi/src_v10')
os.chdir('/home/chi-pc/casmi')
import numpy as np, pandas as pd
import compare_paired as CP
p = argparse.ArgumentParser(); p.add_argument('a'); p.add_argument('cfg_a'); p.add_argument('b'); p.add_argument('cfg_b')
p.add_argument('--lockbox', default='include', choices=['include', 'exclude']); p.add_argument('--scen', default='')
p.add_argument('--boot', type=int, default=1000)
A = p.parse_args()
SPL = ['H_np', 'H_coc', 'R_nl']
E180 = ['H_e180', 'R_e180']


def per_query_rr(path, cfg, splits=SPL):
    u, an, c, k, q = [float(x) for x in cfg.split(',')]
    G = pd.read_parquet(path, columns=['qkey', 'split', 'label', 'is_gen', 'gen_src', 'scoreB', 'in_tr', 'in_coc'])
    G = G[G.split.isin(splits)].reset_index(drop=True)
    gen = G.is_gen.fillna(0).values == 1; src = np.where(gen, G.gen_src.fillna(-1).values, -1).astype(int)
    keys, qi = np.unique(G.qkey.values, return_inverse=True); NQ = len(keys); cnt = np.bincount(qi, minlength=NQ).astype(float)

    def gstd(v, min_n):
        s1 = np.bincount(qi, weights=v, minlength=NQ); s2 = np.bincount(qi, weights=v * v, minlength=NQ)
        sd = np.sqrt(np.clip((s2 - s1 * s1 / np.maximum(cnt, 1)) / np.maximum(cnt - 1, 1), 0, None))
        sd = np.where(cnt >= min_n, sd, 1.0); sd = np.where(sd > 0, sd, 1.0)
        return sd[qi]
    s = G.scoreB.values.astype(float)
    pen = np.zeros(len(G)); pen[gen & (src != 1)] = c; pen[src == 1] = an
    s = s - pen * gstd(s, 2)
    coc = (G.in_coc.fillna(0).values > 0) & ~gen; pco = (G.in_coc.fillna(0).values <= 0) & (G.in_tr.fillna(0).values <= 0) & ~gen
    if k:
        s = s + k * gstd(s, 3) * coc
    if q:
        s = s - q * gstd(s, 3) * pco
    lab = G.label.values.astype(bool)
    tv = np.full(NQ, np.inf); np.minimum.at(tv, qi[lab], -s[lab]); tv = -tv
    has_t = np.zeros(NQ, bool); has_t[np.unique(qi[lab])] = True
    r = 1 + np.bincount(qi, weights=(s > tv[qi]).astype(float), minlength=NQ)
    return pd.Series(np.where(has_t & (r <= 25), 1.0 / r, 0.0), index=keys)


ra, rb = per_query_rr(A.a, A.cfg_a), per_query_rr(A.b, A.cfg_b)
Qa = CP.per_query(A.a, 'scoreB', SPL).set_index('qkey')
keys = Qa.index.intersection(ra.index).intersection(rb.index)
Q = Qa.loc[keys]; RA = ra.loc[keys].values; RB = rb.loc[keys].values
lock = Q.struct.map(lambda s_: int(hashlib.md5(f'lockbox:{s_}'.encode()).hexdigest()[:8], 16) % 5 == 0).values
use = (~lock if A.lockbox == 'exclude' else np.ones(len(Q), bool)).astype(float)
rs = pd.read_parquet('work/class3_reach_struct.parquet').set_index('struct')
cells = pd.read_parquet('work/class3n_cells.parquet').set_index('struct'); nov = pd.read_parquet('work/class3n_novel.parquet')
spf = pd.read_parquet('work/splits.parquet', columns=['in_coc']).in_coc.astype(bool)
st = Q.struct; c1 = (Q.cls == 'class1').values; c2o = ((Q.cls == 'class2') & Q.obscure.eq(True)).values
coc_t = st.map(spf).fillna(False).values.astype(bool)
lib1 = st.map(rs.lib1); db1 = st.map(rs.db1).eq(True).values; iso1 = st.map(cells.iso1)
c3r = (Q.cond == 'C3').values & lib1.eq(False).values
W = {'C1': c1.astype(float), 'C2cv': c2o.astype(float)}
for share in (0.65, 0.72, 0.84):
    nc, nn = (c2o & coc_t).sum(), (c2o & ~coc_t).sum()
    W[f'C2mix{share}'] = np.where(c2o & coc_t, share / max(nc, 1), 0.0) + np.where(c2o & ~coc_t, (1 - share) / max(nn, 1), 0.0)
sh = db1[c3r].mean() if c3r.any() else 0.5
W['C3R'] = np.where(c3r, np.where(db1, 0.5 / sh, 0.5 / (1 - sh)), 0.0)
ck = np.where(db1, 'T', 'F') + '|' + np.where(iso1.eq(True).values, 'T', 'F')
pn = pd.Series(np.where(nov.db1, 'T', 'F') + '|' + np.where(nov.iso1, 'T', 'F')).value_counts(normalize=True)
known = c3r & iso1.notna().values; pc = pd.Series(ck[known]).value_counts(normalize=True)
W['C3N'] = np.where(known, [pn.get(x, 0.0) / pc.get(x, 1.0) for x in ck], 0.0)
# R5 views (new): documented / all class 2 (C2 condition only, as C2cv: class == class2)
c2a = (Q.cls == 'class2').values; c2d = c2a & ~Q.obscure.eq(True).values
W['C2doc'] = c2d.astype(float); W['C2all'] = c2a.astype(float)
SCEN = json.loads(open(A.scen).read() if os.path.isfile(A.scen) else A.scen) if A.scen else  [[mt, e3, shr, 1.0] for mt, e3s in (('R', (0.1, 0.19, 0.3)), ('N', (0.25, 0.43))) for e3 in e3s
                                          for shr in (0.65, 0.72, 0.84)]
wts = np.array([x[3] for x in SCEN], float); wts /= wts.sum()


def mean(r, w, msk):
    w = w * msk
    return float((r * w).sum() / w.sum()) if w.sum() > 0 else float('nan')


def stats(msk):
    d = {}
    for nm in ['C1', 'C2cv', 'C2mix0.65', 'C2mix0.72', 'C2mix0.84', 'C3R', 'C3N', 'C2doc', 'C2all']:
        d[nm] = mean(RB, W[nm], msk) - mean(RA, W[nm], msk)
    d['TM'] = 0.168 * d['C1'] + 0.33 * d['C2cv'] + 0.19 * d['C3R']
    d['scen'] = [0.172 * d['C1'] + 0.366 * d[f'C2mix{shr}'] + e3 * d['C3' + mt] for mt, e3, shr, _ in SCEN]
    d['E'] = float(np.dot(wts, d['scen']))
    d['E_doc'] = float(np.dot(wts, [0.172 * d['C1'] + 0.366 * d['C2doc'] + e3 * d['C3' + mt] for mt, e3, shr, _ in SCEN]))
    return d


full = stats(use)
codes, uq = pd.factorize(st.values); rng = np.random.default_rng(1); BE, BTM = [], []
BX = {k: [] for k in ('C2cv', 'C2doc', 'C2all', 'E_doc', 'C1')}
for _ in range(A.boot):
    wq = np.bincount(rng.integers(0, len(uq), len(uq)), minlength=len(uq))[codes].astype(float) * use
    s_ = stats(wq); BE.append(s_['E']); BTM.append(s_['TM'])
    for k in BX:
        BX[k].append(s_[k])
BE = np.array(BE); se = BE.std()
print(f'A = {A.a} [{A.cfg_a}]\nB = {A.b} [{A.cfg_b}]\npaired queries {int(use.sum())} (lockbox {A.lockbox}) | C1 {int((c1 * use).sum())} | '
      f'C2 obscure {int((c2o * use).sum())} | C3R {int((c3r * use).sum())}')
print('per class (B - A): ' + ' | '.join(f'{k} {full[k]:+.4f}' for k in ['C1', 'C2cv', 'C2mix0.72', 'C3R', 'C3N']))
print('TM_mix v2 per scenario: ' + ' | '.join(f'{mt}{e3}/{shr}: {v:+.4f}' for (mt, e3, shr, _), v in zip(SCEN, full['scen'])))
print(f'expected TM_mix v2 gain {full["E"]:+.5f} [{np.quantile(BE, .025):+.5f}, {np.quantile(BE, .975):+.5f}] z {full["E"] / max(se, 1e-12):+.2f} | '
      f'guard TM {full["TM"]:+.5f} [{np.quantile(BTM, .025):+.5f}, {np.quantile(BTM, .975):+.5f}] | H splits expected {stats(use * Q.split.isin(["H_np", "H_coc"]).values)["E"]:+.5f}')
# ---- R5 views ----
ci = lambda k: f'[{np.quantile(BX[k], .025):+.4f}, {np.quantile(BX[k], .975):+.4f}]'
print('R5 per split (B - A): ' + ' | '.join(
    f'{sp_} C1 {mean(RB, W["C1"], use * (Q.split == sp_).values) - mean(RA, W["C1"], use * (Q.split == sp_).values):+.4f} '
    f'C2 {mean(RB, W["C2all"], use * (Q.split == sp_).values) - mean(RA, W["C2all"], use * (Q.split == sp_).values):+.4f}' for sp_ in SPL))
print(f'R5 class 2 (B - A): obscure CV mix {full["C2cv"]:+.4f} {ci("C2cv")} | documented {full["C2doc"]:+.4f} {ci("C2doc")} | all {full["C2all"]:+.4f} '
      f'{ci("C2all")} | n documented {int((c2d * use).sum())}, all {int((c2a * use).sum())}')
sd_doc = np.std(BX['E_doc'])
print(f'R5 documented-world objective E_doc {full["E_doc"]:+.5f} {ci("E_doc")} z {full["E_doc"] / max(sd_doc, 1e-12):+.2f} '
      f'(obscure-world E {full["E"]:+.5f})')
# e180 view
ea, eb = per_query_rr(A.a, A.cfg_a, E180), per_query_rr(A.b, A.cfg_b, E180)
Qe = CP.per_query(A.a, 'scoreB', E180).set_index('qkey')
ke = Qe.index.intersection(ea.index).intersection(eb.index)
Qe = Qe.loc[ke]; EA = ea.loc[ke].values; EB = eb.loc[ke].values
lke = Qe.struct.map(lambda s_: int(hashlib.md5(f'lockbox:{s_}'.encode()).hexdigest()[:8], 16) % 5 == 0).values
ue = (~lke if A.lockbox == 'exclude' else np.ones(len(Qe), bool)).astype(float)
e1 = (Qe.cls == 'class1').values.astype(float); e2 = (Qe.cls == 'class2').values.astype(float)
ce, ue_ = pd.factorize(Qe.struct.values); rng2 = np.random.default_rng(2); b1, b2 = [], []
for _ in range(A.boot):
    wq = np.bincount(rng2.integers(0, len(ue_), len(ue_)), minlength=len(ue_))[ce].astype(float) * ue
    b1.append(mean(EB, e1, wq) - mean(EA, e1, wq)); b2.append(mean(EB, e2, wq) - mean(EA, e2, wq))
d1 = mean(EB, e1, ue) - mean(EA, e1, ue); d2 = mean(EB, e2, ue) - mean(EA, e2, ue)
print(f'R5 e180 (B - A): C1 {d1:+.4f} [{np.quantile(b1, .025):+.4f}, {np.quantile(b1, .975):+.4f}] (n {int((e1 * ue).sum())}) | '
      f'C2 {d2:+.4f} [{np.quantile(b2, .025):+.4f}, {np.quantile(b2, .975):+.4f}] (n {int((e2 * ue).sum())})')
