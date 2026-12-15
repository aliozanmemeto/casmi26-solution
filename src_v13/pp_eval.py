"""Feature-plan check: do the stage-B gains of the surviving features survive the DEPLOYED post-processing?
v11 package (RESULTS.md 'v11 decisions'): COCONUT boost 0.5 SD, then PubChem-only demotion 0.5 SD (src_v13/pp_compare.py
conventions; database-only lists, so the per-source hedge is a no-op). Paired per query, NP splits, lockbox excluded,
compare_paired hygiene and true classes. Reports dC1, dC2obs, dC2obs COCONUT / PubChem-only, dC2mix(0.72), H_np class 2,
J_obs, J_obs_ns (e = 0.164/0.335, no class 3), TM_mix v2 (DB-only: 0.172 dC1 + 0.366 dC2mix) with joint structure-bootstrap z,
raw vs post-processed. Arms are comma-separated lists of score files (seed-averaged = 'bag'); 'file::col+b*feat' adds a side
column post hoc.
(Restored 2026-10-27 into src_v13 from the session record after the reboot wiped the scratchpad original
features_1026/plan/pp_eval.py; outputs now go to work/pp_eval. The '::ion' side table was in the lost scratchpad.)
usage: python -I pp_eval.py NAME A_FILES B_FILES [--nboot 2000]"""
import sys, os, hashlib, argparse
sys.dont_write_bytecode = True
sys.path.insert(0, '/home/chi-pc/casmi/src_v10'); os.chdir('/home/chi-pc/casmi')
import numpy as np, pandas as pd
import compare_paired as CP

OUT = '/home/chi-pc/casmi/work/pp_eval'
os.makedirs(OUT, exist_ok=True)
SPL = ['H_np', 'H_coc', 'R_nl']
p = argparse.ArgumentParser(); p.add_argument('name'); p.add_argument('A'); p.add_argument('B')
p.add_argument('--nboot', type=int, default=2000); p.add_argument('--splits', default='H_np,H_coc,R_nl'); p.add_argument('--est', default='bag', choices=['bag', 'mean']); p.add_argument('--k', type=float, default=0.5); p.add_argument('--q', type=float, default=0.5)
a = p.parse_args()
SPL = a.splits.split(',')
REF = '/home/chi-pc/casmi/work/cvB2_v10ng_scores.parquet'


def load_arm(spec):
    files = spec.split(',')
    post = None
    if '::' in files[-1]:
        files[-1], post = files[-1].split('::')
    d = pd.read_parquet(files[0], columns=['qkey', 'split', 'label', 'in_tr', 'in_coc', 'scoreB'])
    s = d.scoreB.values.astype(np.float64).copy()
    for f in files[1:]:
        e = pd.read_parquet(f, columns=['qkey', 'scoreB'])
        assert (e.qkey.values == d.qkey.values).all(), f'row order differs: {f}'
        s += e.scoreB.values
    d['scoreB'] = s / len(files)
    if post:   # e.g. ion:0.3 -> scoreB + 0.3 * ion_ll from the side table (missing rows: query mean, rank-neutral)
        nm, b = post.split(':'); b = float(b)
        side = SIDE[nm]
        key = d[['qkey']].copy(); key['db_idx'] = pd.read_parquet(files[0], columns=['db_idx']).db_idx.values
        v = key.merge(side, on=['qkey', 'db_idx'], how='left')['v'].values
        vq = pd.Series(v).groupby(d.qkey.values).transform('mean').values
        v = np.where(np.isnan(v), vq, v); v = np.where(np.isnan(v), 0.0, v)
        d['scoreB'] = d.scoreB.values + b * v
    return d[d.split.isin(SPL)].reset_index(drop=True)


SIDE = {}
if '::ion' in a.A + a.B:
    raise SystemExit('the ion side table (critic_npchem/full_ion_rows.parquet) was lost with the scratchpad; rebuild it first')


def rr(d, k, q):
    keys, qi = np.unique(d.qkey.values, return_inverse=True); NQ = len(keys); cnt = np.bincount(qi, minlength=NQ).astype(float)

    def gstd(v, min_n):
        s1 = np.bincount(qi, weights=v, minlength=NQ); s2 = np.bincount(qi, weights=v * v, minlength=NQ)
        sd = np.sqrt(np.clip((s2 - s1 * s1 / np.maximum(cnt, 1)) / np.maximum(cnt - 1, 1), 0, None))
        sd = np.where(cnt >= min_n, sd, 1.0); sd = np.where(sd > 0, sd, 1.0)
        return sd[qi]
    s = d.scoreB.values.astype(float).copy()
    coc = d.in_coc.fillna(0).values > 0; pco = (d.in_coc.fillna(0).values <= 0) & (d.in_tr.fillna(0).values <= 0)
    if k:
        s = s + k * gstd(s, 3) * coc
    if q:
        s = s - q * gstd(s, 3) * pco
    lab = d.label.values.astype(bool)
    tv = np.full(NQ, np.inf); np.minimum.at(tv, qi[lab], -s[lab]); tv = -tv
    has_t = np.zeros(NQ, bool); has_t[np.unique(qi[lab])] = True
    r = 1 + np.bincount(qi, weights=(s > tv[qi]).astype(float), minlength=NQ)
    return pd.Series(np.where(has_t & (r <= 25), 1.0 / r, 0.0), index=keys)


_tag = f"{int(os.path.getmtime('work/truth_doc.parquet'))}" + ('_clean' if os.environ.get('CASMI_EXCLUDE_FLAGS') else '')   # cache keyed on the
# truth_doc version and the flag exclusion (a stale cache once kept the pre-fix obscure flags)
qcache = f'{OUT}/q_meta_{_tag}.parquet' if a.splits == 'H_np,H_coc,R_nl' else f'{OUT}/q_meta_' + a.splits.replace(',', '_') + f'_{_tag}.parquet'
if os.path.exists(qcache):
    Q = pd.read_parquet(qcache)
else:
    Q = CP.per_query(REF, 'scoreB', SPL)[['qkey', 'struct', 'cls', 'split', 'obscure', 'n_spec', 'sid']]
    Q.to_parquet(qcache)
lock = Q.struct.map(lambda x: int(hashlib.md5(f'lockbox:{x}'.encode()).hexdigest()[:8], 16) % 5 == 0).values
Q = Q[~lock].reset_index(drop=True)
spf = pd.read_parquet('work/splits.parquet', columns=['in_coc']).in_coc.astype(bool)
Q['coc_t'] = Q.struct.map(spf).fillna(False).values.astype(bool)
Q['wns'] = CP.ns_weights(Q)
if a.est == 'bag':
    DA, DB = [load_arm(a.A)], [load_arm(a.B)]
else:   # per-query RR averaged over seeds (unequal seed counts allowed)
    DA, DB = [load_arm(f) for f in a.A.split(',')], [load_arm(f) for f in a.B.split(',')]
codes, uq = pd.factorize(Q.struct); K = len(uq)
rng = np.random.default_rng(7); W = rng.multinomial(K, np.full(K, 1.0 / K), size=a.nboot).astype(float)
c1 = (Q.cls == 'class1').values; c2 = (Q.cls == 'class2').values; c2o = c2 & Q.obscure.eq(True).values
coc = Q.coc_t.values; hnp = (Q.split == 'H_np').values
sh = coc[c2o].mean() if c2o.any() else 0.5; sh = min(max(sh, 1e-3), 1 - 1e-3); wmix = np.where(coc, 0.72 / sh, 0.28 / (1 - sh))
rows = []; per_q = {}
for tag, k, q in (('raw', 0.0, 0.0), ('pp', a.k, a.q)):
    ra = np.mean([rr(x, k, q).reindex(Q.qkey).values for x in DA], 0); rb = np.mean([rr(x, k, q).reindex(Q.qkey).values for x in DB], 0)
    assert not np.isnan(ra).any() and not np.isnan(rb).any()
    d = rb - ra; per_q[tag] = d

    def cm(mask, w=None):
        w = np.ones(len(d)) if w is None else w
        S = np.bincount(codes[mask], weights=(d * w)[mask], minlength=K); C = np.bincount(codes[mask], weights=w[mask], minlength=K)
        return S.sum() / max(C.sum(), 1e-12), (W @ S) / np.maximum(W @ C, 1e-12)
    m1, b1 = cm(c1); m2o, b2o = cm(c2o); mmix, bmix = cm(c2o, wmix); m1n, b1n = cm(c1, Q.wns.values); m2n, b2n = cm(c2o, Q.wns.values)
    mcoc, bcoc = cm(c2o & coc); mpc, bpc = cm(c2o & ~coc); mh, bh = cm(c2 & hnp)
    J = (0.164 * m1 + 0.335 * m2o, 0.164 * b1 + 0.335 * b2o); Jn = (0.164 * m1n + 0.335 * m2n, 0.164 * b1n + 0.335 * b2n)
    T = (0.172 * m1 + 0.366 * mmix, 0.172 * b1 + 0.366 * bmix)
    ci = lambda b: f'[{np.percentile(b, 2.5):+.4f},{np.percentile(b, 97.5):+.4f}]'
    print(f'{a.name} {tag}: C1 {m1:+.4f} {ci(b1)} | C2obs {m2o:+.4f} {ci(b2o)} (COC {mcoc:+.4f} / PC {mpc:+.4f}) | C2mix {mmix:+.4f} {ci(bmix)} | '
          f'H_np C2 {mh:+.4f} {ci(bh)} | J_obs {J[0]:+.5f} z {J[0] / J[1].std():+.2f} | J_obs_ns {Jn[0]:+.5f} z {Jn[0] / Jn[1].std():+.2f} | '
          f'TM_mix_v2 {T[0]:+.5f} z {T[0] / T[1].std():+.2f}', flush=True)
    rows.append(dict(name=a.name, est=a.est, pp=tag, C1=m1, C2obs=m2o, C2coc=mcoc, C2pc=mpc, C2mix=mmix, Hnp_C2=mh, J_obs=J[0], J_obs_z=J[0] / J[1].std(),
                     J_obs_ns=Jn[0], J_obs_ns_z=Jn[0] / Jn[1].std(), TM2=T[0], TM2_z=T[0] / T[1].std()))
res = f'{OUT}/pp_eval_results.csv'
pd.DataFrame(rows).to_csv(res, mode='a', header=not os.path.exists(res), index=False)
pd.DataFrame({'qkey': Q.qkey, 'd_raw': per_q['raw'], 'd_pp': per_q['pp']}).to_parquet(f'{OUT}/pq_{a.name}.parquet')
