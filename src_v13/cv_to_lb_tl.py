"""Absolute CV-to-leaderboard calibration with the 2026-10-27 measurement fixes (error-anatomy synthesis lever 3): test-mimic score =
0.168 class 1 + 0.33 obscure class 2 (truth_doc v2; COCONUT-mix 0.72 reweighting) + e3 class3R_w, on stage-B CV lists post-processed AS
DEPLOYED (pp_compare transform: per-source hedge u,an,c on the stage-B SD, COCONUT boost k, PubChem-only demotion q), NP splits, lockbox
excluded. Variants: (a) base; (b) clean = CV-only artefact query sets dropped (work/flags_all/flags_qid.parquet); (c) clean + test-like
raking: within each class, query weights rake the joint cells n_spec {1, 2, 3-4, >=5} x polarity {pos, neg, mixed} x stepped-CE {any, none}
to the visible test's molecule distribution (work/err_c2_1027/spectrum/test_props.parquet: same design as the hidden test).
Usage: python cv_to_lb_tl.py NAME=scores.parquet:u,an,c,k,q:LB ...   [--e3 0.105]"""
import sys, os, hashlib, json, argparse
sys.dont_write_bytecode = True
sys.path.insert(0, '/home/chi-pc/casmi/src_v10'); os.chdir('/home/chi-pc/casmi')
import numpy as np, pandas as pd
import compare_paired as CP
p = argparse.ArgumentParser(); p.add_argument('specs', nargs='+'); p.add_argument('--e3', type=float, default=0.105); p.add_argument('--e3_old', type=float, default=0.19)
A = p.parse_args()
SPL = ['H_np', 'H_coc', 'R_nl']
ADD = json.load(open('work/vocab.json'))['ADDUCT_LIST']
DS = pd.read_parquet('work/train_ds.parquet', columns=['adduct_id', 'ce_n', 'ce_min', 'ce_max'])
pos_row = np.array([ADD[i].endswith('+') for i in DS.adduct_id.values])
stp_row = ((DS.ce_n.values >= 2) | (DS.ce_min.notna().values & DS.ce_max.notna().values & (DS.ce_min.values != DS.ce_max.values)))
qq = pd.concat([pd.read_parquet(f'work/{f}', columns=['qid', 'rows']) for f in ['queries_H.parquet', 'queries_R.parquet']]).drop_duplicates('qid').set_index('qid')
def qcell(qid):
    r = np.asarray(qq.loc[qid, 'rows']); pz = pos_row[r]
    pol = 'pos' if pz.all() else ('neg' if not pz.any() else 'mixed')
    return pol, bool(stp_row[r].any())
T = pd.read_parquet('work/err_c2_1027/spectrum/test_props.parquet')
nsb = lambda n: np.select([n <= 1, n == 2, n <= 4], ['1', '2', '3-4'], '5+')
T['cell'] = nsb(T.n_spec.values) + '|' + T.pol.astype(str).values + '|' + T.stepped_any.astype(str).values
tgt = T.cell.value_counts(normalize=True)
rs = pd.read_parquet('work/class3_reach_struct.parquet').set_index('struct')
spf = pd.read_parquet('work/splits.parquet', columns=['in_coc']).in_coc.astype(bool)
FX = pd.read_parquet('work/flags_all/flags_qid.parquet', columns=['qid', 'flag']); BAD = set(FX.qid[FX.flag.astype(bool)])
lock = lambda s: int(hashlib.md5(f'lockbox:{s}'.encode()).hexdigest()[:8], 16) % 5 == 0


def deployed_rr(path, cfg):
    u, an, c, k, q = [float(x) for x in cfg.split(',')]
    cols = ['qkey', 'split', 'label', 'is_gen', 'scoreB', 'in_tr', 'in_coc'] + (['gen_src'] if 'gen_src' in __import__('pyarrow.parquet', fromlist=['x']).read_schema(path).names else [])
    G = pd.read_parquet(path, columns=cols); G = G[G.split.isin(SPL)].reset_index(drop=True)
    gen = G.is_gen.fillna(0).values == 1
    src = np.where(gen, G.gen_src.fillna(-1).values, -1).astype(int) if 'gen_src' in G else np.where(gen, 0, -1)
    keys, qi = np.unique(G.qkey.values, return_inverse=True); NQ = len(keys); cnt = np.bincount(qi, minlength=NQ).astype(float)
    def gstd(v, min_n):
        s1 = np.bincount(qi, weights=v, minlength=NQ); s2 = np.bincount(qi, weights=v * v, minlength=NQ)
        sd = np.sqrt(np.clip((s2 - s1 * s1 / np.maximum(cnt, 1)) / np.maximum(cnt - 1, 1), 0, None))
        sd = np.where(cnt >= min_n, sd, 1.0); sd = np.where(sd > 0, sd, 1.0)
        return sd[qi]
    s = G.scoreB.values.astype(float)
    pen = np.zeros(len(G)); pen[gen & (src != 1)] = c; pen[src == 1] = an
    if (u or an or c) and gen.any():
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


def rake(df, cells):
    w = np.ones(len(df))
    for c in pd.unique(df.cls):
        m = (df.cls == c).values
        cv = pd.Series(cells[m]).value_counts(normalize=True)
        w[m] = [tgt.get(x, 0.0) / cv.get(x, 1.0) for x in cells[m]]
    return w


print(f'test-like target cells (visible test, n {len(T)}):', tgt.round(3).to_dict())
for spec in A.specs:
    name, rest = spec.split('=', 1); path, cfg, lb = rest.split(':')
    Q = CP.per_query(path, 'scoreB', SPL)
    Q = Q[~Q.struct.map(lock).values].copy()
    Q['qid'] = Q.qkey.str.split('|').str[0]
    rr = deployed_rr(path, cfg)
    Q['rr'] = rr.reindex(Q.qkey).fillna(0.0).values
    cellinfo = {qid: qcell(qid) for qid in Q.qid.unique()}
    Q['cell'] = nsb(Q.n_spec.fillna(1).values) + '|' + Q.qid.map(lambda x: cellinfo[x][0]).values + '|' + Q.qid.map(lambda x: str(cellinfo[x][1])).values
    Q['coc'] = Q.struct.map(spf).fillna(False).values
    out = []
    for var in ['base', 'clean', 'clean+testlike']:
        X = Q if var == 'base' else Q[~Q.qid.isin(BAD)]
        w = np.ones(len(X)) if var != 'clean+testlike' else rake(X, X.cell.values)
        def wm(m, ww=None):
            ww = w[m] if ww is None else ww
            return float(np.average(X.rr.values[m], weights=ww)) if ww.sum() > 0 else np.nan
        c1 = wm((X.cls == 'class1').values)
        m2 = ((X.cls == 'class2') & X.obscure.eq(True)).values
        sh = X.coc.values[m2].mean() if m2.any() else 0.5
        mix = np.where(X.coc.values[m2], 0.72 / max(sh, 1e-3), 0.28 / max(1 - sh, 1e-3)) * w[m2]
        c2 = wm(m2, mix)
        m3 = ((X.cls == 'class3') & X.struct.map(rs.lib1).eq(False).values)
        db1 = X.struct.map(rs.db1).eq(True).values[m3]; s3 = db1.mean() if m3.any() else 0.5
        w3 = np.where(db1, 0.5 / max(s3, 1e-3), 0.5 / max(1 - s3, 1e-3)) * w[m3]
        c3 = wm(m3, w3) if m3.any() else 0.0
        tm = 0.168 * c1 + 0.33 * c2 + A.e3 * c3; tm_old = 0.168 * c1 + 0.33 * c2 + A.e3_old * c3
        out.append(f'{var}: C1 {c1:.4f} C2obs-mix {c2:.4f} C3R_w {c3:.4f} -> TM(e3 {A.e3}) {tm:.4f} | TM(e3 {A.e3_old}) {tm_old:.4f}')
    print(f'== {name} (public LB {lb}; deployed pp {cfg}; queries {len(Q)})')
    for o in out:
        print('   ' + o)
