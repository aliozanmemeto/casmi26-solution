"""Database-part TM_mix v2 comparison of two stage-B arms (2026-10-28; generalised from the research workflow's
work/research_1027/shift3_prior/c1w_ns.py, reviewed): TM_db = 0.172 C1 + 0.366 C2mix (obscure class-2 truths, truth_doc v2,
reweighted to a 72% COCONUT share by splits.parquet in_coc), C1/C1s/C2 queries of the NP splits, after the deployed source prior
(COCONUT +K SD, then PubChem-only -Q SD on the within-list SD, as postproc_grid / kaggle_infer). Each arm is a comma-separated list
of score files of the same rows; their scoreB are averaged (bag of scores = the deployed seed ensemble; row order asserted).
Hygiene as compare_paired.per_query (orphan truths, C1/C1s copies of C2, C1s duplicates of C1). Views: plain / ns (spectra per
molecule to the test mix, class-conditional) / raked (n_spec x polarity x stepped CE cells to the visible test design, as
src_v13/cv_to_lb_tl.py) x unclean / clean (CV-only artefact query sets of work/flags_all/flags_qid.parquet dropped). Structure
bootstrap (500), lockbox excluded unless --lockbox include.
usage: python -I tm_db_compare.py A_FILES B_FILES [--k 0.5] [--q 0.25] [--lockbox exclude|include]"""
import os, sys, json, hashlib, argparse
import numpy as np, pandas as pd
os.chdir('/home/chi-pc/casmi')
p = argparse.ArgumentParser(); p.add_argument('A'); p.add_argument('B')
p.add_argument('--k', type=float, default=0.5); p.add_argument('--q', type=float, default=0.25)
p.add_argument('--lockbox', default='exclude', choices=['exclude', 'include']); p.add_argument('--nboot', type=int, default=500)
a = p.parse_args()
SPL = {'H_np', 'H_coc', 'R_nl'}
cols = ['qkey', 'cond', 'split', 'label', 'scoreB', 'in_tr', 'in_coc', 'in_pc', 'db_idx']
tc = pd.read_parquet('work/true_class.parquet', columns=['qkey', 'true_class', 'dup_of_C1']).drop_duplicates('qkey').set_index('qkey')
doc = pd.read_parquet('work/truth_doc.parquet', columns=['struct', 'obscure']).drop_duplicates('struct').set_index('struct').obscure
sp = pd.read_parquet('work/splits.parquet', columns=['in_coc']).in_coc.astype(bool)
fx = pd.read_parquet('work/flags_all/flags_qid.parquet', columns=['qid', 'flag']); BAD = set(fx.qid[fx.flag.astype(bool)])
ADD = json.load(open('work/vocab.json'))['ADDUCT_LIST']
DS = pd.read_parquet('work/train_ds.parquet', columns=['adduct_id', 'ce_n', 'ce_min', 'ce_max'])
pos_row = np.array([ADD[i].endswith('+') for i in DS.adduct_id.values])
stp_row = ((DS.ce_n.values >= 2) | (DS.ce_min.notna().values & DS.ce_max.notna().values & (DS.ce_min.values != DS.ce_max.values)))
del DS
qq = pd.concat([pd.read_parquet(f'work/{f}', columns=['qid', 'rows', 'k']) for f in ['queries_H.parquet', 'queries_R.parquet']]).drop_duplicates('qid').set_index('qid')
nsb = lambda n: np.select([n <= 1, n == 2, n <= 4], ['1', '2', '3-4'], '5+')


def qcell(qid):
    r = np.asarray(qq.loc[qid, 'rows']); pz = pos_row[r]
    pol = 'pos' if pz.all() else ('neg' if not pz.any() else 'mixed')
    return f"{nsb(np.array([len(r)]))[0]}|{pol}|{bool(stp_row[r].any())}"


T = pd.read_parquet('work/err_c2_1027/spectrum/test_props.parquet')
T['cell'] = nsb(T.n_spec.values) + '|' + T.pol.astype(str).values + '|' + T.stepped_any.astype(str).values
tgt_cell = T.cell.value_counts(normalize=True)
NS_TARGET = {'1': 0.138, '2': 0.242, '3-4': 0.512, '5+': 0.108}


def load_bag(spec):
    fs = spec.split(',')
    t = pd.read_parquet(fs[0], columns=cols)
    s = t.scoreB.values.astype(np.float64).copy()
    for f in fs[1:]:
        e = pd.read_parquet(f, columns=['qkey', 'db_idx', 'scoreB'])
        assert (e.qkey.values == t.qkey.values).all() and (e.db_idx.values == t.db_idx.values).all(), f'row order differs: {f}'
        s += e.scoreB.values
    t['scoreB'] = s / len(fs)
    return t


def per_query(t, k, q):
    t = t[t.split.isin(SPL) & t['cond'].isin(['C1', 'C1s', 'C2'])].reset_index(drop=True)
    qi, keys = pd.factorize(t.qkey.values); NQ = len(keys)
    lab = t.label.values.astype(bool); s0 = t.scoreB.values.astype(float)
    in_tr = t.in_tr.fillna(0).values; in_coc = t.in_coc.fillna(0).values; in_pc = t.in_pc.fillna(0).values
    cnt = np.bincount(qi, minlength=NQ).astype(float)
    tl = np.zeros(NQ, bool); tl[np.unique(qi[lab])] = True
    trin = np.zeros(NQ); np.maximum.at(trin, qi[lab], in_tr[lab])
    orow = lab & (in_pc <= 0) & (in_coc <= 0) & (in_tr <= 0); orph = np.zeros(NQ, bool); orph[qi[orow]] = True
    K = pd.DataFrame({'qkey': keys}); K['qid'] = K.qkey.str.split('|').str[0]; K['cond'] = K.qkey.str.split('|').str[1]
    K['struct'] = K.qid.str.rsplit('_', n=1).str[0]
    cls = K.qkey.map(tc.true_class)
    fb = np.where(K['cond'].isin(['C1', 'C1s']), np.where(trin > 0, 'class1', 'class2'), 'class2')
    cls = cls.fillna(pd.Series(fb, index=K.index)).values
    dup1 = K.qkey.map(tc.dup_of_C1).fillna(False).astype(bool).values
    c2q = set(K.qid[K['cond'] == 'C2']); present = set(K.qkey)
    drop = orph | (K['cond'].isin(['C1', 'C1s']).values & (cls == 'class2') & K.qid.isin(c2q).values)
    drop |= (K['cond'] == 'C1s').values & dup1 & (K.qid + '|C1').isin(present).values

    def gstd(v, min_n=3):
        s1 = np.bincount(qi, weights=v, minlength=NQ); s2 = np.bincount(qi, weights=v * v, minlength=NQ)
        var = (s2 - s1 * s1 / np.maximum(cnt, 1)) / np.maximum(cnt - 1, 1)
        sd = np.sqrt(np.clip(var, 0, None)); sd = np.where(cnt >= min_n, sd, 1.0); sd = np.where(sd > 0, sd, 1.0)
        return sd[qi]
    coc_row = in_coc > 0; pco_row = (in_coc <= 0) & (in_tr <= 0)
    s = s0.copy()
    if k:
        s = s + k * gstd(s) * coc_row
    if q:
        s = s - q * gstd(s) * pco_row
    tv = np.full(NQ, np.inf); np.minimum.at(tv, qi[lab], -s[lab]); tv = -tv
    r = 1 + np.bincount(qi, weights=(s > tv[qi]).astype(float), minlength=NQ)
    K['rr'] = np.where(tl & (r <= 25), 1.0 / r, 0.0)
    K['cls'] = cls; K['drop'] = drop; K['obscure'] = K.struct.map(doc).eq(True).values
    K['coc_t'] = K.struct.map(sp).fillna(False).values.astype(bool); K['bad'] = K.qid.isin(BAD).values
    K['split'] = t.groupby(qi).split.first().values
    return K.set_index('qkey')


RA, RB = per_query(load_bag(a.A), a.k, a.q), per_query(load_bag(a.B), a.k, a.q)
common = RA.index.intersection(RB.index)
Kc = RA.loc[common].copy(); ra = RA.loc[common, 'rr'].values; rb = RB.loc[common, 'rr'].values
if a.lockbox == 'exclude':
    keep = ~Kc.struct.map(lambda x: int(hashlib.md5(f'lockbox:{x}'.encode()).hexdigest()[:8], 16) % 5 == 0).values
    Kc, ra, rb = Kc[keep], ra[keep], rb[keep]
Kc['ncell'] = nsb(Kc.qid.map(qq.k).fillna(1).values)
Kc['cell'] = [qcell(x) for x in Kc.qid.values]
print(f'A = {a.A}\nB = {a.B}\nsource prior COCONUT +{a.k} / PubChem-only -{a.q} SD | lockbox {a.lockbox} | queries {len(Kc)}')
structs = Kc.struct.values; us, sidx = np.unique(structs, return_inverse=True)
rng = np.random.default_rng(7); BW = [np.bincount(rng.integers(0, len(us), len(us)), minlength=len(us)).astype(float)[sidx] for _ in range(a.nboot)]
for clean in (False, True):
    kk = ~Kc['drop'].values & (~Kc.bad.values if clean else True)
    c1 = kk & (Kc.cls.values == 'class1'); c2o = kk & (Kc.cls.values == 'class2') & Kc.obscure.values
    coc = Kc.coc_t.values; hnp = Kc.split.values == 'H_np'
    for wname in ('plain', 'ns', 'raked'):
        if wname == 'plain':
            w = np.ones(len(Kc))
        else:
            w = np.zeros(len(Kc)); key = Kc.ncell.values if wname == 'ns' else Kc.cell.values
            tg = NS_TARGET if wname == 'ns' else tgt_cell
            for m in (c1, c2o):
                cv = pd.Series(key[m]).value_counts(normalize=True)
                w[m] = [tg.get(x, 0.0) / cv.get(x, 1.0) for x in key[m]]
        w_c1 = np.where(c1, w, 0.0)
        mixw = np.where(coc, 0.72 / max((c2o & coc).sum(), 1), 0.28 / max((c2o & ~coc).sum(), 1))
        w_c2 = np.where(c2o, w * mixw, 0.0)

        def J(rr, m=None):
            a1 = w_c1 if m is None else w_c1 * m; a2 = w_c2 if m is None else w_c2 * m
            return 0.172 * (rr * a1).sum() / a1.sum() + 0.366 * (rr * a2).sum() / a2.sum()
        d = J(rb) - J(ra); bs = np.array([J(rb, b) - J(ra, b) for b in BW])
        dc1 = ((rb - ra) * w_c1).sum() / w_c1.sum(); dc2 = ((rb - ra) * w_c2).sum() / w_c2.sum()
        h1 = c1 & hnp
        dh = (rb - ra)[h1].mean() if h1.any() else float('nan')
        print(f'clean={clean!s:5s} {wname:5s}: TM_db A {J(ra):.4f} B {J(rb):.4f} d {d:+.5f} [{np.percentile(bs, 2.5):+.5f}, {np.percentile(bs, 97.5):+.5f}] '
              f'z {d / bs.std():+.2f} | dC1 {dc1:+.4f} dC2mix {dc2:+.4f} | H_np C1 {dh:+.4f} (n {int(h1.sum())})')
