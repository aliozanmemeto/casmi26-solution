"""Fragment-density correction of the in-silico fragmentation score (review plan #7). A candidate with many distinct fragment masses
explains more peaks by chance; fr_e2 does not correct for that. Side table keyed by (qid, cond, db_idx) for cv_ranker --extra, computed
under the v9 fragment settings ('f1par': peak threshold 0.002, weights sqrt(I) * mz^0.5, parity H-shift rule):
  fr_nfrag    log(number of distinct fragment masses)                       (review: within-query corr. with fr_e2 median +0.30)
  fr_e2_adj   fr_e2 - 0.1 * fr_nfrag                                         (the reviewer's single-scalar correction)
  fr_e2_null  chance explained weight: peaks shifted by integer offsets that no fragment rule produces (+-3, +-5, +-7, +-9 Da;
              integer shifts keep realistic mass defects), averaged over the shifts
  fr_e2_x     fr_e2 - fr_e2_null (observed minus expected explanation); fr_e1_x likewise for the 1-cut score
  fr_llr      peak-wise log-likelihood ratio: explained peak i adds w_i log(q / p_i + 1 - q), unexplained adds w_i log(1 - q), with p_i the
              chance that the candidate explains peak i (fraction of shifts, Jeffreys-smoothed) and q = 0.5
All scores are means over the query spectra, like fr_e1 / fr_e2 / fr_frac. The observed scores must reproduce the stored columns (checked).
Spectra as run_features.query_spectra (CV precursor noise) -> prep_peaks.
Usage: python patch_fragnull.py --feats a.parquet,... --queries q1.parquet,... --out work/fragnull_side.parquet [--workers 12]"""
import sys, os, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from numba import njit
from multiprocessing import get_context
from pipeline import prep_peaks
import fragvar as FX

p = argparse.ArgumentParser()
p.add_argument('--feats', required=True)
p.add_argument('--queries', required=True)
p.add_argument('--out', required=True)
p.add_argument('--workers', type=int, default=12)
p.add_argument('--limit', type=int, default=0, help='first N (qid, cond) groups only (tests)')
a = p.parse_args()
W = 'work'
CFG = dict(FX.DEFAULT, thr=0.002, mzpow=0.5, hmask=FX.hmask(c1=(-1, 0, 1), c2=(-2, 0)))   # = fragtool FRAG_CFGS['f1par']
SHIFTS = np.array([-9.0, -7.0, -5.0, -3.0, 3.0, 5.0, 7.0, 9.0])
Q_SIG = 0.5
OUT_COLS = ['fr_nfrag', 'fr_e2_adj', 'fr_e2_null', 'fr_e2_x', 'fr_e1_x', 'fr_llr']
DS = pd.read_parquet(f'{W}/train_ds.parquet', columns=['spec_idx', 'adduct_id', 'prec_mz'])
ADD = __import__('json').load(open(f'{W}/vocab.json'))['ADDUCT_LIST']
MZ = np.load(f'{W}/spec_mz.npy', mmap_mode='r'); IT = np.load(f'{W}/spec_int.npy', mmap_mode='r'); OFF = np.load(f'{W}/spec_off.npy', mmap_mode='r')
PREC_NOISE = np.load(f'{W}/cv_prec_noise.npy') if os.environ.get('CASMI_CV_PREC_NOISE', '1') == '1' else np.zeros(len(DS))


@njit(cache=True)
def explain_peaks(frag_m, frag_c, peaks_mz, shifts, tol_da, tol_ppm, prec_neutral, allowed):
    """Per-peak version of fragvar.explain_mask: best (fewest-cut) explanation class of every peak, 0 = unexplained, 1 = precursor
    or 1-cut, 2-3 = more cuts. Summing the weights of classes 1 and >=1 gives explain_mask's e1 and e2 exactly."""
    best = np.zeros(len(peaks_mz), dtype=np.int8)
    for p in range(len(peaks_mz)):
        mz = peaks_mz[p]
        tol = max(tol_da, mz * tol_ppm * 1e-6)
        b = 0
        for s in range(len(shifts)):
            for h in range(-2, 3):
                if allowed[0, h + 2] and abs(prec_neutral + shifts[s] + h * 1.00782503207 - mz) <= tol:
                    b = 1
        if b == 0:
            for s in range(len(shifts)):
                for h in range(-2, 3):
                    target = mz - shifts[s] - h * 1.00782503207
                    lo = np.searchsorted(frag_m, target - tol)
                    hi = np.searchsorted(frag_m, target + tol)
                    for k in range(lo, hi):
                        c = frag_c[k]
                        if c > 3 or not allowed[c, h + 2]:
                            continue
                        if b == 0 or c < b:
                            b = c
        best[p] = b
    return best


def spectra_of(rows):   # as run_features.query_spectra, keeping what the fragment scorer reads
    out = []
    for r in rows:
        i = DS.spec_idx.values[r]; s, e = OFF[i], OFF[i + 1]
        prec = DS.prec_mz.values[r] * (1 + PREC_NOISE[r] * 1e-6)
        mz, it = prep_peaks(np.asarray(MZ[s:e]), np.asarray(IT[s:e]), prec)
        out.append((mz, it, ADD[DS.adduct_id.values[r]]))
    return out


def score_one(fm, fc, tot, prepped):
    """Observed (e1, e2, frac) and the density-corrected scores of one candidate, means over spectra."""
    obs = np.zeros(3); null = np.zeros(2); llr = 0.0
    K = len(SHIFTS)
    for mz, w, sh in prepped:
        b = explain_peaks(fm, fc, mz, sh, CFG['tol_da'], CFG['tol_ppm'], tot, CFG['hmask'])
        ex = b >= 1
        obs += (w[b == 1].sum(), w[ex].sum(), ex.sum() / max(len(mz), 1))
        hit = np.zeros(len(mz)); hit1 = np.zeros(len(mz))
        for d in SHIFTS:
            bd = explain_peaks(fm, fc, mz + d, sh, CFG['tol_da'], CFG['tol_ppm'], tot, CFG['hmask'])
            hit += bd >= 1; hit1 += bd == 1
        null += ((w * hit1).sum() / K, (w * hit).sum() / K)
        pi = (hit + 0.5) / (K + 1.0)
        llr += float((w * np.where(ex, np.log(Q_SIG / pi + 1 - Q_SIG), np.log(1 - Q_SIG))).sum())
    k = max(len(prepped), 1)
    return obs / k, null / k, llr / k


_CACHE = {}


def work(task):
    key, rows, smiles = task
    prepped = FX.prep_spectra(spectra_of(rows), CFG)
    res = np.full((len(smiles), 3 + len(OUT_COLS)), np.nan, dtype=np.float64)
    for i, smi in enumerate(smiles):
        if smi not in _CACHE:
            if len(_CACHE) > 20000:
                _CACHE.clear()
            g = FX.frag_graph(smi)
            if g is None:
                _CACHE[smi] = None
            else:
                am, bu, bv, ring, rp = g
                d = FX.DEFAULT
                _CACHE[smi] = (FX.enumerate_fragments(am, bu, bv, ring, rp, d['max_pairs'], d['depth3'], d['max_triples']), am.sum())
        fr = _CACHE[smi]
        if fr is None or len(fr[0][0]) == 0:   # the stored features are 0 for these (fragtool skips them)
            res[i, :3] = 0.0
            continue
        (fm, fc), tot = fr
        obs, null, llr = score_one(fm, fc, tot, prepped)
        nfrag = np.log(len(fm))
        res[i] = (obs[0], obs[1], obs[2], nfrag, obs[1] - 0.1 * nfrag, null[1], obs[1] - null[1], obs[0] - null[0], llr)
    return key, res


def main():
    cols = ['qid', 'cond', 'db_idx', 'smiles', 'fr_e1', 'fr_e2', 'fr_frac']
    d = pd.concat([pd.read_parquet(f, columns=cols) for f in a.feats.split(',')], ignore_index=True)
    qs = pd.concat([pd.read_parquet(f, columns=['qid', 'rows']) for f in a.queries.split(',')]).drop_duplicates('qid').set_index('qid')
    groups = list(d.groupby(['qid', 'cond'], sort=True))   # sorted by qid: the conditions of a query share the worker cache
    if a.limit:
        groups = groups[:a.limit]
    tasks = [((q, c), np.asarray(qs.loc[q, 'rows']), g.smiles.tolist()) for (q, c), g in groups]
    print('groups', len(tasks), 'rows', sum(len(t[2]) for t in tasks), 'shifts', SHIFTS.tolist(), flush=True)
    out = {}; t0 = time.time()
    with get_context('fork').Pool(a.workers) as pool:
        for k, (key, res) in enumerate(pool.imap(work, tasks, chunksize=8)):
            out[key] = res
            if (k + 1) % 2000 == 0:
                print(f'{k + 1}/{len(tasks)} groups, {time.time() - t0:.0f}s', flush=True)
    parts = []
    for (q, c), g in groups:
        res = out[(q, c)]
        df = g[['qid', 'cond', 'db_idx', 'fr_e1', 'fr_e2', 'fr_frac']].copy()
        for j, n in enumerate(['chk_e1', 'chk_e2', 'chk_frac'] + OUT_COLS):
            df[n] = res[:, j]
        parts.append(df)
    side = pd.concat(parts, ignore_index=True)
    for c in ['e1', 'e2', 'frac']:   # the observed scores must reproduce the stored features (float32 in the tables)
        dev = np.abs(side[f'chk_{c}'].values.astype(np.float32).astype(np.float64) - side[f'fr_{c}'].values.astype(np.float64))
        print(f'recomputed vs stored fr_{c}: max |diff| {dev.max():.3g}, rows > 1e-6: {int((dev > 1e-6).sum())}', flush=True)
    print('correlations (all rows):')
    print(side[['fr_e2'] + OUT_COLS].corr().round(3).to_string(), flush=True)
    side = side.drop(columns=['fr_e1', 'fr_e2', 'fr_frac', 'chk_e1', 'chk_e2', 'chk_frac'])
    for c in OUT_COLS:
        side[c] = side[c].astype(np.float32)
    side.to_parquet(a.out)
    print('wrote', a.out, side.shape, f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
