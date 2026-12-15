"""Discriminative fragment explanation (2026-10-25; class-2 misses are 97% same-formula isomers). fr_e2 credits every explained peak,
including peaks that every isomer explains. Per query and per formula group, frac_p = share of the shortlist's same-formula
candidates explaining peak p (f1par settings, per-peak classes as patch_fragnull.explain_peaks); per candidate (means over spectra):
  fr_uniq   sum_p w_p * expl_c(p) * (1 - frac_p)             (intensity explained that most isomers do not explain)
  fr_idf    sum_p w_p * expl_c(p) * log(1 / max(frac_p, 1/n)) / log(n)   (IDF-weighted explanation, scaled to [0, 1])
  fr_miss   sum_p w_p * (1 - expl_c(p)) * frac_p             (intensity most isomers explain but this candidate does not)
Single-candidate formula groups get NaN. The observed fr_e1/fr_e2/fr_frac must reproduce the stored columns (checked).
Usage: python patch_fruniq.py --feats a.parquet,... --queries q1.parquet,... --out work/fruniq_side.parquet [--workers 12]"""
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
OUT_COLS = ['fr_uniq', 'fr_idf', 'fr_miss']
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


_CACHE = {}


def peak_flags(smi, prepped):
    """Per-spectrum boolean arrays of explained peaks (class >= 1) and the observed (e1, e2, frac) means; None if no fragments."""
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
    if fr is None or len(fr[0][0]) == 0:
        return None
    (fm, fc), tot = fr
    flags = []; obs = np.zeros(3)
    for mz, w, sh in prepped:
        b = explain_peaks(fm, fc, mz, sh, CFG['tol_da'], CFG['tol_ppm'], tot, CFG['hmask'])
        ex = b >= 1
        flags.append(ex)
        obs += (w[b == 1].sum(), w[ex].sum(), ex.sum() / max(len(mz), 1))
    return flags, obs / max(len(prepped), 1)


def work(task):
    key, rows, smiles, fids = task
    prepped = FX.prep_spectra(spectra_of(rows), CFG)
    k = max(len(prepped), 1)
    res = np.full((len(smiles), 3 + len(OUT_COLS)), np.nan, dtype=np.float64)
    pf = [peak_flags(s, prepped) for s in smiles]
    for i, x in enumerate(pf):
        res[i, :3] = x[1] if x is not None else 0.0
    for fid in np.unique(fids):
        mem = [i for i in np.flatnonzero(fids == fid) if pf[i] is not None]
        n = len(mem)
        if n < 2:
            continue
        for si, (mz, w, sh) in enumerate(prepped):
            E = np.stack([pf[i][0][si] for i in mem]).astype(np.float64)   # [n, peaks]
            frac = E.mean(0)
            idf = np.log(1.0 / np.maximum(frac, 1.0 / n)) / np.log(n)
            for r, i in enumerate(mem):
                e = E[r]
                u = float((w * e * (1 - frac)).sum()); d = float((w * e * idf).sum()); m_ = float((w * (1 - e) * frac).sum())
                if np.isnan(res[i, 3]):
                    res[i, 3:] = 0.0
                res[i, 3] += u / k; res[i, 4] += d / k; res[i, 5] += m_ / k
    return key, res


def main():
    cols = ['qid', 'cond', 'db_idx', 'smiles', 'formula_id', 'fr_e1', 'fr_e2', 'fr_frac']
    d = pd.concat([pd.read_parquet(f, columns=cols) for f in a.feats.split(',')], ignore_index=True)
    qs = pd.concat([pd.read_parquet(f, columns=['qid', 'rows']) for f in a.queries.split(',')]).drop_duplicates('qid').set_index('qid')
    groups = list(d.groupby(['qid', 'cond'], sort=True))   # sorted by qid: the conditions of a query share the worker cache
    if a.limit:
        groups = groups[:a.limit]
    tasks = [((q, c), np.asarray(qs.loc[q, 'rows']), g.smiles.tolist(), g.formula_id.values) for (q, c), g in groups]
    print('groups', len(tasks), 'rows', sum(len(t[2]) for t in tasks), flush=True)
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
