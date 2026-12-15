"""Analog re-scoring (review plan #9). The binned analog search (featurize.stage1) has no m/z tolerance, no one-to-one peak matching,
only a binned neutral-loss stand-in, and its top-50 library SPECTRA hold ~21 distinct structures (replicates). Side table keyed by
(qid, cond, db_idx) for cv_ranker --extra, with the exclusions of run_features.work1 (copy exclusion on, mirror exclusion off):
  check  the current search recomputed (top-50 spectra by binned similarity) must reproduce the stored an_* columns
  an2_*  pool = top-1000 library spectra of the binned search (same exclusions and polarity mask), re-scored by a tolerance-based
         hybrid entropy similarity (0.01 Da; a peak may match unshifted or shifted by the precursor difference; one-to-one greedy) on
         spectra without the precursor region (m/z > precursor - 1.6) on both sides (library: 100 most intense peaks >= 0.002), max over
         the query spectra of the same polarity; best spectrum per structure, top-50 structures; candidate propagation T * sim^3 and
         the other an_* forms, with DATABASE-drawing Morgan fingerprints of the analog structures (train_struct_fp_db_packed.npy)
  an2l_* the same analogs with LABEL-drawing fingerprints (as the stored an_*), to measure the drawing fix separately
  an2x_* max / wmean / tmax10 of an2 with each candidate's OWN structure left out (analogs with Tanimoto >= 0.999 to the candidate):
         a library candidate finds its own spectra among the analogs, so an2 partly repeats lib_max; an2x is neighbourhood support only
         (error analysis 2026-10-25: 35% of class-2 misses are won by a library look-alike isomer)
--lists_out saves each group's analog list (structure rows, similarities) for later variants without re-scoring.
Spectra as run_features.query_spectra (CV precursor noise). Run in the feature environment (featurize resources).
Usage: python patch_analog.py --feats a.parquet,... --queries q1.parquet,... --out work/analog2_side.parquet [--workers 12] [--limit N]"""
import sys, os, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from numba import njit
from multiprocessing import get_context

p = argparse.ArgumentParser()
p.add_argument('--feats', required=True)
p.add_argument('--queries', required=True)
p.add_argument('--out', required=True)
p.add_argument('--workers', type=int, default=12)
p.add_argument('--limit', type=int, default=0, help='first N (qid, cond) groups only (tests)')
p.add_argument('--pool', type=int, default=1000)
p.add_argument('--n_analog', type=int, default=50)
p.add_argument('--lists_out', default='', help='parquet of the per-group hybrid analog lists (struct rows, sims)')
a = p.parse_args()
W = 'work'
import featurize as FZ
from featurize import R
from pipeline import prep_peaks
from specsim import _match_pairs, _weight, _entropy
from fingerprints import mol_from_smiles, _morgan

FZ.load_resources(W, os.environ.get('CASMI_STRUCTDB', f'{W}/structdb2'))
DS = pd.read_parquet(f'{W}/train_ds.parquet', columns=['spec_idx', 'adduct_id', 'pos', 'prec_mz', 'lib'])
META_STD = pd.read_parquet(f'{W}/train_meta2.parquet', columns=['inchikey14']).inchikey14.values
DS_MET = pd.read_parquet(f'{W}/train_ds.parquet', columns=['ik14']).ik14.values
BY_MET = pd.Series(np.arange(len(DS_MET))).groupby(DS_MET).indices
MZ = np.load(f'{W}/spec_mz.npy', mmap_mode='r'); IT = np.load(f'{W}/spec_int.npy', mmap_mode='r'); OFF = np.load(f'{W}/spec_off.npy', mmap_mode='r')
PREC_NOISE = np.load(f'{W}/cv_prec_noise.npy') if os.environ.get('CASMI_CV_PREC_NOISE', '1') == '1' else np.zeros(len(DS))
assert os.environ.get('CASMI_COPY_EXCL', '1') == '1' and float(os.environ.get('CASMI_C1_MIRROR_THR', '0')) <= 0, 'v9 tables: copy excl on, mirror off'
FPD = np.unpackbits(np.load(f'{W}/train_struct_fp_db_packed.npy')[:, :512], axis=1).astype(bool)   # database drawings
assert FPD.shape == R['FPM'].shape
AN_COLS = ['an_max', 'an_wmean', 'an_top1', 'an_sim1', 'an_tmax10']
PREC_CUT = 1.6
TOL = 0.01


@njit(cache=True)
def lib_peaks_all(mz, it, off, spec_idx, prec, cut, thr, kmax):
    """Library spectra for the hybrid re-score: peaks >= thr below precursor - cut, the kmax most intense (stable), sorted by m/z."""
    n = len(spec_idx)
    cnt = np.zeros(n + 1, np.int64)
    for r in range(n):
        i = spec_idx[r]; a = off[i]; b = off[i + 1]; c = 0
        for k in range(a, b):
            if it[k] >= thr and mz[k] <= prec[r] - cut:
                c += 1
        cnt[r + 1] = min(c, kmax)
    loff = np.cumsum(cnt)
    lmz = np.empty(loff[-1], np.float64); lit = np.empty(loff[-1], np.float64)
    for r in range(n):
        i = spec_idx[r]; a = off[i]; b = off[i + 1]
        idx = []
        for k in range(a, b):
            if it[k] >= thr and mz[k] <= prec[r] - cut:
                idx.append(k)
        if len(idx) == 0:
            continue
        ix = np.array(idx)
        if len(ix) > kmax:
            o = np.argsort(-it[ix], kind='mergesort')[:kmax]
            ix = np.sort(ix[o])
        s = loff[r]
        for j in range(len(ix)):
            lmz[s + j] = mz[ix[j]]; lit[s + j] = it[ix[j]]
    return lmz, lit, loff


@njit(cache=True)
def hybrid_entropy(mz1, i1, mz2, i2, tol, shift):
    """Weighted spectral entropy similarity where a peak pair matches unshifted or with mz2 shifted by `shift` (precursor
    difference), one-to-one greedy by weight product (hybrid search, as in analog / modified-cosine searches)."""
    if len(mz1) == 0 or len(mz2) == 0:
        return 0.0
    p = _weight(i1.astype(np.float64)); q = _weight(i2.astype(np.float64))
    ii, jj = _match_pairs(mz1, mz2, tol)
    if shift != 0.0:
        ii2, jj2 = _match_pairs(mz1, mz2 + shift, tol)
        for k in range(len(ii2)):
            ii.append(ii2[k]); jj.append(jj2[k])
    m = len(ii)
    if m == 0:
        return 0.0
    prod = np.empty(m)
    for k in range(m):
        prod[k] = p[ii[k]] * q[jj[k]]
    order = np.argsort(-prod, kind='mergesort')
    used1 = np.zeros(len(mz1), dtype=np.bool_); used2 = np.zeros(len(mz2), dtype=np.bool_)
    merged = []
    for k in order:
        x = ii[k]; y = jj[k]
        if not used1[x] and not used2[y]:
            used1[x] = True; used2[y] = True
            merged.append(p[x] / 2.0 + q[y] / 2.0)
    for x in range(len(p)):
        if not used1[x]:
            merged.append(p[x] / 2.0)
    for y in range(len(q)):
        if not used2[y]:
            merged.append(q[y] / 2.0)
    return 1.0 - (2.0 * _entropy(np.array(merged)) - _entropy(p) - _entropy(q)) / np.log(4.0)


t0 = time.time()
LPREC = DS.prec_mz.values.astype(np.float64)
LMZ, LIT, LOFF = lib_peaks_all(np.asarray(MZ, np.float64), np.asarray(IT, np.float64), np.asarray(OFF, np.int64),
                               DS.spec_idx.values.astype(np.int64), LPREC, PREC_CUT, 0.002, 100)
print(f'library peaks prepared: {len(LOFF) - 1} spectra, {len(LMZ)} peaks, {time.time() - t0:.0f}s', flush=True)


def query_spectra(rows):   # as run_features.query_spectra (only the fields the analog search reads)
    out = []
    for r in rows:
        i = DS.spec_idx.values[r]; s0, e0 = OFF[i], OFF[i + 1]
        prec = DS.prec_mz.values[r] * (1 + PREC_NOISE[r] * 1e-6)
        mz, it = prep_peaks(np.asarray(MZ[s0:e0]), np.asarray(IT[s0:e0]), prec)
        out.append(dict(mz=mz, it=it, prec=prec, pos=int(DS.pos.values[r])))
    return out


def excl_rows(qid, cond, rows, src_lib):   # as run_features.work1
    truth_std = META_STD[DS.spec_idx.values[rows[0]]]
    excl = R['LIB'].by_ik.get(truth_std, np.zeros(0, int))
    if cond in ('C1', 'C2'):
        excl = np.union1d(excl, BY_MET.get(qid.rsplit('_', 1)[0], np.zeros(0, int)))
    if cond == 'C1':
        excl = excl[DS.lib.values[excl] == src_lib]
    elif cond == 'C1s':
        excl = np.zeros(0, int)
    excl = np.union1d(excl, np.asarray(rows))
    return np.union1d(excl, R['LIB'].copy_rows(rows))


def an_feats(cfp, A, sim):
    """featurize.score_shortlist analog forms: max_j T*sim^3, weighted mean, top-1 T*sim, top-1 sim, max_{j<10} T."""
    T = FZ.tanimoto_rows(cfp, A)
    w3 = sim ** 3
    return np.stack([(T * w3[None, :]).max(1), (T * w3[None, :]).sum(1) / (w3.sum() + 1e-9), T[:, 0] * sim[0], np.full(len(T), sim[0]),
                     T[:, :10].max(1)], 1).astype(np.float32)


def an_feats_x(cfp, A, sim):
    """an2x: max_j T*sim^3, weighted mean and max_{j<10} T with the candidate's own structure (T >= 0.999) left out."""
    T = FZ.tanimoto_rows(cfp, A)
    T = np.where(T >= 0.999, 0.0, T)
    w3 = sim ** 3
    return np.stack([(T * w3[None, :]).max(1), (T * w3[None, :]).sum(1) / (w3.sum() + 1e-9), T[:, :10].max(1)], 1).astype(np.float32)


X_COLS = ['an2x_max', 'an2x_wmean', 'an2x_tmax10']


def work(task):
    key, rows, src_lib, smiles = task
    qid, cond = key
    spectra = query_spectra(rows)
    ex = excl_rows(qid, cond, rows, src_lib)
    S = FZ.binned_sim(spectra)
    for k, s in enumerate(spectra):
        S[k, R['LIB_POS'] != bool(s['pos'])] = 0
    S = S.max(0)
    if len(ex):
        S[ex] = 0
    cfp = np.stack([_morgan.GetFingerprintAsNumPy(m).astype(bool) if (m := mol_from_smiles(x)) is not None else np.zeros(4096, bool)
                    for x in smiles])
    top = FZ._topk_det(S, a.n_analog)
    chk = an_feats(cfp, R['FPM'][R['STRUCT_ROW'][top]], S[top].astype(np.float32))
    # hybrid re-score of the binned pool
    pool = FZ._topk_det(S, a.pool); pool = pool[S[pool] > 0]
    qs = []
    for s in spectra:
        m = s['mz'] <= s['prec'] - PREC_CUT
        qs.append((np.asarray(s['mz'], np.float64)[m], np.asarray(s['it'], np.float64)[m], float(s['prec']), bool(s['pos'])))
    h = np.zeros(len(pool))
    for j, r in enumerate(pool):
        lm = LMZ[LOFF[r]:LOFF[r + 1]]; li = LIT[LOFF[r]:LOFF[r + 1]]
        best = 0.0
        for qmz, qit, qprec, qpos in qs:
            if qpos != R['LIB_POS'][r]:
                continue
            best = max(best, hybrid_entropy(qmz, qit, lm, li, TOL, qprec - LPREC[r]))
        h[j] = best
    o = np.lexsort((pool, -h))
    seen = set(); rr = []; ss = []
    for j in o:
        st = R['STRUCT_ROW'][pool[j]]
        if st in seen:
            continue
        seen.add(st); rr.append(st); ss.append(h[j])
        if len(rr) == a.n_analog:
            break
    if not rr:   # nothing similar at all
        f2 = np.zeros((len(smiles), len(AN_COLS)), np.float32); f2l = f2.copy(); f2x = np.zeros((len(smiles), len(X_COLS)), np.float32)
        rr = np.zeros(0, np.int64); ss = np.zeros(0, np.float32)
    else:
        rr = np.asarray(rr); ss = np.asarray(ss, np.float32)
        f2 = an_feats(cfp, FPD[rr], ss); f2l = an_feats(cfp, R['FPM'][rr], ss); f2x = an_feats_x(cfp, FPD[rr], ss)
    return key, chk, f2, f2l, f2x, len(set(R['STRUCT_ROW'][top])), rr, ss


def main():
    cols = ['qid', 'cond', 'db_idx', 'smiles'] + AN_COLS
    d = pd.concat([pd.read_parquet(f, columns=cols) for f in a.feats.split(',')], ignore_index=True)
    qs = pd.concat([pd.read_parquet(f, columns=['qid', 'rows', 'src_lib']) for f in a.queries.split(',')]).drop_duplicates('qid').set_index('qid')
    groups = list(d.groupby(['qid', 'cond'], sort=True))
    if a.limit:
        groups = groups[:a.limit]
    tasks = [((q, c), np.asarray(qs.loc[q, 'rows']), qs.loc[q, 'src_lib'], g.smiles.tolist()) for (q, c), g in groups]
    print('groups', len(tasks), 'rows', sum(len(t[3]) for t in tasks), flush=True)
    out = {}; t1 = time.time(); nst = []; lists = {}
    with get_context('fork').Pool(a.workers) as pool:
        for k, (key, chk, f2, f2l, f2x, n_st, rr, ss) in enumerate(pool.imap(work, tasks, chunksize=4)):
            out[key] = (chk, f2, f2l, f2x); nst.append(n_st); lists[key] = (rr, ss)
            if (k + 1) % 1000 == 0:
                print(f'{k + 1}/{len(tasks)} groups, {time.time() - t1:.0f}s', flush=True)
    parts = []
    for (q, c), g in groups:
        chk, f2, f2l, f2x = out[(q, c)]
        df = g[['qid', 'cond', 'db_idx'] + AN_COLS].copy()
        for j, cn in enumerate(AN_COLS):
            df['chk_' + cn] = chk[:, j]; df[cn.replace('an_', 'an2_')] = f2[:, j]; df[cn.replace('an_', 'an2l_')] = f2l[:, j]
        for j, cn in enumerate(X_COLS):
            df[cn] = f2x[:, j]
        parts.append(df)
    side = pd.concat(parts, ignore_index=True)
    for cn in AN_COLS:
        dev = np.abs(side['chk_' + cn].values.astype(np.float64) - side[cn].values.astype(np.float64))
        print(f'recomputed vs stored {cn}: max |diff| {dev.max():.3g}, rows > 1e-5: {int((dev > 1e-5).sum())}', flush=True)
    print('distinct structures among the current top-50 analog spectra: mean', round(float(np.mean(nst)), 1), flush=True)
    keep = ['qid', 'cond', 'db_idx'] + [c.replace('an_', 'an2_') for c in AN_COLS] + [c.replace('an_', 'an2l_') for c in AN_COLS] + X_COLS
    side[keep].to_parquet(a.out)
    if a.lists_out:
        pd.DataFrame([(q, c, rr.astype(np.int64), ss.astype(np.float32)) for (q, c), (rr, ss) in lists.items()],
                     columns=['qid', 'cond', 'analog_struct_rows', 'analog_sims']).to_parquet(a.lists_out)
        print('wrote analog lists', a.lists_out, len(lists))
    print('wrote', a.out, len(side), f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
