"""Library-match variants (review plan #13, error analysis 2026-10-25: 35% of class-2 misses are won by a library look-alike isomer
whose spectra match at median 0.76). Isomers share the precursor mass, so a precursor-dominated spectrum matches any isomer's
precursor-dominated reference; lib_max counts that peak. Side table keyed by (qid, cond, db_idx) for cv_ranker --extra, with the
exclusions of run_features.work1 (copy exclusion on, mirror off), for candidates with library spectra left:
  check        lib_max recomputed as pipeline.Library.match must reproduce the stored column
  lib_max_np   max entropy similarity with the precursor region (m/z > precursor - 1.6) removed from query and reference
  lib_same_np  the same over references of the query spectrum's adduct
  lib_hyb      max hybrid entropy (precursor removed; peaks match unshifted or shifted by the precursor difference, so references of
               another adduct can still match their fragments)
  lib_npfrac   share of the query's intensity (sqrt-weighted) left after removing the precursor region (how precursor-dominated)
Usage: python patch_libnp.py --feats a.parquet,... --queries q1.parquet,... --out work/libnp_side.parquet [--workers 12] [--limit N]"""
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
p.add_argument('--limit', type=int, default=0)
a = p.parse_args()
W = 'work'
import featurize as FZ
from featurize import R
from pipeline import prep_peaks
from specsim import entropy_sim, _match_pairs, _weight, _entropy

FZ.load_resources(W, os.environ.get('CASMI_STRUCTDB', f'{W}/structdb2'))
LIB = R['LIB']
DS = pd.read_parquet(f'{W}/train_ds.parquet', columns=['spec_idx', 'adduct_id', 'pos', 'prec_mz', 'lib'])
META_STD = pd.read_parquet(f'{W}/train_meta2.parquet', columns=['inchikey14']).inchikey14.values
DS_MET = pd.read_parquet(f'{W}/train_ds.parquet', columns=['ik14']).ik14.values
BY_MET = pd.Series(np.arange(len(DS_MET))).groupby(DS_MET).indices
MZ = np.load(f'{W}/spec_mz.npy', mmap_mode='r'); IT = np.load(f'{W}/spec_int.npy', mmap_mode='r'); OFF = np.load(f'{W}/spec_off.npy', mmap_mode='r')
PREC_NOISE = np.load(f'{W}/cv_prec_noise.npy') if os.environ.get('CASMI_CV_PREC_NOISE', '1') == '1' else np.zeros(len(DS))
assert os.environ.get('CASMI_COPY_EXCL', '1') == '1' and float(os.environ.get('CASMI_C1_MIRROR_THR', '0')) <= 0, 'v9 tables: copy excl on, mirror off'
LPREC = DS.prec_mz.values.astype(np.float64)
CUT = 1.6
COLS = ['lib_max_np', 'lib_same_np', 'lib_hyb', 'lib_npfrac']


@njit(cache=True)
def hybrid_entropy(mz1, i1, mz2, i2, tol, shift):   # as patch_analog.hybrid_entropy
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


def query_spectra(rows):   # as run_features.query_spectra
    out = []
    for r in rows:
        i = DS.spec_idx.values[r]; s0, e0 = OFF[i], OFF[i + 1]
        prec = DS.prec_mz.values[r] * (1 + PREC_NOISE[r] * 1e-6)
        mz, it = prep_peaks(np.asarray(MZ[s0:e0]), np.asarray(IT[s0:e0]), prec)
        out.append(dict(mz=mz, it=it, prec=prec, pos=int(DS.pos.values[r]), adduct_id=int(DS.adduct_id.values[r])))
    return out


def excl_rows(qid, cond, rows, src_lib):   # as run_features.work1
    truth_std = META_STD[DS.spec_idx.values[rows[0]]]
    excl = LIB.by_ik.get(truth_std, np.zeros(0, int))
    if cond in ('C1', 'C2'):
        excl = np.union1d(excl, BY_MET.get(qid.rsplit('_', 1)[0], np.zeros(0, int)))
    if cond == 'C1':
        excl = excl[DS.lib.values[excl] == src_lib]
    elif cond == 'C1s':
        excl = np.zeros(0, int)
    excl = np.union1d(excl, np.asarray(rows))
    return np.union1d(excl, LIB.copy_rows(rows))


def work(task):
    key, rows, src_lib, db_idx = task
    qid, cond = key
    qs = query_spectra(rows)
    ex = excl_rows(qid, cond, rows, src_lib)
    qnp = []
    frac = []
    for q in qs:
        m = q['mz'] <= q['prec'] - CUT
        qnp.append((q['mz'][m].astype(np.float64), q['it'][m].astype(np.float64)))
        w = np.sqrt(q['it'].astype(np.float64)); frac.append(float(w[m].sum() / max(w.sum(), 1e-12)))
    npfrac = float(np.mean(frac)) if frac else 0.0
    out = np.full((len(db_idx), 1 + len(COLS)), np.nan)
    pos = DS.pos.values; add = DS.adduct_id.values
    for j, di in enumerate(db_idx):
        ik = R['DB'].ik14[int(di)]
        ik = ik.decode() if isinstance(ik, bytes) else str(ik)
        rws = LIB.by_ik.get(ik)
        if rws is None:
            continue
        rws = rws[~np.isin(rws, ex)]
        if len(rws) == 0:
            continue
        best = bnp = bsame = bh = 0.0
        for r in rws:
            rmz, rit = LIB.spec(r)
            if len(rmz) == 0:
                continue
            mr = rmz <= LPREC[r] - CUT
            rmz_np = np.asarray(rmz[mr], np.float64); rit_np = np.asarray(rit[mr], np.float64)
            for q, (qmz_np, qit_np) in zip(qs, qnp):
                if bool(pos[r]) != bool(q['pos']):
                    continue
                s = entropy_sim(q['mz'], q['it'], rmz, rit.astype(np.float32), 0.01)
                best = max(best, s)
                s2 = entropy_sim(qmz_np, qit_np, rmz_np, rit_np, 0.01) if len(qmz_np) and len(rmz_np) else 0.0
                bnp = max(bnp, s2)
                if add[r] == q['adduct_id']:
                    bsame = max(bsame, s2)
                bh = max(bh, hybrid_entropy(qmz_np, qit_np, rmz_np, rit_np, 0.01, q['prec'] - LPREC[r]) if len(qmz_np) and len(rmz_np) else 0.0)
        out[j] = (best, bnp, bsame, bh, npfrac)
    return key, out


def main():
    cols = ['qid', 'cond', 'db_idx', 'lib_max', 'lib_nref']
    d = pd.concat([pd.read_parquet(f, columns=cols) for f in a.feats.split(',')], ignore_index=True)
    qs = pd.concat([pd.read_parquet(f, columns=['qid', 'rows', 'src_lib']) for f in a.queries.split(',')]).drop_duplicates('qid').set_index('qid')
    groups = list(d.groupby(['qid', 'cond'], sort=True))
    if a.limit:
        groups = groups[:a.limit]
    tasks = [((q, c), np.asarray(qs.loc[q, 'rows']), qs.loc[q, 'src_lib'], g.db_idx.values[g.lib_nref.fillna(0).values > 0]) for (q, c), g in groups]
    print('groups', len(tasks), 'candidates with library spectra', sum(len(t[3]) for t in tasks), flush=True)
    res = {}; t0 = time.time()
    with get_context('fork').Pool(a.workers) as pool:
        for k, (key, out) in enumerate(pool.imap(work, tasks, chunksize=4)):
            res[key] = out
            if (k + 1) % 2000 == 0:
                print(f'{k + 1}/{len(tasks)} groups, {time.time() - t0:.0f}s', flush=True)
    parts = []
    for ((q, c), g), t in zip(groups, tasks):
        out = res[(q, c)]
        df = pd.DataFrame({'qid': q, 'cond': c, 'db_idx': t[3]})
        df['chk_lib_max'] = out[:, 0]
        for j, cn in enumerate(COLS):
            df[cn] = out[:, 1 + j]
        parts.append(df)
    side = pd.concat(parts, ignore_index=True)
    ref = d[d.lib_nref.fillna(0) > 0][['qid', 'cond', 'db_idx', 'lib_max']]
    m = side.merge(ref, on=['qid', 'cond', 'db_idx'])
    dev = np.abs(m.chk_lib_max.astype(np.float64) - m.lib_max.astype(np.float64))
    print(f'recomputed vs stored lib_max: rows {len(m)}, max |diff| {np.nanmax(dev):.3g}, rows > 1e-5: {int((dev > 1e-5).sum())}', flush=True)
    full = d[['qid', 'cond', 'db_idx']].merge(side.drop(columns='chk_lib_max'), on=['qid', 'cond', 'db_idx'], how='left')
    # candidates without library spectra keep NaN for the similarity columns (as no library evidence); npfrac is query-level
    full['lib_npfrac'] = full.groupby(['qid', 'cond']).lib_npfrac.transform('max')
    for c in COLS:
        full[c] = full[c].astype(np.float32)
    full.to_parquet(a.out)
    print('wrote', a.out, full.shape, f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
