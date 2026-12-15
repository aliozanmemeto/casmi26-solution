"""Fragmentation-feature variants (tuning block F1): fr_e1 / fr_e2 / fr_frac of every shortlist row of the given stage-A tables under
the 2x2x2 factorial H-shift rule (uniform +-2 | parity: 1-cut h in {-1,0,+1}, 2-cut h in {-2,0}) x peak threshold (0.01 | 0.002) x
m/z weighting (0 | 0.5), fragments enumerated once per SMILES. Side table keyed by (qid, cond, db_idx) with columns
fr_e1__<cell>, fr_e2__<cell>, fr_frac__<cell>. The default cell (u2_t0.01_m0) must reproduce the stored columns (checked at the end).
Spectra as run_features.query_spectra (CV precursor noise) -> prep_peaks.
Usage: python patch_frag.py --feats a.parquet,b.parquet --queries q1.parquet,... --out work/frag_side.parquet [--workers 12]"""
import sys, os, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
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
CELLS = {}
for h in ('u2', 'par'):
    for thr in (0.01, 0.002):
        for mzp in (0.0, 0.5):
            c = dict(FX.DEFAULT, thr=thr, mzpow=mzp)
            if h == 'par':
                c['hmask'] = FX.hmask(c1=(-1, 0, 1), c2=(-2, 0))
            CELLS[f'{h}_t{thr}_m{mzp:g}'] = c
DS = pd.read_parquet(f'{W}/train_ds.parquet', columns=['spec_idx', 'adduct_id', 'prec_mz'])
ADD = __import__('json').load(open(f'{W}/vocab.json'))['ADDUCT_LIST']
MZ = np.load(f'{W}/spec_mz.npy', mmap_mode='r'); IT = np.load(f'{W}/spec_int.npy', mmap_mode='r'); OFF = np.load(f'{W}/spec_off.npy', mmap_mode='r')
PREC_NOISE = np.load(f'{W}/cv_prec_noise.npy') if os.environ.get('CASMI_CV_PREC_NOISE', '1') == '1' else np.zeros(len(DS))


def spectra_of(rows):   # as run_features.query_spectra, keeping what the fragment scorer reads
    out = []
    for r in rows:
        i = DS.spec_idx.values[r]; s, e = OFF[i], OFF[i + 1]
        prec = DS.prec_mz.values[r] * (1 + PREC_NOISE[r] * 1e-6)
        mz, it = prep_peaks(np.asarray(MZ[s:e]), np.asarray(IT[s:e]), prec)
        out.append((mz, it, ADD[DS.adduct_id.values[r]]))
    return out


_CACHE = {}


def work(task):
    key, rows, smiles = task
    spectra = spectra_of(rows)
    prepped = {n: FX.prep_spectra(spectra, c) for n, c in CELLS.items()}
    res = np.zeros((len(smiles), len(CELLS), 3), dtype=np.float32)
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
        if fr is None:
            continue
        for j, (n, c) in enumerate(CELLS.items()):
            res[i, j] = FX.score(fr[0], fr[1], prepped[n], c)
    return key, res


def main():
    cols = ['qid', 'cond', 'db_idx', 'smiles', 'fr_e1', 'fr_e2', 'fr_frac']
    d = pd.concat([pd.read_parquet(f, columns=cols) for f in a.feats.split(',')], ignore_index=True)
    qs = pd.concat([pd.read_parquet(f, columns=['qid', 'rows']) for f in a.queries.split(',')]).drop_duplicates('qid').set_index('qid')
    groups = list(d.groupby(['qid', 'cond'], sort=True))   # sorted by qid: the conditions of a query share the worker cache
    if a.limit:
        groups = groups[:a.limit]
    tasks = [((q, c), np.asarray(qs.loc[q, 'rows']), g.smiles.tolist()) for (q, c), g in groups]
    print('groups', len(tasks), 'rows', sum(len(t[2]) for t in tasks), 'cells', list(CELLS), flush=True)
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
        for j, n in enumerate(CELLS):
            df[f'fr_e1__{n}'] = res[:, j, 0]; df[f'fr_e2__{n}'] = res[:, j, 1]; df[f'fr_frac__{n}'] = res[:, j, 2]
        parts.append(df)
    side = pd.concat(parts, ignore_index=True)
    for c in ['fr_e1', 'fr_e2', 'fr_frac']:   # the default cell must reproduce the stored feature
        dev = np.abs(side[f'{c}__u2_t0.01_m0'].values.astype(np.float64) - side[c].values.astype(np.float64))
        print(f'default cell vs stored {c}: max |diff| {dev.max():.3g}, rows > 1e-6: {int((dev > 1e-6).sum())}', flush=True)
    side.drop(columns=['fr_e1', 'fr_e2', 'fr_frac']).to_parquet(a.out)
    print('wrote', a.out, side.shape, f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
