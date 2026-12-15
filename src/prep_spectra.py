"""Flatten train spectra into compact numpy arrays (peaks above a relative floor, top-N by intensity).
Also apply the electron-mass correction (-0.000548 Da) to positive-mode Enveda timsTOF spectra
(enveda-180, enveda-np-examples) so they match the hidden test convention."""
import sys; sys.path.insert(0, 'src')
import numpy as np, pandas as pd, pyarrow.parquet as pq, time
from chem_utils import ELECTRON

FLOOR = 0.001   # relative intensity floor (0.1%)
TOPN = 300
ENVEDA_LIBS = {'enveda-180', 'enveda-np-examples'}

def process(mzs, ints, prec, shift):
    mzs = np.asarray(mzs, dtype=np.float64); ints = np.asarray(ints, dtype=np.float64)
    if len(mzs) == 0:
        return mzs, ints.astype(np.float32)
    mzs = mzs - shift
    m = (ints >= FLOOR * ints.max()) & (mzs <= prec + 2.0) & (mzs > 0)
    mzs, ints = mzs[m], ints[m]
    if len(mzs) > TOPN:
        idx = np.argsort(-ints, kind='stable')[:TOPN]
        mzs, ints = mzs[idx], ints[idx]
    o = np.argsort(mzs, kind='stable')
    ints = ints[o]
    if len(ints):
        ints = ints / ints.max()
    return mzs[o], ints.astype(np.float32)

if __name__ == '__main__':
    pf = pq.ParquetFile('data/comp/train.parquet')
    all_mz, all_int, offs, meta = [], [], [0], []
    t0 = time.time()
    for rg in range(pf.metadata.num_row_groups):
        tb = pf.read_row_group(rg, columns=['ingest_lib', 'ionization_mode', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']).to_pandas()
        for lib, mode, prec, mz, it in zip(tb.ingest_lib, tb.ionization_mode, tb.precursor_mz, tb.ms2_mzs, tb.ms2_normalized_intensities):
            shift = ELECTRON if (lib in ENVEDA_LIBS and mode == 'positive') else 0.0
            a, b = process(mz, it, prec - shift, shift)
            all_mz.append(a); all_int.append(b); offs.append(offs[-1] + len(a))
        print(rg, len(offs) - 1, f'{time.time()-t0:.0f}s', flush=True)
    mz = np.concatenate(all_mz); it = np.concatenate(all_int); offs = np.asarray(offs, dtype=np.int64)
    np.save('work/spec_mz.npy', mz); np.save('work/spec_int.npy', it); np.save('work/spec_off.npy', offs)
    print('total peaks', len(mz), 'spectra', len(offs) - 1)
    n = np.diff(offs); print('peaks/spectrum percentiles', np.percentile(n, [5, 25, 50, 75, 95, 99]))
