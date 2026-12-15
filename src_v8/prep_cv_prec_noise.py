"""Realistic precursor errors for CV queries. Several libraries store theoretical precursor m/z (pluskal_ms2, msdial, drug_plus for
83-92% of spectra; massbank, mona, spectraverse for 52-69%), so their simulated queries put the truth at ~0 ppm, a signal real
timsTOF measurements never give (test spectra err like enveda: median +0.5, sd ~1.0 ppm). For spectra of those libraries with
|error| < 0.15 ppm, draw an error from the empirical Enveda (enveda-180 + enveda-np-examples) error distribution of the same polarity.
Output: work/cv_prec_noise.npy (ppm to add, aligned with work/train_ds.parquet rows; 0 for measured spectra). Fixed seed."""
import numpy as np, pandas as pd
W = 'work'
THEO_LIBS = {'pluskal_ms2', 'msdial', 'drug_plus', 'massbank', 'mona', 'spectraverse'}
m = pd.read_parquet(f'{W}/train_meta2.parquet', columns=['err_ppm_corr'])
ds = pd.read_parquet(f'{W}/train_ds.parquet', columns=['spec_idx', 'lib', 'pos'])
e = m.err_ppm_corr.values[ds.spec_idx.values]
theo = ds.lib.isin(THEO_LIBS).values & (np.abs(e) < 0.15)
noise = np.zeros(len(ds))
rng = np.random.default_rng(0)
for p in (0, 1):
    pool = e[ds.lib.isin(['enveda-180', 'enveda-np-examples']).values & (ds.pos.values == p) & (np.abs(e) < 20)]
    sel = np.flatnonzero(theo & (ds.pos.values == p))
    noise[sel] = rng.choice(pool, len(sel)) - e[sel]   # replace the ~0 theoretical error by a realistic measured one
np.save(f'{W}/cv_prec_noise.npy', noise)
print('theoretical-mass spectra perturbed', int(theo.sum()), 'of', len(ds), '| by library:', ds[theo].lib.value_counts().to_dict())
print('resulting error of perturbed spectra: median', round(float(np.median(e[theo] + noise[theo])), 3), 'sd', round(float(np.std(e[theo] + noise[theo])), 3))
