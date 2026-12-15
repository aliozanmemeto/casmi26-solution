import sys; sys.path.insert(0, 'src')
import numpy as np, pandas as pd
from chem_utils import ELECTRON, ADDUCTS, neutral_mass, formula_mass
m = pd.read_parquet('work/train_meta.parquet')
st = pd.read_parquet('work/train_structures.parquet')[['normalized_smiles', 'ik14_metric']]
m = m.merge(st, on='normalized_smiles', how='left')
assert m.ik14_metric.notna().all()
enveda_pos = m.ingest_lib.isin(['enveda-180', 'enveda-np-examples']) & (m.ionization_mode == 'positive')
m['prec_mz'] = m.precursor_mz - np.where(enveda_pos, ELECTRON, 0.0)
known = m.adduct.isin(ADDUCTS.keys())
m['neutral_mass_obs'] = np.nan
m.loc[known, 'neutral_mass_obs'] = [neutral_mass(p, a) for p, a in zip(m.prec_mz[known], m.adduct[known])]
fm = {f: formula_mass(f) for f in m.molecular_formula.unique()}
m['M_true'] = m.molecular_formula.map(fm)
m['err_ppm_corr'] = (m.neutral_mass_obs - m.M_true) / m.M_true * 1e6
m['n_peaks_clean'] = np.diff(np.load('work/spec_off.npy'))
m['spec_idx'] = np.arange(len(m))
m.to_parquet('work/train_meta2.parquet')
e = m[m.ingest_lib.isin(['enveda-180', 'enveda-np-examples']) & known]
print(e.groupby(['ingest_lib', 'ionization_mode']).err_ppm_corr.describe(percentiles=[.01, .05, .5, .95, .99]).round(2))
print('abs err ppm quantiles (enveda, test adducts):', np.nanpercentile(e.err_ppm_corr.abs(), [50, 90, 95, 99, 99.9]))
