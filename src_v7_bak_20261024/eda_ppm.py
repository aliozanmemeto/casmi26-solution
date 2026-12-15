import sys; sys.path.insert(0, 'src')
import pandas as pd, numpy as np
from chem_utils import formula_mass, ion_mz, ADDUCTS
df = pd.read_parquet('work/train_meta.parquet', columns=['ingest_lib','molecular_formula','adduct','precursor_mz','precursor_error_ppm','ionization_mode','instrument_type'])
df = df[df.adduct.isin(ADDUCTS.keys())].copy()
fm = {f: formula_mass(f) for f in df.molecular_formula.unique()}
df['M'] = df.molecular_formula.map(fm)
df['calc_mz'] = [ion_mz(m, a) for m, a in zip(df.M, df.adduct)]
df['err_ppm'] = (df.precursor_mz - df.calc_mz) / df.calc_mz * 1e6
df['err_da'] = df.precursor_mz - df.calc_mz
ok = df.err_ppm.abs() < 50
print('fraction |err|<50ppm by lib:'); print(ok.groupby(df.ingest_lib).mean())
d = df[ok]
print(d.groupby(['ingest_lib','ionization_mode']).err_ppm.describe(percentiles=[.05,.25,.5,.75,.95]).round(2))
print('\nmedian err in mDa:'); print((d.groupby(['ingest_lib','ionization_mode']).err_da.median()*1000).round(3))
# compare reported precursor_error_ppm vs signed
e = d[d.ingest_lib=='enveda-180']
print('\nenveda-180 reported vs |signed|: corr', np.corrcoef(e.precursor_error_ppm, e.err_ppm.abs())[0,1])
print(d[d.ingest_lib.isin(['enveda-180','enveda-np-examples'])].groupby(['ingest_lib','adduct']).err_ppm.median().round(2))
