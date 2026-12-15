import pyarrow.parquet as pq, pandas as pd, numpy as np
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30); pd.set_option('display.max_rows', 200)
cols = ['ingest_lib','normalized_smiles','inchikey','inchikey14','molecular_formula','ionization_mode','instrument_type',
        'adduct','adduct_orig','precursor_mz','precursor_error_ppm','num_peaks','base_peak_intensity','collision_energy_orig','collision_energy_orig_units']
t = pq.read_table('data/comp/train.parquet', columns=cols + ['collision_energy_ev'])
df = t.to_pandas()
df['ce_n'] = df.collision_energy_ev.map(lambda x: 0 if x is None else len(x))
df['ce_first'] = df.collision_energy_ev.map(lambda x: np.nan if x is None or len(x)==0 else x[0])
df.drop(columns=['collision_energy_ev']).to_parquet('work/train_meta.parquet')
print(df.shape)
print(df.groupby('ingest_lib').agg(n=('inchikey14','size'), structs=('inchikey14','nunique'), pos=('ionization_mode', lambda s: (s=='positive').mean())).sort_values('n', ascending=False))
print('\nunique structures:', df.inchikey14.nunique(), ' unique smiles:', df.normalized_smiles.nunique(), ' unique full inchikey:', df.inchikey.nunique())
print('\nadduct counts (top 40):'); print(df.adduct.value_counts().head(40))
print('\nionization:', df.ionization_mode.value_counts(dropna=False).to_dict())
print('\ninstrument_type top 30:'); print(df.instrument_type.value_counts(dropna=False).head(30))
print('\nCE units:', df.collision_energy_orig_units.value_counts(dropna=False).to_dict())
print('\nce_n dist:', df.ce_n.value_counts().head(10).to_dict())
print('\nprecursor_error_ppm describe by lib:'); print(df.groupby('ingest_lib').precursor_error_ppm.describe(percentiles=[.01,.05,.5,.95,.99]))
print('\nnum_peaks describe by lib:'); print(df.groupby('ingest_lib').num_peaks.describe(percentiles=[.05,.5,.95]))
