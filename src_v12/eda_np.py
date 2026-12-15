import pandas as pd, numpy as np
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30); pd.set_option('display.max_rows', 200)
df = pd.read_parquet('work/train_meta.parquet')
np_ = df[df.ingest_lib=='enveda-np-examples']
print('np-examples spectra', len(np_), 'structures', np_.inchikey14.nunique())
print(np_.adduct.value_counts())
print(np_.collision_energy_orig.value_counts().head(20))
print('spectra per molecule:', np_.groupby('inchikey14').size().describe())
print('per molecule adduct count:', np_.groupby('inchikey14').adduct.nunique().value_counts().to_dict())
# overlap with other libs
others = df[df.ingest_lib!='enveda-np-examples']
lib_by_ik = others.groupby('inchikey14').ingest_lib.agg(lambda s: tuple(sorted(set(s))))
ov = np_.inchikey14.drop_duplicates().map(lambda k: lib_by_ik.get(k, ()))
print('np structures also in other libs:', (ov.map(len)>0).mean())
from collections import Counter
c = Counter(l for t in ov for l in t); print(c)
print('np struct in enveda-180:', ov.map(lambda t: 'enveda-180' in t).mean())
print(np_[['precursor_error_ppm','ionization_mode']].groupby('ionization_mode').describe())
# enveda-180 adducts / CE
e = df[df.ingest_lib=='enveda-180']
print(e.adduct.value_counts().head(15)); print(e.collision_energy_orig.value_counts().head(15))
print('enveda180 spectra per structure', e.groupby('inchikey14').size().describe())
# instrument for np
print(np_.instrument_type.value_counts(dropna=False))
print(np_.base_peak_intensity.describe())
print(e.base_peak_intensity.describe())
