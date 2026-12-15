"""Define structure-level splits (by metric ik14):
H (holdout, never trained on): H_np (all enveda-np-examples structs), H_coc (NP-like from other libs), H_e180 (enveda-180-only)
R (ranker-training queries; excluded from v1 scorer-model training)
T (everything else: model training)."""
import sys; sys.path.insert(0, 'src')
import numpy as np, pandas as pd
from chem_utils import TEST_ADDUCTS
rng = np.random.default_rng(20261023)
meta = pd.read_parquet('work/train_meta2.parquet', columns=['ingest_lib', 'inchikey14', 'ik14_metric', 'adduct', 'n_peaks_clean', 'M_true'])
coc = pd.read_csv('data/external/coconut/coconut_csv-10-2026.csv', usecols=['standard_inchi_key'])
cset = set(coc.standard_inchi_key.str[:14])
ta = meta.adduct.isin(TEST_ADDUCTS) & (meta.n_peaks_clean >= 3)
libs = meta.groupby('ik14_metric').ingest_lib.agg(lambda x: frozenset(x))
in_coc = meta.groupby('ik14_metric').inchikey14.agg(lambda x: any(k in cset for k in x))
has_ta = meta[ta].groupby('ik14_metric').size()
mass = meta.groupby('ik14_metric').M_true.first()
S = pd.DataFrame({'libs': libs, 'in_coc': in_coc, 'n_ta': has_ta}).fillna({'n_ta': 0})
S['mass'] = mass
S['split'] = 'T'
okmass = (S.mass >= 150) & (S.mass <= 1200)
np_set = S.libs.map(lambda x: 'enveda-np-examples' in x)
S.loc[np_set, 'split'] = 'H_np'
nonenv = S.libs.map(lambda x: not (x & {'enveda-180', 'enveda-np-examples'}))
cand_coc = S.index[nonenv & S.in_coc & (S.n_ta >= 1) & okmass & (S.split == 'T')]
pick = rng.choice(cand_coc, 1500, replace=False); S.loc[pick, 'split'] = 'H_coc'
e180only = S.libs.map(lambda x: x == frozenset({'enveda-180'}))
cand_e = S.index[e180only & (S.n_ta >= 1) & okmass & (S.split == 'T')]
pick = rng.choice(cand_e, 500, replace=False); S.loc[pick, 'split'] = 'H_e180'
# ranker-training structures
cand_rn = S.index[nonenv & (S.n_ta >= 1) & okmass & (S.split == 'T')]
w = np.where(S.loc[cand_rn, 'in_coc'], 3.0, 1.0); w = w / w.sum()
pick = rng.choice(cand_rn, 5000, replace=False, p=w); S.loc[pick, 'split'] = 'R_nl'
cand_re = S.index[e180only & (S.n_ta >= 1) & okmass & (S.split == 'T')]
pick = rng.choice(cand_re, 3000, replace=False); S.loc[pick, 'split'] = 'R_e180'
print(S.split.value_counts())
print(S.groupby('split').in_coc.mean())
S[['split', 'in_coc', 'n_ta', 'mass']].to_parquet('work/splits.parquet')
