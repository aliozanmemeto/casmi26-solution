"""Pseudo test set exercising adducts the visible test lacks: molecules built from training spectra of one structure,
each molecule using ONLY spectra of one target adduct ([M-H2O+H]+, [M-2H2O+H]+, [M-H2O-H]-, plus [M+NH4]+, [M+K]+, [M+Cl]- controls).
Same columns as test.parquet; writes test.parquet, sample_submission.csv and truth.csv. Usage: python make_pseudo_test.py OUTDIR N_PER_ADDUCT"""
import sys, os
import numpy as np, pandas as pd
OUT, N = sys.argv[1], int(sys.argv[2])
test_cols = pd.read_parquet('data/comp/test.parquet').columns.tolist()
tr = pd.read_parquet('data/comp/train.parquet')
rng = np.random.default_rng(0)
mols = []
for add in ['[M-H2O+H]+', '[M-2H2O+H]+', '[M-H2O-H]-', '[M+NH4]+', '[M+K]+', '[M+Cl]-']:
    x = tr[tr.adduct == add]
    pref = x[x.instrument_type.astype(str).str.contains('TOF', case=False, na=False)]
    x = pref if pref.normalized_smiles.nunique() >= N else x
    smis = x.normalized_smiles.dropna().unique()
    pick = rng.choice(smis, min(N, len(smis)), replace=False)
    for k, s in enumerate(pick):
        rows = x[x.normalized_smiles == s]
        rows = rows.sample(min(len(rows), int(rng.integers(1, 4))), random_state=k)
        mid = f'p_{add.strip("[]+-").replace("+", "p").replace("-", "m")}_{k:03d}'
        r = rows.copy(); r['molecule_id'] = mid
        mols.append((mid, s, r))
df = pd.concat([m[2] for m in mols], ignore_index=True)
df['spectrum_id'] = [f's_{i:06d}' for i in range(len(df))]
df = df[[c for c in test_cols if c in df.columns]]
missing = [c for c in test_cols if c not in df.columns]
assert not missing, missing
os.makedirs(OUT, exist_ok=True)
df.to_parquet(f'{OUT}/test.parquet')
pd.DataFrame({'molecule_id': [m[0] for m in mols], 'smiles': 'CCO'}).to_csv(f'{OUT}/sample_submission.csv', index=False)
pd.DataFrame({'molecule_id': [m[0] for m in mols], 'smiles': [m[1] for m in mols]}).to_csv(f'{OUT}/truth.csv', index=False)
print('molecules', len(mols), 'spectra', len(df)); print(df.groupby('adduct').molecule_id.nunique().to_string())
print(df.instrument_type.value_counts().head().to_string())
