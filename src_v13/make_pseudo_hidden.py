"""Pseudo-hidden robustness test (2026-10-28; research-workflow completeness item 5): a test.parquet that mimics the HIDDEN test design
(data page: ~400 molecules, ~1,500 spectra, 1-16 per molecule (median 3), monoisotopic mass 157-1,159 Da, ten adducts, all timsTOF,
eV units; peaks above precursor + 2 Da removed; base peak >= 1,000 raw counts) from training spectra of natural-product structures in
the held-out splits (H_np, H_coc, R_nl). Purpose: crash / fallback / runtime / memory check of a package at hidden scale, including
the adducts, heavy molecules and long spectrum lists the visible test lacks. NOT a performance estimate (the spectra are in the
packaged library, so most molecules are trivial library matches).
Spectra per molecule follow the visible test's mix (1: 13.8%, 2: 24.2%, 3-4: 51.2%, 5+: 10.8%, tail up to 16); every one of the ten
adducts gets >= MIN_ADD molecules whose ONLY spectra carry that adduct when the adduct is rare (as make_pseudo_test.py), plus a heavy
stratum (>= 900 Da). Writes OUT/test.parquet, OUT/sample_submission.csv, OUT/truth.csv, OUT/design.txt.
usage: python -I make_pseudo_hidden.py OUT [N_MOL=400] [SEED=0]"""
import sys, os
import numpy as np, pandas as pd, pyarrow.parquet as pq
os.chdir('/home/chi-pc/casmi')
OUT = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 400; SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 0
rng = np.random.default_rng(SEED)
ADDUCTS = ['[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+', '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-']
RARE = ['[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+K]+', '[M-H2O-H]-', '[M+Cl]-']
MIN_ADD = 10
NS_P = np.array([0.138, 0.242, 0.512, 0.108])   # 1 | 2 | 3-4 | 5+ spectra per molecule (visible test)
test_cols = pq.read_schema('data/comp/test.parquet').names
sp = pd.read_parquet('work/splits.parquet')
keys = sorted(set(sp.index[sp.split.isin(['H_np', 'H_coc', 'R_nl'])]))
cols = list(dict.fromkeys(test_cols + ['inchikey14', 'normalized_smiles', 'molecular_formula']))
cols = [c for c in cols if c in pq.read_schema('data/comp/train.parquet').names and c not in ('molecule_id', 'spectrum_id')]
tr = pq.read_table('data/comp/train.parquet', columns=cols, filters=[('inchikey14', 'in', keys)]).to_pandas()
tr = tr[tr.adduct.isin(ADDUCTS)].reset_index(drop=True)
# host cleaning: base peak >= 1,000 raw counts where known; peaks above precursor + 2 Da removed; >= 1 peak left
bpi = tr.base_peak_intensity.values
tr = tr[~(np.isfinite(bpi) & (bpi < 1000))].reset_index(drop=True)
mz = []; it = []
for m, i, p in zip(tr.ms2_mzs.values, tr.ms2_normalized_intensities.values, tr.precursor_mz.values):
    m = np.asarray(m, float); i = np.asarray(i, float); k = m <= p + 2.0
    m, i = m[k], i[k]
    if len(i) and i.max() > 0:
        i = i / i.max()
    mz.append(m); it.append(i)
tr['ms2_mzs'] = mz; tr['ms2_normalized_intensities'] = it
tr = tr[tr.ms2_mzs.map(len) > 0].reset_index(drop=True)
from rdkit.Chem import rdMolDescriptors
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
st = tr.drop_duplicates('inchikey14')[['inchikey14', 'normalized_smiles']].copy()
st['mono'] = [rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(s)) if Chem.MolFromSmiles(s) is not None else np.nan for s in st.normalized_smiles]
st = st[(st.mono >= 157) & (st.mono <= 1159)]
tr = tr[tr.inchikey14.isin(set(st.inchikey14))].reset_index(drop=True)
mono = st.set_index('inchikey14').mono
print('candidate structures', len(st), '| spectra', len(tr), flush=True)


def n_target():
    b = rng.choice(4, p=NS_P)
    return [1, 2, int(rng.integers(3, 5)), int(min(16, 5 + rng.geometric(0.35) - 1))][b]


used = set(); mols = []


def take(ik, rows, n, tag):
    r = rows.copy()
    tof = r.instrument_type.astype(str).str.contains('tof', case=False, na=False)   # prefer TOF spectra
    r = pd.concat([r[tof].sample(frac=1, random_state=int(rng.integers(1 << 30))), r[~tof].sample(frac=1, random_state=int(rng.integers(1 << 30)))])
    r = r.head(n).copy()
    mid = f'h_{len(mols):04d}'
    r['molecule_id'] = mid
    mols.append((mid, ik, r.normalized_smiles.iloc[0], tag, r)); used.add(ik)


# 1) rare adducts: molecules whose only spectra carry that adduct
for add in RARE:
    pool = tr[tr.adduct == add]
    iks = [x for x in pool.inchikey14.unique() if x not in used]
    for ik in rng.permutation(iks)[:MIN_ADD]:
        take(ik, pool[pool.inchikey14 == ik], n_target(), f'only {add}')
# 2) heavy stratum (>= 900 Da)
heavy = [x for x in st.inchikey14[st.mono >= 900] if x not in used]
for ik in rng.permutation(heavy)[:max(10, N // 25)]:
    take(ik, tr[tr.inchikey14 == ik], n_target(), 'heavy')
# 2b) long spectrum lists (12-16 spectra per molecule; the data page's maximum is 16)
cnt = tr.groupby('inchikey14').size()
longs = [x for x in cnt.index[cnt >= 12] if x not in used]
for ik in rng.permutation(longs)[:6]:
    take(ik, tr[tr.inchikey14 == ik], int(rng.integers(12, 17)), 'long')
# 3) the rest: natural mix of adducts / polarities per molecule (H_np over-represented: the test-like panel)
w = sp.reindex(st.inchikey14).split.map({'H_np': 4.0, 'H_coc': 1.0, 'R_nl': 1.0}).fillna(1.0).values
rest = st.inchikey14.values
order = rng.choice(len(rest), size=len(rest), replace=False, p=w / w.sum())
for j in order:
    if len(mols) >= N:
        break
    ik = rest[j]
    if ik in used:
        continue
    n = n_target(); rows = tr[tr.inchikey14 == ik]
    if len(rows) < n:   # keep the spectra-per-molecule mix of the test: only structures with enough spectra
        continue
    take(ik, rows, n, 'mix')
df = pd.concat([m[4] for m in mols], ignore_index=True)
df['spectrum_id'] = [f's_{i:06d}' for i in range(len(df))]
df['instrument_type'] = 'timsTOF'; df['collision_energy_orig_units'] = 'eV'
missing = [c for c in test_cols if c not in df.columns]
assert not missing, missing
os.makedirs(OUT, exist_ok=True)
df[test_cols].to_parquet(f'{OUT}/test.parquet')
pd.DataFrame({'molecule_id': [m[0] for m in mols], 'smiles': 'CCO'}).to_csv(f'{OUT}/sample_submission.csv', index=False)
pd.DataFrame({'molecule_id': [m[0] for m in mols], 'smiles': [m[2] for m in mols], 'ik14': [m[1] for m in mols], 'tag': [m[3] for m in mols],
              'mono': [mono[m[1]] for m in mols], 'split': [sp.split.get(m[1], '?') for m in mols]}).to_csv(f'{OUT}/truth.csv', index=False)
ns = df.groupby('molecule_id').size()
lines = [f'molecules {len(mols)} | spectra {len(df)} | spectra per molecule median {ns.median():.0f}, max {ns.max()} | '
         f'1: {(ns == 1).mean():.3f} 2: {(ns == 2).mean():.3f} 3-4: {ns.between(3, 4).mean():.3f} 5+: {(ns >= 5).mean():.3f}',
         'adducts (spectra): ' + df.adduct.value_counts().to_string().replace('\n', ' | '),
         'polarity (spectra): ' + df.ionization_mode.value_counts().to_string().replace('\n', ' | '),
         'mass: ' + str(np.percentile([mono[m[1]] for m in mols], [0, 50, 95, 100]).round(1)),
         'tags: ' + pd.Series([m[3] for m in mols]).value_counts().to_string().replace('\n', ' | '),
         'stepped-CE spectra: ' + f"{df.collision_energy_ev.map(lambda x: x is not None and len(x) > 1).mean():.3f}"]
open(f'{OUT}/design.txt', 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines))
