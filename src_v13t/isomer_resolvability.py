"""How many close-isomer confusions can MS/MS resolve at all? (2026-10-27; binding-limit study). Training library, [M+H]+ spectra, matched on
instrument and collision-energy bin (10 eV on the CE midpoint; spectra without CE skipped). Pairs of DISTINCT structures with the same molecular
formula (one random spectrum each, same instrument + CE bin) vs replicate pairs (the SAME structure, two spectra from DIFFERENT libraries, same
instrument + CE bin) as the noise floor. Similarity = weighted spectral entropy (specsim.entropy_sim, 0.01 Da, peaks prepared as in the
pipeline, precursor region kept). Reports the replicate distribution and, per Morgan-Tanimoto band of the isomer pair, the share of isomer pairs
at least as similar as the replicate 25th / 50th percentile ("indistinguishable at replicate level"), overall and for COCONUT structures.
Usage: python isomer_resolvability.py [--pairs 4000]"""
import sys, os, argparse, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.chdir('/home/chi-pc/casmi')
import numpy as np, pandas as pd
p = argparse.ArgumentParser(); p.add_argument('--pairs', type=int, default=4000); a = p.parse_args()
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
from fingerprints import _morgan, mol_from_smiles
from pipeline import prep_peaks
from specsim import entropy_sim
V = json.load(open('work/vocab.json')); MH = V['ADDUCT_LIST'].index('[M+H]+')
ds = pd.read_parquet('work/train_ds.parquet', columns=['spec_idx', 'struct_row', 'adduct_id', 'instr_id', 'ce_min', 'ce_max', 'lib', 'ik14', 'prec_mz'])
meta = pd.read_parquet('work/train_meta2.parquet', columns=['molecular_formula', 'normalized_smiles'])
ds['formula'] = meta.molecular_formula.values[ds.spec_idx.values]; ds['smiles'] = meta.normalized_smiles.values[ds.spec_idx.values]
ds = ds[(ds.adduct_id == MH) & ds.ce_min.notna()].copy()
ds['ceb'] = (((ds.ce_min + ds.ce_max.fillna(ds.ce_min)) / 2) // 10).astype(int)
print(f'[M+H]+ spectra with CE: {len(ds)} | structures {ds.ik14.nunique()}', flush=True)
MZ = np.load('work/spec_mz.npy', mmap_mode='r'); IT = np.load('work/spec_int.npy', mmap_mode='r'); OFF = np.load('work/spec_off.npy', mmap_mode='r')


def peaks(i, prec):
    return prep_peaks(np.asarray(MZ[OFF[i]:OFF[i + 1]]), np.asarray(IT[OFF[i]:OFF[i + 1]]), prec)


def sim(r1, r2):
    m1, i1 = peaks(int(r1.spec_idx), float(r1.prec_mz)); m2, i2 = peaks(int(r2.spec_idx), float(r2.prec_mz))
    return entropy_sim(m1.astype(np.float64), i1, m2.astype(np.float64), i2, 0.01) if len(m1) and len(m2) else np.nan


rng = np.random.default_rng(0)
ds = ds.reset_index(drop=True)
# replicate pairs: same structure, two different libraries, same instrument + CE bin (group indices: no per-pair table scans)
nlib = ds.groupby(['instr_id', 'ceb', 'ik14']).lib.nunique()
rkeys = nlib[nlib >= 2].index.tolist()
ridx = ds.groupby(['instr_id', 'ceb', 'ik14']).indices
rep = []
for k in rng.permutation(len(rkeys))[:a.pairs]:
    x = ds.iloc[ridx[rkeys[k]]]
    l1, l2 = rng.choice(x.lib.unique(), 2, replace=False)
    r1 = x[x.lib == l1].iloc[rng.integers(0, (x.lib == l1).sum())]; r2 = x[x.lib == l2].iloc[rng.integers(0, (x.lib == l2).sum())]
    rep.append(sim(r1, r2))
rep = np.array([v for v in rep if v == v])
print(f'replicate pairs {len(rep)}: entropy similarity median {np.median(rep):.3f} | p10 {np.quantile(rep, .1):.3f} | p25 {np.quantile(rep, .25):.3f}', flush=True)
# isomer pairs: distinct structures, same formula, same instrument + CE bin
nst = ds.groupby(['instr_id', 'ceb', 'formula']).ik14.nunique()
fkeys = nst[nst >= 2].index.tolist()
fidx = ds.groupby(['instr_id', 'ceb', 'formula']).indices
iso = []
for k in rng.permutation(len(fkeys)):
    x = ds.iloc[fidx[fkeys[k]]]
    s1, s2 = rng.choice(x.ik14.unique(), 2, replace=False)
    x1, x2 = x[x.ik14 == s1], x[x.ik14 == s2]
    r1 = x1.iloc[rng.integers(0, len(x1))]; r2 = x2.iloc[rng.integers(0, len(x2))]
    m1, m2 = mol_from_smiles(r1.smiles), mol_from_smiles(r2.smiles)
    if m1 is None or m2 is None:
        continue
    f1 = _morgan.GetFingerprintAsNumPy(m1).astype(bool); f2 = _morgan.GetFingerprintAsNumPy(m2).astype(bool)
    iso.append((sim(r1, r2), (f1 & f2).sum() / max((f1 | f2).sum(), 1), s1, s2, r1.lib, r2.lib))
    if len(iso) >= a.pairs:
        break
I = pd.DataFrame(iso, columns=['sim', 'tan', 's1', 's2', 'lib1', 'lib2']).dropna()
p25, p50 = np.quantile(rep, .25), np.quantile(rep, .5)
I['band'] = pd.cut(I.tan, [0, 0.3, 0.5, 0.7, 0.85, 1.01], labels=['<0.3', '0.3-0.5', '0.5-0.7', '0.7-0.85', '>=0.85'])
out = I.groupby('band', observed=True).agg(n=('sim', 'size'), sim_median=('sim', 'median'),
                                          ge_rep_p25=('sim', lambda s: float((s >= p25).mean())), ge_rep_p50=('sim', lambda s: float((s >= p50).mean())))
print('isomer pairs by Morgan-Tanimoto band (share at least as similar as replicate p25 / p50 = indistinguishable at replicate level):')
print(out.round(3).to_string(), flush=True)
I.to_parquet('work/isomer_resolvability.parquet')
