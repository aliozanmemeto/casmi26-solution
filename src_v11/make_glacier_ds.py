"""Convert a subset of CASMI26 train spectra into ms-pred dataset format for GLACIER fine-tuning.
Output: ext/ms-pred/data/spec_datasets/<name>/{labels.tsv, spec_files.hdf5, splits/split.tsv}"""
import sys, os, json, argparse
sys.path.insert(0, 'src')
import numpy as np, pandas as pd, h5py
p = argparse.ArgumentParser()
p.add_argument('--name', default='casmi_ft')
p.add_argument('--n_env', type=int, default=200000)
p.add_argument('--n_other', type=int, default=220000)
p.add_argument('--limit', type=int, default=0)
p.add_argument('--include_holdout', action='store_true')
a = p.parse_args()
rng = np.random.default_rng(7)
AL = json.load(open('work/vocab.json'))['ADDUCT_LIST']; INS = json.load(open('work/vocab.json'))['INSTR']
TA = ['[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+', '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-']
MSP_ION = {'[M+CH2O2-H]-': '[M+CHO2]-', '[M-2H2O+H]+': '[M-H4O2+H]+'}
MSP_INS = {'timsTOF': 'QTOF', 'qtof': 'QTOF', 'orbitrap': 'Orbitrap', 'trap': 'IT-FT', 'qqq': 'Unknown', 'other': 'Unknown'}
ds = pd.read_parquet('work/train_ds.parquet', columns=['spec_idx', 'struct_row', 'adduct_id', 'instr_id', 'ce_min', 'ce_n', 'prec_mz', 'lib', 'split'])
ds['row'] = np.arange(len(ds))
ds['add'] = [AL[i] for i in ds.adduct_id]; ds['ins'] = [INS[i] for i in ds.instr_id]
ok_split = ds.split.isin(['T'] + (['R_nl', 'R_e180', 'H_np', 'H_coc', 'H_e180'] if a.include_holdout else []))
d = ds[ok_split & ds['add'].isin(TA) & (ds.ce_n == 1) & (ds.ce_min > 0)]
env = d[d.lib == 'enveda-180']; oth = d[d.lib != 'enveda-180']
def take(df, n):
    # keep all spectra of rare adducts, sample the rest uniformly
    cnt = df['add'].value_counts()
    rare = df[df['add'].map(cnt) < 30000]
    common = df[df['add'].map(cnt) >= 30000]
    k = max(0, n - len(rare))
    common = common.sample(min(k, len(common)), random_state=1)
    return pd.concat([rare, common])
sel = pd.concat([take(env, a.n_env), take(oth, a.n_other)])
if a.limit:
    sel = sel.sample(a.limit, random_state=0)
rep = pd.read_parquet('work/train_struct_rep.parquet')
MZ = np.load('work/spec_mz.npy', mmap_mode='r'); IT = np.load('work/spec_int.npy', mmap_mode='r'); OFF = np.load('work/spec_off.npy')
out = f'ext/ms-pred/data/spec_datasets/{a.name}'
os.makedirs(f'{out}/splits', exist_ok=True)
labels = []
with h5py.File(f'{out}/spec_files.hdf5', 'w') as h5:
    for r in sel.itertuples(index=False):
        name = f'c{r.row}'
        smi = rep.normalized_smiles.values[r.struct_row]; form = rep.molecular_formula.values[r.struct_row]
        ion = MSP_ION.get(r.add, r.add); ins = MSP_INS[r.ins]
        ce = f'{float(r.ce_min):.0f}'
        i0, i1 = OFF[r.spec_idx], OFF[r.spec_idx + 1]
        mz, it = np.asarray(MZ[i0:i1]), np.asarray(IT[i0:i1])
        lines = [f'>compound {name}', f'>parentmass {r.prec_mz:.5f}', f'>ionization {ion}', f'>instrumentation {ins}', '', f'>collision {ce} eV']
        lines += [f'{m:.5f}\t{v:.6f}' for m, v in zip(mz, it)]
        dset = h5.create_dataset(f'{name}.ms', (1,), dtype=h5py.special_dtype(vlen=str))
        dset[0] = '\n'.join(lines)
        labels.append(dict(dataset=a.name, spec=name, ionization=ion, formula=form, smiles=smi, inchikey=str(r.struct_row),
                           instrument=ins, collision_energies=str([ce]), precursor=float(r.prec_mz)))
lab = pd.DataFrame(labels)
lab.to_csv(f'{out}/labels.tsv', sep='\t', index=False)
# split by structure: 4% val, rest train (test fold empty-ish -> use val as test too)
structs = sel.struct_row.unique(); rng.shuffle(structs)
val_s = set(structs[:int(0.04 * len(structs))])
fold = ['val' if s in val_s else 'train' for s in sel.struct_row.values]
fold = np.array(fold); fold[(fold == 'val') & (np.arange(len(fold)) % 2 == 0)] = 'test'
pd.DataFrame({'spec': lab.spec, 'Fold_0': fold}).to_csv(f'{out}/splits/split.tsv', sep='\t', index=False)
print(len(lab), lab.ionization.value_counts().to_dict(), lab.instrument.value_counts().to_dict(), pd.Series(fold).value_counts().to_dict())
