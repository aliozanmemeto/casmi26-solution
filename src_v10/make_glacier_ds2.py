"""Grouped ms-pred dataset for GLACIER fine-tuning: one .ms file per (structure, adduct, instrument-class) with one
spectrum per distinct collision energy (the richest replicate). Saves MAGMa time (fragments enumerated once per file)."""
import sys, os, json, argparse
sys.path.insert(0, 'src')
import numpy as np, pandas as pd, h5py
p = argparse.ArgumentParser()
p.add_argument('--name', default='casmi_ft')
p.add_argument('--target', type=int, default=320000, help='approx number of spectra')
p.add_argument('--env_frac', type=float, default=0.45)
p.add_argument('--include_holdout', action='store_true')
p.add_argument('--splits', default='', help='comma-separated splits to build instead (e.g. R_nl,R_e180): an increment merged later\n'
               'with casmi_ft3 (names s<struct_row>_* never collide across splits)')
p.add_argument('--all_groups', action='store_true', help='keep every (structure, adduct, instrument) group (no budget sampling)')
a = p.parse_args()
AL = json.load(open('work/vocab.json'))['ADDUCT_LIST']; INS = json.load(open('work/vocab.json'))['INSTR']
TA = ['[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+', '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-']
MSP_ION = {'[M+CH2O2-H]-': '[M+CHO2]-', '[M-2H2O+H]+': '[M-H4O2+H]+'}
MSP_INS = {'timsTOF': 'QTOF', 'qtof': 'QTOF', 'orbitrap': 'Orbitrap', 'trap': 'IT-FT', 'qqq': 'Unknown', 'other': 'Unknown'}
ds = pd.read_parquet('work/train_ds.parquet', columns=['spec_idx', 'struct_row', 'adduct_id', 'instr_id', 'ce_min', 'ce_n', 'prec_mz', 'lib', 'split'])
ds['row'] = np.arange(len(ds)); ds['add'] = [AL[i] for i in ds.adduct_id]; ds['ins'] = [MSP_INS[INS[i]] for i in ds.instr_id]
npk = np.diff(np.load('work/spec_off.npy'))[ds.spec_idx.values]; ds['npk'] = npk
ok = ds.split.isin(['T'] + (['R_nl', 'R_e180', 'H_np', 'H_coc', 'H_e180'] if a.include_holdout else []))
if a.splits:
    ok = ds.split.isin(a.splits.split(',')).values
d = ds[ok & ds['add'].isin(TA) & (ds.ce_n == 1) & (ds.ce_min > 0) & (ds.npk >= 3)].copy()
d['ce'] = d.ce_min.round().astype(int)
d['env'] = d.lib == 'enveda-180'
# one spectrum per (struct, adduct, instrument, ce): richest
d = d.sort_values('npk', ascending=False).drop_duplicates(['struct_row', 'add', 'ins', 'ce'])
g = d.groupby(['struct_row', 'add', 'ins'])
grp = g.agg(n=('row', 'size'), env=('env', 'first')).reset_index()
print('groups', len(grp), 'spectra', len(d))
cnt = grp.groupby('add').n.sum()
rng = np.random.default_rng(11)
sel = []
for env_flag, frac in [(True, a.env_frac), (False, 1 - a.env_frac)]:
    gg = grp[grp.env == env_flag].copy()
    budget = int(a.target * frac)
    sp = gg.groupby('add').n.sum()
    rare = gg[gg['add'].map(sp) < 25000]
    commn = gg[gg['add'].map(sp) >= 25000].sample(frac=1, random_state=3)
    take = rare
    rem = budget - rare.n.sum()
    if rem > 0:
        cs = commn.n.cumsum().values
        take = pd.concat([rare, commn.iloc[:int(np.searchsorted(cs, rem)) + 1]])
    sel.append(take)
sel = pd.concat(sel) if not a.all_groups else grp
keys = set(zip(sel.struct_row, sel['add'], sel.ins))
d = d[[k in keys for k in zip(d.struct_row, d['add'], d.ins)]]
print('selected groups', len(sel), 'spectra', len(d), d['add'].value_counts().to_dict())
rep = pd.read_parquet('work/train_struct_rep.parquet')
MZ = np.load('work/spec_mz.npy', mmap_mode='r'); IT = np.load('work/spec_int.npy', mmap_mode='r'); OFF = np.load('work/spec_off.npy')
out = f'ext/ms-pred/data/spec_datasets/{a.name}'
os.makedirs(f'{out}/splits', exist_ok=True)
labels = []
vstr = h5py.special_dtype(vlen=str)
with h5py.File(f'{out}/spec_files.hdf5', 'w') as h5:
    for (srow, add, ins), gg in d.groupby(['struct_row', 'add', 'ins']):
        name = f's{srow}_{TA.index(add)}_{ins[0]}'
        ion = MSP_ION.get(add, add)
        prec = float(gg.prec_mz.median())
        lines = [f'>compound {name}', f'>parentmass {prec:.5f}', f'>ionization {ion}', f'>instrumentation {ins}', '']
        ces = []
        for r in gg.sort_values('ce').itertuples(index=False):
            i0, i1 = OFF[r.spec_idx], OFF[r.spec_idx + 1]
            mz, it = np.asarray(MZ[i0:i1]), np.asarray(IT[i0:i1])
            lines.append(f'>collision {r.ce} eV'); lines += [f'{m:.5f}\t{v:.6f}' for m, v in zip(mz, it)]; lines.append('')
            ces.append(str(r.ce))
        dset = h5.create_dataset(f'{name}.ms', (1,), dtype=vstr); dset[0] = '\n'.join(lines)
        labels.append(dict(dataset=a.name, spec=name, ionization=ion, formula=rep.molecular_formula.values[srow], smiles=rep.normalized_smiles.values[srow],
                           inchikey=str(srow), instrument=ins, collision_energies=str(ces), precursor=prec, struct_row=srow))
lab = pd.DataFrame(labels)
structs = lab.struct_row.unique(); rng.shuffle(structs)
val_s = set(structs[:int(0.03 * len(structs))]); test_s = set(structs[int(0.03 * len(structs)):int(0.05 * len(structs))])
fold = ['val' if s in val_s else ('test' if s in test_s else 'train') for s in lab.struct_row]
lab.drop(columns=['struct_row']).to_csv(f'{out}/labels.tsv', sep='\t', index=False)
pd.DataFrame({'spec': lab.spec, 'Fold_0': fold}).to_csv(f'{out}/splits/split.tsv', sep='\t', index=False)
print('files', len(lab), pd.Series(fold).value_counts().to_dict(), lab.instrument.value_counts().to_dict())
