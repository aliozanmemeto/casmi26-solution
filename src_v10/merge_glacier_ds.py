"""Merge ms-pred GLACIER fine-tuning datasets into a new dataset dir (2026-10-26, all-data GLACIER test): labels.tsv and splits/split.tsv
concatenated, the base dataset's MAGMa DAG file (magma_outputs/magma_tree_with_inten.hdf5, the only data file GLACIER training reads)
copied and the increments' DAGs appended. Names never collide (s<struct_row>_<adduct>_<instrument>, splits are structure-disjoint).
Label rows whose spectra lack a DAG for any of their collision energies are dropped (reported).
Usage: python merge_glacier_ds.py --out casmi_ft6tr --base casmi_ft3 --add casmi_hold_r[,casmi_hold_h]"""
import argparse, os, shutil, ast
import pandas as pd, h5py

p = argparse.ArgumentParser()
p.add_argument('--out', required=True)
p.add_argument('--base', required=True)
p.add_argument('--add', required=True)
p.add_argument('--base_frac', type=float, default=1.0, help='keep this fraction of the base dataset\'s structures (seeded)')
a = p.parse_args()
R = '/home/chi-pc/casmi/ext/ms-pred/data/spec_datasets'
out = f'{R}/{a.out}'
assert not os.path.exists(out), f'{out} exists'
os.makedirs(f'{out}/splits'); os.makedirs(f'{out}/magma_outputs')
srcs = [a.base] + a.add.split(',')
dst = f'{out}/magma_outputs/magma_tree_with_inten.hdf5'
shutil.copyfile(f'{R}/{a.base}/magma_outputs/magma_tree_with_inten.hdf5', dst)
with h5py.File(dst, 'a') as h:
    n0 = len(h.keys())
    for s in srcs[1:]:
        with h5py.File(f'{R}/{s}/magma_outputs/magma_tree_with_inten.hdf5', 'r') as g:
            for k in g.keys():
                assert k not in h, f'name collision {k}'
                g.copy(k, h, name=k)
    keys = set(h.keys())
    print('DAGs', n0, '->', len(keys), flush=True)
lab = pd.concat([pd.read_csv(f'{R}/{s}/labels.tsv', sep='\t').assign(_src=s) for s in srcs], ignore_index=True)
spl = pd.concat([pd.read_csv(f'{R}/{s}/splits/split.tsv', sep='\t') for s in srcs], ignore_index=True)
assert lab.spec.is_unique and spl.spec.is_unique and set(spl.spec) == set(lab.spec)
ok = [all(f'{sp}_collision {ce}' in keys for ce in ast.literal_eval(ces)) for sp, ces in zip(lab.spec, lab.collision_energies)]
lab = lab.assign(_ok=ok)
print('label rows without a DAG for every energy, by source:', lab[~lab._ok].groupby('_src').size().to_dict(), flush=True)
lab = lab[lab._ok]
if a.base_frac < 1.0:   # subsample the base dataset by structure so the increments weigh more in a short fine-tune
    import numpy as np
    st = lab.spec.str.split('_').str[0]
    bs = st[lab._src == a.base].unique(); keep = set(np.random.default_rng(5).choice(bs, int(a.base_frac * len(bs)), replace=False))
    lab = lab[(lab._src != a.base) | st.isin(keep)]
    print('base structures kept', len(keep), 'of', len(bs), flush=True)
lab['dataset'] = a.out
lab.drop(columns=['_src', '_ok']).to_csv(f'{out}/labels.tsv', sep='\t', index=False)
spl = spl[spl.spec.isin(set(lab.spec))]
spl.to_csv(f'{out}/splits/split.tsv', sep='\t', index=False)
print('labels', len(lab), 'splits', spl.Fold_0.value_counts().to_dict())
