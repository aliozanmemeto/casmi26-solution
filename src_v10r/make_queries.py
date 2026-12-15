"""Sample test-like query molecules from structure splits.
Each query = one structure + k spectra (k = 1+Poisson(2.75), capped by availability and 16) drawn from ONE source library,
restricted to the 10 test adducts. Several independent draws per structure (draw id)."""
import sys; sys.path.insert(0, 'src')
import numpy as np, pandas as pd, json
from chem_utils import TEST_ADDUCTS
vocab = json.load(open('work/vocab.json'))
test_add_ids = [vocab['ADDUCT_LIST'].index(a) for a in TEST_ADDUCTS]
ds = pd.read_parquet('work/train_ds.parquet', columns=['spec_idx', 'struct_row', 'adduct_id', 'lib', 'split', 'ik14', 'neutral_mass'])
ds['row'] = np.arange(len(ds))
ds = ds[ds.adduct_id.isin(test_add_ids)]

def sample(split_names, draws, seed, lib_pref=None):
    rng = np.random.default_rng(seed)
    out = []
    sub = ds[ds.split.isin(split_names)]
    for ik, g in sub.groupby('ik14'):
        libs = g.lib.unique()
        for d in range(draws):
            if lib_pref is not None and lib_pref in libs:
                lib = lib_pref
            else:
                lib = rng.choice(libs)
            gl = g[g.lib == lib]
            k = min(len(gl), 16, 1 + rng.poisson(2.75))
            pick = rng.choice(len(gl), k, replace=False)
            rows = gl.row.values[pick]
            out.append(dict(qid=f'{ik}_{d}', ik14=ik, draw=d, src_lib=lib, rows=rows.tolist(), k=k, split=g.split.iloc[0]))
    return pd.DataFrame(out)

if __name__ == '__main__':
    qh = pd.concat([sample(['H_np'], 3, 1, lib_pref='enveda-np-examples'), sample(['H_coc'], 2, 2), sample(['H_e180'], 2, 3)])
    qr = pd.concat([sample(['R_nl'], 2, 4), sample(['R_e180'], 1, 5)])
    qh.to_parquet('work/queries_H.parquet'); qr.to_parquet('work/queries_R.parquet')
    for q in [qh, qr]:
        print(q.groupby('split').agg(n=('qid', 'size'), k_mean=('k', 'mean'), k_med=('k', 'median')))
