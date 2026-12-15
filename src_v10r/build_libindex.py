import sys; sys.path.insert(0, 'src')
import numpy as np, pandas as pd, scipy.sparse as sp, time
from libindex import build_matrix
ds = pd.read_parquet('work/train_ds.parquet', columns=['spec_idx', 'prec_mz'])
MZ = np.load('work/spec_mz.npy'); IT = np.load('work/spec_int.npy'); OFF = np.load('work/spec_off.npy')
def gen():
    for i, p in zip(ds.spec_idx.values, ds.prec_mz.values):
        a, b = OFF[i], OFF[i + 1]
        yield MZ[a:b], IT[a:b], p
t0 = time.time()
Mf = build_matrix(gen(), nl=False); print('frag', Mf.shape, Mf.nnz, f'{time.time()-t0:.0f}s', flush=True)
sp.save_npz('work/lib_frag.npz', Mf, compressed=False)
Mn = build_matrix(gen(), nl=True); print('nl', Mn.shape, Mn.nnz, f'{time.time()-t0:.0f}s', flush=True)
sp.save_npz('work/lib_nl.npz', Mn, compressed=False)
