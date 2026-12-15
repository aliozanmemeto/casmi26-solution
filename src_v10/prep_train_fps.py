import sys; sys.path.insert(0, 'src')
import numpy as np, pandas as pd
from multiprocessing import Pool
from fingerprints import fp_from_smiles, N_FP

def work(s):
    f = fp_from_smiles(s)
    return np.packbits(f) if f is not None else None

if __name__ == '__main__':
    st = pd.read_parquet('work/train_structures.parquet')
    # one representative smiles per metric ik14
    rep = st.drop_duplicates('ik14_metric')[['ik14_metric', 'normalized_smiles', 'molecular_formula']].reset_index(drop=True)
    with Pool(16) as p:
        fps = p.map(work, rep.normalized_smiles.tolist(), chunksize=1000)
    assert all(f is not None for f in fps)
    arr = np.stack(fps)
    np.save('work/train_struct_fp_packed.npy', arr)
    rep.to_parquet('work/train_struct_rep.parquet')
    print(rep.shape, arr.shape, 'mean bits on:', np.unpackbits(arr[:1000], axis=1)[:, :N_FP].sum(1).mean())
