"""Hard-negative pool v2: up to 192 PubChem isomers per train formula, split by CID hash into
train-negatives (cid % 4 != 0) and eval-panel isomers (cid % 4 == 0). Never use eval isomers in training."""
import sys; sys.path.insert(0, 'src')
import numpy as np, pandas as pd, polars as pl
from multiprocessing import Pool
from fingerprints import fp_from_smiles
K = 192

def work(s):
    f = fp_from_smiles(s)
    return np.packbits(f) if f is not None else None

if __name__ == '__main__':
    rep = pd.read_parquet('work/train_struct_rep.parquet')
    forms = list(set(rep.molecular_formula.unique()))
    pc = pl.read_parquet('work/pubchem_filtered.parquet', columns=['cid', 'formula', 'smiles']).filter(pl.col('formula').is_in(forms))
    pc = pc.with_columns(pl.int_range(pl.len()).shuffle(seed=1).over('formula').alias('r')).filter(pl.col('r') < K).drop('r')
    pc = pc.with_columns(((pl.col('cid') * 2654435761) % 4294967296 % 4 == 0).alias('is_eval')).sort(['is_eval', 'formula'])
    print('sampled', pc.height, 'eval frac', pc['is_eval'].mean())
    with Pool(16) as p:
        fps = p.map(work, pc['smiles'].to_list(), chunksize=2000)
    ok = np.array([f is not None for f in fps])
    pc = pc.filter(pl.Series(ok)); arr = np.stack([f for f in fps if f is not None])
    np.save('work/hn2_fp_packed.npy', arr); pc.write_parquet('work/hn2_smiles.parquet')
    print('saved', pc.height, arr.shape, 'train part', (~pc['is_eval']).sum(), 'eval part', pc['is_eval'].sum())
