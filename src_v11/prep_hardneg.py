"""For each formula of train structures, sample up to K PubChem isomers and compute their fingerprints.
Output: hn_smiles.parquet (formula, smiles), hn_fp_packed.npy aligned; formula -> row range index."""
import sys; sys.path.insert(0, 'src')
import numpy as np, pandas as pd, polars as pl
from multiprocessing import Pool
from fingerprints import fp_from_smiles, N_FP
K = 64
rng = np.random.default_rng(0)

def work(s):
    f = fp_from_smiles(s)
    return np.packbits(f) if f is not None else None

if __name__ == '__main__':
    rep = pd.read_parquet('work/train_struct_rep.parquet')
    # normalise formula strings like PubChem's (Hill order). train formulas are RDKit-calculated -> same Hill order
    forms = set(rep.molecular_formula.unique())
    print('unique train formulas', len(forms))
    pc = pl.read_parquet('work/pubchem_filtered.parquet', columns=['cid', 'formula', 'smiles'])
    pc = pc.filter(pl.col('formula').is_in(list(forms)))
    print('pubchem rows with train formulas', pc.height)
    # sample up to K per formula
    pc = pc.with_columns(pl.int_range(pl.len()).shuffle(seed=0).over('formula').alias('r')).filter(pl.col('r') < K).drop('r')
    pc = pc.sort('formula')
    print('sampled', pc.height)
    with Pool(16) as p:
        fps = p.map(work, pc['smiles'].to_list(), chunksize=2000)
    ok = np.array([f is not None for f in fps])
    pc = pc.filter(pl.Series(ok))
    arr = np.stack([f for f in fps if f is not None])
    np.save('work/hn_fp_packed.npy', arr)
    pc.write_parquet('work/hn_smiles.parquet')
    print('hard negatives', pc.height, arr.shape)
    print('formulas covered', pc['formula'].n_unique(), 'of', len(forms))
