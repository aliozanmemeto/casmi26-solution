"""Memory-mapped candidate structure DB (built by build_structdb.py + finalize_structdb())."""
import os
import numpy as np


class StructDB:
    FEATS = ['n_cid', 'n_sid', 'n_pmid', 'n_syn', 'n_patent', 'in_pc', 'in_coc', 'in_tr', 'tr_nspec', 'tr_nlib', 'tr_e180',
             'np_likeness', 'coc_annot', 'n_org', 'n_coll', 'formula_id']

    def __init__(self, D):
        self.D = D
        self.mono = np.load(f'{D}/mono.npy', mmap_mode='r')
        self.ik14 = np.load(f'{D}/ik14.npy', mmap_mode='r')
        self.off = np.load(f'{D}/smiles_off.npy', mmap_mode='r')
        self.blob = np.memmap(f'{D}/smiles.bin', dtype=np.uint8, mode='r')
        self.f = {k: np.load(f'{D}/f_{k}.npy', mmap_mode='r') for k in self.FEATS}
        self.formulas = open(f'{D}/formula_vocab.txt').read().split('\n')
        self.maccs = np.load(f'{D}/f_maccs.npy', mmap_mode='r') if os.path.exists(f'{D}/f_maccs.npy') else None
        # optional NP-likeness (Ertl; RDKit Contrib NP_Score) for every structure (precompute_npl.py)
        self.npl = np.load(f'{D}/f_npl.npy', mmap_mode='r') if os.path.exists(f'{D}/f_npl.npy') else None

    def window(self, M, ppm):
        lo = np.searchsorted(self.mono, M * (1 - ppm * 1e-6), 'left')
        hi = np.searchsorted(self.mono, M * (1 + ppm * 1e-6), 'right')
        return int(lo), int(hi)

    def smiles(self, idx):
        o = self.off
        return [bytes(self.blob[o[i]:o[i + 1]]).decode() for i in idx]

    def formula(self, idx):
        return [self.formulas[j] for j in self.f['formula_id'][idx]]


def finalize_structdb(D):
    """Split feat.parquet into per-column npy files and encode formulas as ids."""
    import polars as pl
    feat = pl.read_parquet(f'{D}/feat.parquet')
    for c in feat.columns:
        a = feat[c].to_numpy()
        if a.dtype == np.int64 and c != 'cid':
            a = np.clip(a, 0, 2**31 - 1).astype(np.int32)
        elif a.dtype == np.float64:
            a = a.astype(np.float32)
        np.save(f'{D}/f_{c}.npy', a)
    fo = pl.read_parquet(f'{D}/formula.parquet')['formula']
    voc = fo.unique().sort()
    vdf = pl.DataFrame({'formula': voc, 'fid': np.arange(len(voc), dtype=np.int32)})
    ids = pl.DataFrame({'formula': fo}).with_row_index('i').join(vdf, on='formula', how='left').sort('i')['fid'].to_numpy().astype(np.int32)
    vocab = voc.to_list()
    np.save(f'{D}/f_formula_id.npy', ids)
    open(f'{D}/formula_vocab.txt', 'w').write('\n'.join(vocab))
    print('finalized', len(ids), 'formulas', len(vocab))


if __name__ == '__main__':
    finalize_structdb('work/structdb')
