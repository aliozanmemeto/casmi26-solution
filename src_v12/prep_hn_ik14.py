"""Identity keys for encoder hard-negative masking. Hard negatives (work/hn2_smiles.parquet, PubChem isomers of training formulas)
can be the PubChem drawing of the anchor molecule itself (different tautomer/charge drawing -> different fingerprint), which the
identical-fingerprint mask in train_encoder_v2 does not catch. Writes int64 hashes of InChIKey first blocks:
  work/hn2_ik14_hash.npy   aligned with hn2 rows (PubChem's own InChIKey for the CID; RDKit fallback when missing)
  work/rep_ik14_hash.npy   aligned with train_struct_rep rows (RDKit InChIKey of normalized_smiles)
  work/rep_mik14_hash.npy  aligned with train_struct_rep rows (metric identity: stereo-free canonical tautomer)
Usage: python prep_hn_ik14.py"""
import sys, os, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from multiprocessing import Pool


def h64(s):
    if not isinstance(s, str) or not s:
        return 0
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), 'little', signed=True)


def rd_ik14(smi):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    return Chem.MolToInchiKey(m)[:14] if m is not None else ''


if __name__ == '__main__':
    W = 'work'
    hn = pd.read_parquet(f'{W}/hn2_smiles.parquet', columns=['cid', 'smiles', 'formula'])
    # CID -> InChIKey first block for the hard-negative CIDs, streamed once from PubChem's CID-InChI-Key.gz with awk (the file is
    # 7.4 GB compressed): awk -F'\t' 'NR==FNR {want[$1]=1; next} ($1 in want) {print $1"\t"substr($3,1,14)}' work/hn2_cids.txt
    #      <(zcat data/external/pubchem/CID-InChI-Key.gz) > work/hn2_cid_ik14.tsv
    ik = pd.read_csv(f'{W}/hn2_cid_ik14.tsv', sep='\t', header=None, names=['cid', 'ik14'], dtype={'cid': np.int64, 'ik14': str})
    m = dict(zip(ik.cid.values.tolist(), ik.ik14.values.tolist()))
    hik = [m.get(int(c), '') for c in hn.cid.values]
    miss = [i for i, k in enumerate(hik) if not k]
    print('hard negatives', len(hn), '| PubChem InChIKey found', len(hn) - len(miss), '| RDKit fallback', len(miss), flush=True)
    if miss:
        with Pool(12) as p:
            fb = p.map(rd_ik14, hn.smiles.values[miss].tolist(), chunksize=2000)
        for i, k in zip(miss, fb):
            hik[i] = k
    np.save(f'{W}/hn2_ik14_hash.npy', np.array([h64(k) for k in hik], dtype=np.int64))
    rep = pd.read_parquet(f'{W}/train_struct_rep.parquet', columns=['ik14_metric', 'normalized_smiles', 'molecular_formula'])
    with Pool(12) as p:
        rik = p.map(rd_ik14, rep.normalized_smiles.tolist(), chunksize=2000)
    np.save(f'{W}/rep_ik14_hash.npy', np.array([h64(k) for k in rik], dtype=np.int64))
    np.save(f'{W}/rep_mik14_hash.npy', np.array([h64(k) for k in rep.ik14_metric.astype(str)], dtype=np.int64))
    # diagnostic: hard negatives that are the anchor molecule (same formula group and same InChIKey first block)
    hn['ik14'] = hik
    rep['ik14'] = rik
    j = hn.merge(rep[['molecular_formula', 'ik14']].rename(columns={'molecular_formula': 'formula'}), on=['formula', 'ik14'], how='inner')
    jm = hn.merge(rep[['molecular_formula', 'ik14_metric']].rename(columns={'molecular_formula': 'formula', 'ik14_metric': 'ik14'}),
                  on=['formula', 'ik14'], how='inner')
    print('hard-negative rows identical (standard InChIKey) to a training structure of their formula:', len(j),
          '| identical by metric key:', len(jm), flush=True)
    print('saved', f'{W}/hn2_ik14_hash.npy', f'{W}/rep_ik14_hash.npy', f'{W}/rep_mik14_hash.npy')
