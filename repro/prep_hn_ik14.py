"""Identity keys for encoder hard-negative masking. Hard negatives (work/hn2_smiles.parquet, PubChem isomers of training formulas)
can be the PubChem drawing of the anchor molecule itself (different tautomer/charge drawing -> different fingerprint), which the
identical-fingerprint mask in train_encoder_v2 does not catch. Writes int64 hashes of InChIKey first blocks:
  hn2_ik14_hash.npy   aligned with hn2 rows (PubChem's own InChIKey for the CID; RDKit fallback when missing)
  rep_ik14_hash.npy   aligned with train_struct_rep rows (RDKit InChIKey of normalized_smiles)
  rep_mik14_hash.npy  aligned with train_struct_rep rows (metric identity: stereo-free canonical tautomer)

Third of three steps behind work/hn2_ik14_hash.npy; see repro/prep_hn2_cids.py.

Origin: src_v10r/prep_hn_ik14.py, md5 efb9cb512b5c86e89699829714118c45. The same bytes as src_v8/prep_hn_ik14.py, which ran under .venv
at session transcript line 16088 (2026-10-24 17:45 CEST). That copy hardcodes the relative directory `work` for its inputs and outputs
and uses 12 workers. The computation here is unchanged. New: --root, --tsv, --out_dir, --workers and the overwrite guard.

Usage, from the project root (or pass --root, or set CASMI_ROOT):
  .venv/bin/python -I repro/prep_hn_ik14.py --out_dir repro/_proof/coc_hash

Inputs:  work/hn2_smiles.parquet, work/train_struct_rep.parquet, and --tsv (repro/prep_hn2_cid_ik14.sh)
Outputs: the three files above in --out_dir, default work. An existing output is never replaced without --force.
Expected: md5 hn2_ik14_hash.npy 5f5f33860a3497c7666411c5f164ec9c, rep_ik14_hash.npy ac930523708dd94a21fbff255a1d45a3,
rep_mik14_hash.npy d96a23eb1de4b3cbfa82f61a0331d0c2."""
import argparse, hashlib, os, sys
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
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', default=os.environ.get('CASMI_ROOT') or os.getcwd(),
                   help='project root (default: env CASMI_ROOT, else the current directory)')
    p.add_argument('--tsv', default='work/hn2_cid_ik14.tsv', help='CID to IK14 table; a relative path is taken from the root')
    p.add_argument('--out_dir', default='work', help='output directory; a relative path is taken from the root')
    p.add_argument('--workers', type=int, default=12, help='RDKit worker processes (12 ran the original; the result does not depend on it)')
    p.add_argument('--force', action='store_true', help='replace existing outputs')
    a = p.parse_args()
    root = os.path.abspath(a.root)
    W = os.path.join(root, 'work')
    O = os.path.join(root, a.out_dir)
    tsv = os.path.join(root, a.tsv)
    outs = [f'{O}/hn2_ik14_hash.npy', f'{O}/rep_ik14_hash.npy', f'{O}/rep_mik14_hash.npy']
    if not a.force:
        for f in outs:
            if os.path.exists(f):
                sys.exit(f'refusing to overwrite {f} (pass --out_dir elsewhere, or --force)')

    hn = pd.read_parquet(f'{W}/hn2_smiles.parquet', columns=['cid', 'smiles', 'formula'])
    # CID -> InChIKey first block for the hard-negative CIDs, streamed once from PubChem's CID-InChI-Key.gz (repro/prep_hn2_cid_ik14.sh)
    ik = pd.read_csv(tsv, sep='\t', header=None, names=['cid', 'ik14'], dtype={'cid': np.int64, 'ik14': str})
    m = dict(zip(ik.cid.values.tolist(), ik.ik14.values.tolist()))
    hik = [m.get(int(c), '') for c in hn.cid.values]
    miss = [i for i, k in enumerate(hik) if not k]
    print('hard negatives', len(hn), '| PubChem InChIKey found', len(hn) - len(miss), '| RDKit fallback', len(miss), flush=True)
    if miss:
        with Pool(a.workers) as pool:
            fb = pool.map(rd_ik14, hn.smiles.values[miss].tolist(), chunksize=2000)
        for i, k in zip(miss, fb):
            hik[i] = k
    np.save(outs[0], np.array([h64(k) for k in hik], dtype=np.int64))
    rep = pd.read_parquet(f'{W}/train_struct_rep.parquet', columns=['ik14_metric', 'normalized_smiles', 'molecular_formula'])
    with Pool(a.workers) as pool:
        rik = pool.map(rd_ik14, rep.normalized_smiles.tolist(), chunksize=2000)
    np.save(outs[1], np.array([h64(k) for k in rik], dtype=np.int64))
    np.save(outs[2], np.array([h64(k) for k in rep.ik14_metric.astype(str)], dtype=np.int64))
    # diagnostic: hard negatives that are the anchor molecule (same formula group and same InChIKey first block)
    hn['ik14'] = hik
    rep['ik14'] = rik
    j = hn.merge(rep[['molecular_formula', 'ik14']].rename(columns={'molecular_formula': 'formula'}), on=['formula', 'ik14'], how='inner')
    jm = hn.merge(rep[['molecular_formula', 'ik14_metric']].rename(columns={'molecular_formula': 'formula', 'ik14_metric': 'ik14'}),
                  on=['formula', 'ik14'], how='inner')
    print('hard-negative rows identical (standard InChIKey) to a training structure of their formula:', len(j),
          '| identical by metric key:', len(jm), flush=True)
    print('saved', *outs)
