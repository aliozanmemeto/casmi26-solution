"""Encoder targets in the candidate database's own drawing. Audit finding: for 5.7% of CV truths the fingerprint of the structdb2
SMILES (what candidates are scored on) differs from the fingerprint of the host-normalised label SMILES (what the encoder learned):
tautomer drawings (amide/iminol, azole NH, lactam/lactim) and charge forms. Affected Enveda truths score z MRR 0.285 instead of 0.799.
For each train_struct_rep row: the structdb2 row with the same standard IK14 (the PubChem row when several), fingerprinted exactly as
candidates are (pipeline.cand_fps with the DB's precomputed MACCS). Rows without a DB match keep the label fingerprint.
Writes work/train_struct_fp_db_packed.npy (aligned with train_struct_rep) for train_encoder_v2.py --target_fps.
Usage: python prep_db_target_fps.py [--workers 6]"""
import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from multiprocessing import get_context
from structdb import StructDB
from pipeline import cand_fps

p = argparse.ArgumentParser()
p.add_argument('--workers', type=int, default=6)
a = p.parse_args()
W = 'work'
DB = StructDB(f'{W}/structdb2')


def fp_rows(rows):
    smi = DB.smiles(np.asarray(rows))
    fps, ok = cand_fps(smi, None if DB.maccs is None else np.asarray(DB.maccs[np.asarray(rows)]))
    return fps, ok


if __name__ == '__main__':
    rep = pd.read_parquet(f'{W}/train_struct_rep.parquet', columns=['ik14_metric', 'normalized_smiles'])
    st = pd.read_parquet(f'{W}/train_structures.parquet', columns=['normalized_smiles', 'inchikey14']).drop_duplicates('normalized_smiles')
    rep = rep.merge(st, on='normalized_smiles', how='left')
    assert rep.inchikey14.notna().mean() > 0.99, rep.inchikey14.notna().mean()
    in_tr = np.asarray(DB.f['in_tr']); rows = np.flatnonzero(in_tr > 0)
    db_ik = np.asarray(DB.ik14[rows]); db_pc = np.asarray(DB.f['in_pc'][rows]).astype(np.int8)   # in_pc may be stored as bool
    order = np.lexsort((-db_pc, db_ik))   # per IK14: PubChem rows first
    best = {}
    for r, k in zip(rows[order], db_ik[order]):
        k = k.decode()
        if k not in best:
            best[k] = int(r)
    match = rep.inchikey14.map(best)
    print(f'rep rows {len(rep)} | DB rows flagged in_tr {len(rows)} | rep rows with a DB row of the same standard IK14 {match.notna().sum()}', flush=True)
    orig = np.load(f'{W}/train_struct_fp_packed.npy')
    new = orig.copy()
    idx = np.flatnonzero(match.notna().values); dbr = match.values[idx].astype(np.int64)
    chunks = [dbr[i:i + 4000] for i in range(0, len(dbr), 4000)]
    with get_context('fork').Pool(a.workers) as pool:
        res = pool.map(fp_rows, chunks)
    fps = np.concatenate([r[0] for r in res]); ok = np.concatenate([r[1] for r in res])
    assert fps.shape[1] == orig.shape[1]
    new[idx[ok]] = fps[ok]
    changed = (new != orig).any(1)
    print(f'targets changed: {int(changed.sum())} of {len(rep)} ({changed.mean():.4f}); DB SMILES unparseable {int((~ok).sum())}', flush=True)
    np.save(f'{W}/train_struct_fp_db_packed.npy', new)
    print('saved work/train_struct_fp_db_packed.npy', new.shape)
