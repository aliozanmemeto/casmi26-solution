"""Per-structure hard decoys for contrastive GLACIER fine-tuning: for every training structure (casmi_ft3 labels), the same-formula
structdb2 rows most similar to it by MACCS Tanimoto (from up to --pool random isomers of the formula). CV query structures (H and R
splits) are never decoys. HDF5 keyed by md5 of the training structure's labels.tsv SMILES (the dataset_smi IntenContrDataset
sees) -> JSON list of [smiles, ''].
Usage: python build_glacier_hard_decoys.py --labels .../casmi_ft3/labels.tsv --out work/glacier_hard_decoys.hdf5 [--k 10 --pool 400]"""
import sys, os, json, argparse, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, h5py
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.Descriptors import ExactMolWt
from structdb import StructDB
RDLogger.DisableLog('rdApp.*')
p = argparse.ArgumentParser()
p.add_argument('--labels', required=True); p.add_argument('--out', required=True)
p.add_argument('--k', type=int, default=10); p.add_argument('--pool', type=int, default=400); p.add_argument('--seed', type=int, default=0)
a = p.parse_args()
POP = np.array([bin(i).count('1') for i in range(256)], dtype=np.int32)


def tani(q, M):   # q [21] uint8, M [n, 21] uint8 packed MACCS
    inter = POP[np.bitwise_and(M, q)].sum(1); un = POP[np.bitwise_or(M, q)].sum(1)
    return inter / np.maximum(un, 1)


def canon_nostereo(s):   # as ms-pred common.rm_stereo + smi_inchi_round_mol + MolToSmiles (approximation: RDKit stereo removal)
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None, None
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m), m


lab = pd.read_csv(a.labels, sep='\t', usecols=['smiles'])
sm = lab.smiles.drop_duplicates().tolist()
DB = StructDB('work/structdb2')
mono = np.asarray(DB.mono); fid = np.load('work/structdb2/f_formula_id.npy', mmap_mode='r'); MAC = DB.maccs
voc = open('work/structdb2/formula_vocab.txt').read().split('\n'); f2id = {f: i for i, f in enumerate(voc) if f}
hold = set(pd.concat([pd.read_parquet(f, columns=['ik14']) for f in ['work/queries_H.parquet', 'work/queries_R.parquet']]).ik14)
by_f = {}
for s in sm:
    c, m = canon_nostereo(s)
    if m is None:
        continue
    f = CalcMolFormula(m).replace('+', '').replace('-', '')
    by_f.setdefault(f, []).append((s, c, Chem.MolToInchiKey(m)[:14], ExactMolWt(m)))
rng = np.random.default_rng(a.seed)
n_keys = n_dec = 0
with h5py.File(a.out, 'w') as h:
    dt = h5py.special_dtype(vlen=str)
    for f, items in by_f.items():
        i = f2id.get(f)
        if i is None:
            continue
        mw = items[0][3]
        lo, hi = np.searchsorted(mono, mw - 0.002), np.searchsorted(mono, mw + 0.002)
        rows = np.arange(lo, hi)[np.asarray(fid[lo:hi]) == i]
        if len(rows) < 2:
            continue
        if len(rows) > a.pool:
            rows = np.sort(rng.choice(rows, a.pool, replace=False))
        ik = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in np.asarray(DB.ik14[rows])])
        ok = np.array([k not in hold for k in ik]); rows, ik = rows[ok], ik[ok]
        if not len(rows):
            continue
        M = np.asarray(MAC[rows]); smis = None
        for s, c, k14, _ in items:
            key = hashlib.md5(s.encode()).hexdigest()
            if c is None or key in h:
                continue
            j = np.flatnonzero(ik == k14)
            if len(j):   # the structure itself is in the pool: use its stored MACCS as the query
                q = M[j[0]]
            else:
                from rdkit.Chem import MACCSkeys
                q = np.packbits(np.array(list(MACCSkeys.GenMACCSKeys(Chem.MolFromSmiles(s))), dtype=np.uint8)[:167])
                q = np.pad(q, (0, M.shape[1] - len(q)))
            t = tani(q, M); t[ik == k14] = -1
            top = np.argsort(-t)[:a.k]; top = top[t[top] >= 0]
            if not len(top):
                continue
            if smis is None:
                smis = DB.smiles(rows)
            ds = h.create_dataset(key, (1,), dtype=dt, compression='gzip'); ds[0] = json.dumps([[smis[x], ''] for x in top])
            n_keys += 1; n_dec += len(top)
print(f'training structures with hard decoys {n_keys} of {len(sm)} | decoys {n_dec} | written {a.out}')
