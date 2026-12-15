"""Same-formula decoy map for contrastive GLACIER fine-tuning (ms-pred train_contr_joint.py, IntenContrDataset): HDF5 keyed by
formula (RDKit CalcMolFormula, as common.uncharged_formula) -> JSON list of [smiles, ''] drawn from structdb2 (PubChem + COCONUT)
rows of that formula. CV query structures (H and R splits) never appear as decoys, so the CV panels stay untouched.
Usage: python build_glacier_decoys.py --labels ext/ms-pred/data/spec_datasets/casmi_ft3/labels.tsv --out work/glacier_decoys.hdf5"""
import sys, os, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, h5py
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.Descriptors import ExactMolWt
from structdb import StructDB
RDLogger.DisableLog('rdApp.*')
p = argparse.ArgumentParser()
p.add_argument('--labels', required=True); p.add_argument('--out', required=True)
p.add_argument('--k', type=int, default=60); p.add_argument('--seed', type=int, default=0)
a = p.parse_args()
lab = pd.read_csv(a.labels, sep='\t', usecols=['spec', 'smiles'])
sm = lab.smiles.drop_duplicates().tolist()
forms = {}
for s in sm:
    m = Chem.MolFromSmiles(s)
    if m is None:
        continue
    f = CalcMolFormula(m).replace('+', '').replace('-', '')
    if f not in forms:
        forms[f] = ExactMolWt(m)
print('training structures', len(sm), '| formulas', len(forms), flush=True)
DB = StructDB('work/structdb2')
mono = np.asarray(DB.mono); fid = np.load('work/structdb2/f_formula_id.npy', mmap_mode='r')
voc = open('work/structdb2/formula_vocab.txt').read().split('\n'); f2id = {f: i for i, f in enumerate(voc) if f}
hold = set(pd.concat([pd.read_parquet(f, columns=['ik14']) for f in ['work/queries_H.parquet', 'work/queries_R.parquet']]).ik14)
rng = np.random.default_rng(a.seed)
n_hit = n_dec = 0
with h5py.File(a.out, 'w') as h:
    dt = h5py.special_dtype(vlen=str)
    for f, mw in forms.items():
        i = f2id.get(f)
        if i is None:
            continue
        lo, hi = np.searchsorted(mono, mw - 0.002), np.searchsorted(mono, mw + 0.002)
        rows = np.arange(lo, hi)[np.asarray(fid[lo:hi]) == i]
        if not len(rows):
            continue
        ik = [x.decode() if isinstance(x, bytes) else str(x) for x in np.asarray(DB.ik14[rows])]
        rows = rows[[k not in hold for k in ik]]
        if not len(rows):
            continue
        if len(rows) > a.k:
            rows = np.sort(rng.choice(rows, a.k, replace=False))
        smis = DB.smiles(rows)
        ds = h.create_dataset(f, (1,), dtype=dt, compression='gzip'); ds[0] = json.dumps([[s, ''] for s in smis])
        n_hit += 1; n_dec += len(rows)
print(f'formulas with decoys {n_hit} of {len(forms)} | decoys stored {n_dec} | written {a.out}')
