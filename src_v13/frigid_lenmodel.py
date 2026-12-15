"""Train a SAFE token-length model for FRIGID generation: element counts -> (mean, q10, q90) of token length.
Run in .venv_frigid. Lengths follow the sampler's own encoding (SAFEConverter(slicer=Slicer(), ignore_stereo=True) + tokenizer, incl. BOS/EOS)."""
import sys, os, json
sys.path.insert(0, 'ext/FRIGID/src'); sys.path.insert(0, 'src')
import numpy as np, pandas as pd, polars as pl
from multiprocessing import Pool
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
import safe as sf
from dlm.utils.utils_chem import Slicer
from dlm.utils.utils_data import get_tokenizer
from chem_utils import parse_formula

ELEMS = ['C', 'H', 'N', 'O', 'S', 'P', 'F', 'Cl', 'Br', 'I']
TOK = None


def init():
    global TOK, CONV
    TOK = get_tokenizer()
    CONV = sf.SAFEConverter(slicer=Slicer(), ignore_stereo=True)


def length(smi):
    try:
        enc = CONV.encoder(smi, allow_empty=True)
        return len(TOK([enc], truncation=True, max_length=10000)['input_ids'][0])
    except Exception:
        return -1


def feats(formula):
    d = parse_formula(formula)
    v = [d.get(e, 0) for e in ELEMS]
    C, H, N = v[0], v[1], v[2]
    X = sum(v[6:])
    return v + [sum(v) - H, C - (H + X) / 2 + N / 2 + 1]


if __name__ == '__main__':
    rep = pd.read_parquet('work/train_struct_rep.parquet')
    pc = pl.read_parquet('work/pubchem_filtered.parquet', columns=['formula', 'smiles']).sample(300000, seed=0)
    smiles = rep.normalized_smiles.tolist() + pc['smiles'].to_list()
    forms = rep.molecular_formula.tolist() + pc['formula'].to_list()
    with Pool(14, initializer=init) as p:
        L = p.map(length, smiles, chunksize=500)
    L = np.array(L)
    ok = L > 0
    X = np.array([feats(f) for f, o in zip(forms, ok) if o], dtype=np.float32); y = L[ok].astype(np.float32)
    print('samples', len(y), 'mean len', y.mean())
    import lightgbm as lgb
    os.makedirs('work/frigid_len', exist_ok=True)
    idx = np.random.default_rng(0).permutation(len(y)); va = idx[:20000]; tr = idx[20000:]
    for name, obj in [('mean', dict(objective='l2')), ('q10', dict(objective='quantile', alpha=0.1)), ('q90', dict(objective='quantile', alpha=0.9))]:
        m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63, verbose=-1, **obj)
        m.fit(X[tr], y[tr])
        pr = m.predict(X[va])
        print(name, 'val MAE', np.abs(pr - y[va]).mean().round(2), 'coverage<=pred', (y[va] <= pr).mean().round(3))
        m.booster_.save_model(f'work/frigid_len/len_{name}.txt')
    json.dump({'features': ELEMS + ['heavy', 'rdbe']}, open('work/frigid_len/features.json', 'w'))
