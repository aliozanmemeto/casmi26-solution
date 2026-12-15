"""Candidate retrieval + feature computation for query molecules (shared by validation, ranker training and Kaggle inference)."""
import json, math
import numpy as np, pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from chem_utils import ADDUCTS, neutral_mass, parse_formula
from fingerprints import fp_bits, N_FP
from specsim import entropy_sim
from fragtool import frag_features

RDLogger.DisableLog('rdApp.*')
PPM = 10.0


# ---------------- query spectra ----------------
def prep_peaks(mz, it, prec, floor=0.002, topn=128):
    mz = np.asarray(mz, dtype=np.float64); it = np.asarray(it, dtype=np.float64)
    m = (it >= floor * (it.max() if len(it) else 1)) & (mz <= prec + 2.0)
    mz, it = mz[m], it[m]
    if len(mz) > topn:
        idx = np.sort(np.argpartition(-it, topn - 1)[:topn]); mz, it = mz[idx], it[idx]
    if len(it):
        it = it / it.max()
    return mz, it.astype(np.float32)


def consensus_mass(spectra):
    ms = np.array([neutral_mass(s['prec'], s['adduct']) for s in spectra])
    return float(np.median(ms)), ms


# ---------------- candidate fingerprints ----------------
def cand_fps(smiles, maccs_packed=None):
    """Packed fingerprints [n, 789] (uint8) + validity mask. maccs_packed: optional precomputed [n, 21] MACCS bits."""
    out = np.zeros((len(smiles), (N_FP + 7) // 8), dtype=np.uint8); ok = np.zeros(len(smiles), bool)
    mac = np.unpackbits(np.asarray(maccs_packed), axis=1)[:, :167] if maccs_packed is not None else None
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        Chem.RemoveStereochemistry(m)
        out[i] = np.packbits(fp_bits(m, None if mac is None else mac[i])); ok[i] = True
    return out, ok


def formula_feats(formula):
    d = parse_formula(formula)
    C, Hh, N, O, S, P = (d.get(k, 0) for k in ['C', 'H', 'N', 'O', 'S', 'P'])
    X = d.get('F', 0) + d.get('Cl', 0) + d.get('Br', 0) + d.get('I', 0)
    rdbe = C - (Hh + X) / 2 + N / 2 + 1
    return [C, Hh, N, O, S, P, X, rdbe, Hh / max(C, 1), O / max(C, 1), N / max(C, 1)]


FORMULA_COLS = ['f_C', 'f_H', 'f_N', 'f_O', 'f_S', 'f_P', 'f_X', 'f_rdbe', 'f_HC', 'f_OC', 'f_NC']


# ---------------- library ----------------
class Library:
    """Reference spectra (train_ds rows) grouped by standard IK14."""

    def __init__(self, W='work'):
        ds = pd.read_parquet(f'{W}/train_ds.parquet', columns=['spec_idx', 'adduct_id', 'pos', 'prec_mz', 'lib', 'ik14'])
        meta = pd.read_parquet(f'{W}/train_meta2.parquet', columns=['inchikey14'])
        ds['std_ik14'] = meta.inchikey14.values[ds.spec_idx.values]
        self.ds = ds
        self.by_ik = ds.groupby('std_ik14').indices
        self.MZ = np.load(f'{W}/spec_mz.npy', mmap_mode='r'); self.IT = np.load(f'{W}/spec_int.npy', mmap_mode='r')
        self.OFF = np.load(f'{W}/spec_off.npy', mmap_mode='r')
        self.adducts = json.load(open(f'{W}/vocab.json'))['ADDUCT_LIST']

    def spec(self, row, floor=0.002, topn=100):
        i = self.ds.spec_idx.values[row]; a, b = self.OFF[i], self.OFF[i + 1]
        mz, it = np.asarray(self.MZ[a:b]), np.asarray(self.IT[a:b])
        m = it >= floor; mz, it = mz[m], it[m]
        if len(mz) > topn:
            idx = np.sort(np.argpartition(-it, topn - 1)[:topn]); mz, it = mz[idx], it[idx]
        return mz, it

    def remaining(self, std_ik14, exclude_rows=None):
        """Library rows of a structure after exclusion -> (n_spectra, n_libs, has_enveda180)."""
        rows = self.by_ik.get(std_ik14)
        if rows is None:
            return 0, 0, False
        if exclude_rows is not None and len(exclude_rows):
            rows = rows[~np.isin(rows, exclude_rows)]
        if len(rows) == 0:
            return 0, 0, False
        libs = self.ds.lib.values[rows]
        return len(rows), len(set(libs)), bool((libs == 'enveda-180').any())

    def match(self, std_ik14, qspecs, exclude_rows=None, max_refs=60):
        """Max entropy similarity between any query spectrum and any same-polarity reference of the structure.
        Returns (best, best_same_adduct, n_remaining_refs)."""
        rows = self.by_ik.get(std_ik14)
        if rows is None:
            return 0.0, 0.0, 0
        if exclude_rows is not None:
            rows = rows[~np.isin(rows, exclude_rows)]
        n_rem = len(rows)
        if n_rem == 0:
            return 0.0, 0.0, 0
        if len(rows) > max_refs:
            rows = rows[np.linspace(0, len(rows) - 1, max_refs).astype(int)]
        best = 0.0; best_same = 0.0
        pos = self.ds.pos.values; add = self.ds.adduct_id.values
        for r in rows:
            rmz, rit = self.spec(r)
            if len(rmz) == 0:
                continue
            for q in qspecs:
                if bool(pos[r]) != bool(q['pos']):
                    continue
                s = entropy_sim(q['mz'], q['it'], rmz, rit.astype(np.float32), 0.01)
                if s > best:
                    best = s
                if add[r] == q['adduct_id'] and s > best_same:
                    best_same = s
        return best, best_same, n_rem
