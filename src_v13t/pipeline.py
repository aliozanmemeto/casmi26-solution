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
    o = np.argsort(mz, kind='stable'); mz, it = mz[o], it[o]   # similarity matchers (specsim) assume m/z-sorted peaks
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

    def copy_rows(self, query_rows, dprec=0.005, mz_tol=1e-3, it_tol=1e-3):
        """Library rows of ANY annotation that hold the same measurement as one of the query's spectra (library rows themselves in
        CV): same polarity, precursor within dprec Da and an identical stored peak list (same peak count, every m/z within mz_tol,
        every relative intensity within it_tol). Re-deposited copies cannot exist for a real test spectrum, which is a new
        measurement. Separate measurements of near-identical isomers are kept, because they occur at test time too (audit: 78 of 95
        C2 'copies' at entropy >= 0.98 were such isomers, 17 were the same measurement)."""
        if not hasattr(self, '_prec_order'):
            self._prec_order = np.argsort(self.ds.prec_mz.values, kind='stable')
            self._prec_sorted = self.ds.prec_mz.values[self._prec_order]
        prec = self.ds.prec_mz.values; pos = self.ds.pos.values; sidx = self.ds.spec_idx.values
        own = set(int(r) for r in np.asarray(query_rows))
        out = set()
        for rq in own:
            iq = sidx[rq]; mq = np.asarray(self.MZ[self.OFF[iq]:self.OFF[iq + 1]]); tq = np.asarray(self.IT[self.OFF[iq]:self.OFF[iq + 1]])
            if len(mq) == 0:
                continue
            oq = np.argsort(mq, kind='stable'); mq, tq = mq[oq], tq[oq]
            lo = np.searchsorted(self._prec_sorted, prec[rq] - dprec); hi = np.searchsorted(self._prec_sorted, prec[rq] + dprec, side='right')
            for r in self._prec_order[lo:hi]:
                r = int(r)
                if r in own or r in out or pos[r] != pos[rq]:
                    continue
                i = sidx[r]; a_, b_ = self.OFF[i], self.OFF[i + 1]
                if b_ - a_ != len(mq):
                    continue
                m = np.asarray(self.MZ[a_:b_]); t = np.asarray(self.IT[a_:b_]); o = np.argsort(m, kind='stable')
                if np.abs(m[o] - mq).max() <= mz_tol and np.abs(t[o] - tq).max() <= it_tol:
                    out.add(r)
        return np.asarray(sorted(out), dtype=np.int64)

    def mirror_rows(self, rows, qspecs, thr=0.97):
        """Library rows (of the truth) that are near-exact copies of a query spectrum: entropy similarity >= thr with any same-polarity
        query spectrum. Public libraries re-deposit each other's spectra, so a C1/C1s simulation would otherwise keep the query's own
        measurement under another library's name (twin similarity ~1.0), which real class-1 test molecules (new timsTOF measurements,
        twin similarity 0.86-0.92 on enveda-np-examples) never have."""
        out = []
        pos = self.ds.pos.values
        for r in rows:
            rmz, rit = self.spec(r)
            if len(rmz) == 0:
                continue
            for q in qspecs:
                if bool(pos[r]) == bool(q['pos']) and entropy_sim(q['mz'], q['it'], rmz, rit.astype(np.float32), 0.01) >= thr:
                    out.append(r); break
        return np.asarray(out, dtype=np.int64)

    def match(self, std_ik14, qspecs, exclude_rows=None, max_refs=None):   # no cap: a 60-reference cap lowered lib_max (H_np C1 MRR 0.913 -> 0.926 without)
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
        if max_refs is not None and len(rows) > max_refs:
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
