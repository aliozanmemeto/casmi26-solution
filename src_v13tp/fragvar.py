"""Parameterised copy of fragtool.py for fragmentation tuning (block F1; patch_frag.py). Defaults reproduce fragtool.frag_features exactly.
Extra knobs: max_pairs (incl. unlimited), depth3 (acyclic cut + same-ring pair), per-fragment h limit by #cuts,
intensity power, m/z power, peak threshold, spectrum aggregation, extra charge carriers."""
import numpy as np
from numba import njit
from rdkit import Chem

MONO_H = 1.00782503207
ELECTRON = 0.000548579909
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from chem_utils import MONO   # full element table, identical to the project's
PROTON = MONO_H - ELECTRON
NA = MONO['Na'] - ELECTRON
KK = MONO['K'] - ELECTRON
NH4 = MONO['N'] + 4 * MONO_H - ELECTRON
ION_SHIFT = {'[M+H]+': PROTON, '[M+NH4]+': PROTON, '[M-H2O+H]+': PROTON, '[M-2H2O+H]+': PROTON, '[M+Na]+': NA, '[M+K]+': KK,
             '[M-H]-': -PROTON, '[M-H2O-H]-': -PROTON, '[M+CH2O2-H]-': -PROTON, '[M+Cl]-': -PROTON}
ION_SHIFT_MULTI = {'[M+Na]+': (NA, PROTON), '[M+K]+': (KK, PROTON), '[M+NH4]+': (PROTON, NH4)}


def mol_graph(mol):
    na = mol.GetNumAtoms()
    am = np.empty(na, dtype=np.float64)
    for a in mol.GetAtoms():
        am[a.GetIdx()] = MONO.get(a.GetSymbol(), 0.0) + a.GetTotalNumHs() * MONO_H
    nb = mol.GetNumBonds()
    bu = np.empty(nb, dtype=np.int32); bv = np.empty(nb, dtype=np.int32); ring = np.empty(nb, dtype=np.bool_)
    for b in mol.GetBonds():
        i = b.GetIdx(); bu[i] = b.GetBeginAtomIdx(); bv[i] = b.GetEndAtomIdx(); ring[i] = b.IsInRing()
    ri = mol.GetRingInfo()
    ring_pairs = []
    for br in ri.BondRings():
        br = list(br)
        for x in range(len(br)):
            for y in range(x + 1, len(br)):
                ring_pairs.append((br[x], br[y]))
    rp = np.array(sorted(set(ring_pairs)), dtype=np.int32).reshape(-1, 2)
    return am, bu, bv, ring, rp


@njit(cache=True)
def _components3(na, bu, bv, c1, c2, c3, am):
    parent = np.arange(na)
    for i in range(len(bu)):
        if i == c1 or i == c2 or i == c3:
            continue
        a = bu[i]; b = bv[i]
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        while parent[b] != b:
            parent[b] = parent[parent[b]]; b = parent[b]
        if a != b:
            parent[a] = b
    mass = np.zeros(na)
    for i in range(na):
        r = i
        while parent[r] != r:
            r = parent[r]
        mass[r] += am[i]
    out = []
    for i in range(na):
        if mass[i] > 0:
            out.append(mass[i])
    return out


@njit(cache=True)
def enumerate_fragments(am, bu, bv, ring, rp, max_pairs, depth3, max_triples):
    na = len(am)
    masses = []
    cuts = []
    total = am.sum()
    acyc = np.flatnonzero(~ring)
    for i in acyc:
        comps = _components3(na, bu, bv, i, -1, -1, am)
        for m in comps:
            if m < total - 1e-6:
                masses.append(m); cuts.append(1)
    cnt = 0
    for x in range(len(acyc)):
        for y in range(x + 1, len(acyc)):
            if cnt >= max_pairs:
                break
            comps = _components3(na, bu, bv, acyc[x], acyc[y], -1, am)
            for m in comps:
                if m < total - 1e-6:
                    masses.append(m); cuts.append(2)
            cnt += 1
    for k in range(rp.shape[0]):
        comps = _components3(na, bu, bv, rp[k, 0], rp[k, 1], -1, am)
        for m in comps:
            if m < total - 1e-6:
                masses.append(m); cuts.append(2)
    if depth3:   # one acyclic cut + a same-ring pair (e.g. glycoside loss + retro-Diels-Alder)
        c3 = 0
        for k in range(rp.shape[0]):
            for i in acyc:
                if c3 >= max_triples:
                    break
                comps = _components3(na, bu, bv, rp[k, 0], rp[k, 1], i, am)
                for m in comps:
                    if m < total - 1e-6:
                        masses.append(m); cuts.append(3)
                c3 += 1
    ms = np.array(masses); cs = np.array(cuts)
    if len(ms) == 0:
        return ms, cs
    o = np.argsort(ms)
    ms = ms[o]; cs = cs[o]
    um = [ms[0]]; uc = [cs[0]]
    for i in range(1, len(ms)):
        if ms[i] - um[-1] > 1e-6:
            um.append(ms[i]); uc.append(cs[i])
        elif cs[i] < uc[-1]:
            uc[-1] = cs[i]
    return np.array(um), np.array(uc)


@njit(cache=True)
def explain(frag_m, frag_c, peaks_mz, peaks_w, shifts, tol_da, tol_ppm, prec_neutral, max_h, h_by_cuts, max_cut):
    """Like fragtool.explain, with several charge carriers (shifts), optional |h| <= #cuts and a cut limit.
    Returns explained weight with <=1 cut (incl. precursor), <=max_cut cuts, #explained."""
    e1 = 0.0; e2 = 0.0; n = 0
    for p in range(len(peaks_mz)):
        mz = peaks_mz[p]
        tol = max(tol_da, mz * tol_ppm * 1e-6)
        best = 0
        for s in range(len(shifts)):
            sh = shifts[s]
            for h in range(-max_h, max_h + 1):
                if abs(prec_neutral + sh + h * 1.00782503207 - mz) <= tol:
                    best = 1
        if best == 0:
            for s in range(len(shifts)):
                sh = shifts[s]
                for h in range(-max_h, max_h + 1):
                    target = mz - sh - h * 1.00782503207
                    lo = np.searchsorted(frag_m, target - tol)
                    hi = np.searchsorted(frag_m, target + tol)
                    for k in range(lo, hi):
                        c = frag_c[k]
                        if c > max_cut:
                            continue
                        if h_by_cuts and abs(h) > c:
                            continue
                        if best == 0 or c < best:
                            best = c
        if best == 1:
            e1 += peaks_w[p]; e2 += peaks_w[p]; n += 1
        elif best >= 2:
            e2 += peaks_w[p]; n += 1
    return e1, e2, n


DEFAULT = dict(max_pairs=600, depth3=False, max_triples=10**9, tol_da=0.005, tol_ppm=10.0, max_h=2, h_by_cuts=False, max_cut=2,
               ipow=0.5, mzpow=0.0, thr=0.01, agg='mean', multi=False)


def prep_spectra(spectra, cfg):
    """spectra: list of (mz, it (max-normalised), adduct) AFTER prep_peaks; applies the stage-2 threshold and weighting."""
    out = []
    for mz, it, add in spectra:
        it32 = np.asarray(it, dtype=np.float32)
        m = it32 >= np.float32(cfg['thr'])   # float32 comparison, as in featurize.stage2 (NumPy 2 weak-scalar rules)
        mz = np.asarray(mz, dtype=np.float64)[m]; it = it32[m].astype(np.float64)
        w = it ** cfg['ipow'] if cfg['ipow'] != 0 else np.ones_like(it)
        if cfg['mzpow']:
            w = w * mz ** cfg['mzpow']
        w = w / max(w.sum(), 1e-12)
        if cfg['multi'] and add in ION_SHIFT_MULTI:
            sh = np.array(ION_SHIFT_MULTI[add], dtype=np.float64)
        else:
            sh = np.array([ION_SHIFT.get(add, PROTON)], dtype=np.float64)
        out.append((mz, w, sh))
    return out


def frag_graph(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() < 2:
        return None
    return mol_graph(mol)


def score(frags, tot, prepped, cfg):
    """frags: (fm, fc) from enumerate_fragments; returns (e1, e2, frac) aggregated over spectra."""
    fm, fc = frags
    if len(fm) == 0:
        return (0.0, 0.0, 0.0)
    vals = []
    for mz, w, sh in prepped:
        if cfg.get('hmask') is not None:
            e1, e2, n = explain_mask(fm, fc, mz, w, sh, cfg['tol_da'], cfg['tol_ppm'], tot, cfg['hmask'])
        else:
            e1, e2, n = explain(fm, fc, mz, w, sh, cfg['tol_da'], cfg['tol_ppm'], tot, cfg['max_h'], cfg['h_by_cuts'], cfg['max_cut'])
        vals.append((e1, e2, n / max(len(mz), 1)))
    v = np.array(vals)
    return tuple(v.mean(0)) if cfg['agg'] == 'mean' else tuple(v.max(0))


@njit(cache=True)
def explain_mask(frag_m, frag_c, peaks_mz, peaks_w, shifts, tol_da, tol_ppm, prec_neutral, allowed):
    """allowed: bool [4, 5]; row 0 = precursor, rows 1..3 = #cuts; columns h = -2..2."""
    e1 = 0.0; e2 = 0.0; n = 0
    for p in range(len(peaks_mz)):
        mz = peaks_mz[p]
        tol = max(tol_da, mz * tol_ppm * 1e-6)
        best = 0
        for s in range(len(shifts)):
            for h in range(-2, 3):
                if allowed[0, h + 2] and abs(prec_neutral + shifts[s] + h * 1.00782503207 - mz) <= tol:
                    best = 1
        if best == 0:
            for s in range(len(shifts)):
                for h in range(-2, 3):
                    target = mz - shifts[s] - h * 1.00782503207
                    lo = np.searchsorted(frag_m, target - tol)
                    hi = np.searchsorted(frag_m, target + tol)
                    for k in range(lo, hi):
                        c = frag_c[k]
                        if c > 3 or not allowed[c, h + 2]:
                            continue
                        if best == 0 or c < best:
                            best = c
        if best == 1:
            e1 += peaks_w[p]; e2 += peaks_w[p]; n += 1
        elif best >= 2:
            e2 += peaks_w[p]; n += 1
    return e1, e2, n


def hmask(pre=(-2, -1, 0, 1, 2), c1=(-2, -1, 0, 1, 2), c2=(-2, -1, 0, 1, 2), c3=()):
    a = np.zeros((4, 5), dtype=np.bool_)
    for row, hs in enumerate((pre, c1, c2, c3)):
        for h in hs:
            a[row, h + 2] = True
    return a
