"""Fast combinatorial in-silico fragmentation (MetFrag-like) with numba.

For a candidate molecule, enumerate fragments produced by cutting 1 bond (any acyclic bond) or 2 bonds
(acyclic+acyclic, or two bonds of the same ring), compute fragment neutral masses (heavy atoms + attached H),
and explain observed peaks allowing hydrogen shifts. Returns per-candidate explanation features."""
import os
import numpy as np
from numba import njit
from rdkit import Chem
from chem_utils import MONO, ELECTRON

# Fragment-explanation settings. 'v8': peaks >= 1% of the base peak, sqrt-intensity weights, |h| <= 2 hydrogen shifts for every
# fragment. 'f1par' (tuning block F1, adopted for v9): peaks >= 0.2%, weights sqrt(I) * mz^0.5, hydrogen shifts by cut count
# (precursor -2..+2, one cut -1..+1, two cuts -2 or 0). On v8r stage A (paired, NP splits, lockbox excluded): class 2 with obscure
# truths +0.0127 [+0.0035, +0.0210], J_obs +0.0042 (z 2.6), J_tw +0.0040 (z 2.9); all 7 non-default cells of the 2x2x2 screen
# improved obscure class 2. Recorded in the feature config (featurize.feature_config) and adopted from the models at inference.
FRAG_CFGS = {'v8': dict(thr=0.01, mzpow=0.0, hrule='u2'), 'f1par': dict(thr=0.002, mzpow=0.5, hrule='parity')}
FRAG_CFG_NAME = os.environ.get('CASMI_FRAG_CFG', 'f1par')

H = MONO['H']
PROTON = H - ELECTRON


def mol_graph(mol):
    """Arrays for numba: atom masses (incl. implicit H), bond endpoints, ring flags."""
    na = mol.GetNumAtoms()
    am = np.empty(na, dtype=np.float64)
    for a in mol.GetAtoms():
        am[a.GetIdx()] = MONO.get(a.GetSymbol(), 0.0) + a.GetTotalNumHs() * H
    nb = mol.GetNumBonds()
    bu = np.empty(nb, dtype=np.int32); bv = np.empty(nb, dtype=np.int32); ring = np.empty(nb, dtype=np.bool_)
    for b in mol.GetBonds():
        i = b.GetIdx(); bu[i] = b.GetBeginAtomIdx(); bv[i] = b.GetEndAtomIdx(); ring[i] = b.IsInRing()
    # ring membership: for 2-cuts inside rings, pair bonds that share a smallest ring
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
def _components(na, bu, bv, cut1, cut2, am):
    """Union-find over bonds except cut1/cut2; return list of component masses (max 3 comps)."""
    parent = np.arange(na)
    for i in range(len(bu)):
        if i == cut1 or i == cut2:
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
def enumerate_fragments(am, bu, bv, ring, rp, max_pairs):
    """Return sorted unique fragment neutral masses with min #cuts (1 or 2)."""
    na = len(am)
    nb = len(bu)
    masses = []
    cuts = []
    total = am.sum()
    acyc = np.flatnonzero(~ring)
    for i in acyc:
        comps = _components(na, bu, bv, i, -1, am)
        for m in comps:
            if m < total - 1e-6:
                masses.append(m); cuts.append(1)
    # two acyclic cuts
    cnt = 0
    for x in range(len(acyc)):
        for y in range(x + 1, len(acyc)):
            if cnt >= max_pairs:
                break
            comps = _components(na, bu, bv, acyc[x], acyc[y], am)
            for m in comps:
                if m < total - 1e-6:
                    masses.append(m); cuts.append(2)
            cnt += 1
    # ring opening: two bonds in the same ring
    for k in range(rp.shape[0]):
        comps = _components(na, bu, bv, rp[k, 0], rp[k, 1], am)
        for m in comps:
            if m < total - 1e-6:
                masses.append(m); cuts.append(2)
    ms = np.array(masses); cs = np.array(cuts)
    if len(ms) == 0:
        return ms, cs
    o = np.argsort(ms)
    ms = ms[o]; cs = cs[o]
    # unique within 1e-6, keep min cuts
    um = [ms[0]]; uc = [cs[0]]
    for i in range(1, len(ms)):
        if ms[i] - um[-1] > 1e-6:
            um.append(ms[i]); uc.append(cs[i])
        elif cs[i] < uc[-1]:
            uc[-1] = cs[i]
    return np.array(um), np.array(uc)


@njit(cache=True)
def explain(frag_m, frag_c, peaks_mz, peaks_w, ion_shift, tol_da, tol_ppm, prec_neutral, max_h):
    """For each peak, check if (fragment_mass + ion_shift + h*H) matches, h in [-max_h, max_h].
    Also allows the intact precursor (neutral loss of nothing). Returns explained weight (1-cut, any), n explained."""
    e1 = 0.0; e2 = 0.0; n = 0
    for p in range(len(peaks_mz)):
        mz = peaks_mz[p]
        tol = max(tol_da, mz * tol_ppm * 1e-6)
        best = 0
        # precursor ion itself
        for h in range(-max_h, max_h + 1):
            if abs(prec_neutral + ion_shift + h * 1.00782503207 - mz) <= tol:
                best = 1
        if best == 0:
            for h in range(-max_h, max_h + 1):
                target = mz - ion_shift - h * 1.00782503207
                lo = np.searchsorted(frag_m, target - tol)
                hi = np.searchsorted(frag_m, target + tol)
                for k in range(lo, hi):
                    c = frag_c[k]
                    if best == 0 or c < best:
                        best = c
        if best == 1:
            e1 += peaks_w[p]; e2 += peaks_w[p]; n += 1
        elif best == 2:
            e2 += peaks_w[p]; n += 1
    return e1, e2, n


@njit(cache=True)
def explain_mask(frag_m, frag_c, peaks_mz, peaks_w, ion_shift, tol_da, tol_ppm, prec_neutral, allowed):
    """explain() with the allowed hydrogen shifts per fragment kind: allowed bool [3, 5], row 0 = intact precursor, rows 1..2 =
    #cuts, columns h = -2..+2 (identical to fragvar.explain_mask for one charge carrier)."""
    e1 = 0.0; e2 = 0.0; n = 0
    for p in range(len(peaks_mz)):
        mz = peaks_mz[p]
        tol = max(tol_da, mz * tol_ppm * 1e-6)
        best = 0
        for h in range(-2, 3):
            if allowed[0, h + 2] and abs(prec_neutral + ion_shift + h * 1.00782503207 - mz) <= tol:
                best = 1
        if best == 0:
            for h in range(-2, 3):
                target = mz - ion_shift - h * 1.00782503207
                lo = np.searchsorted(frag_m, target - tol)
                hi = np.searchsorted(frag_m, target + tol)
                for k in range(lo, hi):
                    c = frag_c[k]
                    if c > 2 or not allowed[c, h + 2]:
                        continue
                    if best == 0 or c < best:
                        best = c
        if best == 1:
            e1 += peaks_w[p]; e2 += peaks_w[p]; n += 1
        elif best == 2:
            e2 += peaks_w[p]; n += 1
    return e1, e2, n


def _hmask(rule):
    a = np.zeros((3, 5), dtype=np.bool_)
    rows = ((-2, -1, 0, 1, 2), (-1, 0, 1), (-2, 0)) if rule == 'parity' else ((-2, -1, 0, 1, 2),) * 3
    for r, hs in enumerate(rows):
        for h in hs:
            a[r, h + 2] = True
    return a


ION_SHIFT = {  # fragment ion = neutral fragment + shift (main charge carrier of the adduct)
    '[M+H]+': PROTON, '[M+NH4]+': PROTON, '[M-H2O+H]+': PROTON, '[M-2H2O+H]+': PROTON,
    '[M+Na]+': MONO['Na'] - ELECTRON, '[M+K]+': MONO['K'] - ELECTRON,
    '[M-H]-': -PROTON, '[M-H2O-H]-': -PROTON, '[M+CH2O2-H]-': -PROTON, '[M+Cl]-': -PROTON,
}


def frag_features_cfg(smiles_list, spectra, name=None):
    """Fragment features under the configured settings (FRAG_CFG_NAME). spectra: dicts with mz, it (max-normalised), adduct."""
    cfg = FRAG_CFGS[name or FRAG_CFG_NAME]
    fspec = [(s['mz'][s['it'] >= cfg['thr']], s['it'][s['it'] >= cfg['thr']], s['adduct']) for s in spectra]
    return frag_features(smiles_list, fspec, mzpow=cfg['mzpow'], hmask=None if cfg['hrule'] == 'u2' else _hmask(cfg['hrule']))


def frag_features(smiles_list, spectra, max_pairs=600, tol_da=0.005, tol_ppm=10.0, max_h=2, mzpow=0.0, hmask=None):
    """spectra: list of (mz array, rel-intensity array, adduct). Returns array [n_cand, 4]:
    mean over spectra of (explained weight 1-cut, explained weight <=2-cut, frac peaks explained, valid flag); weights sqrt(I)
    (times mz^mzpow when set), normalised per spectrum; hmask (see _hmask) limits hydrogen shifts by fragment kind."""
    out = np.zeros((len(smiles_list), 4), dtype=np.float32)
    prepped = []
    for mz, it, add in spectra:
        mz = np.asarray(mz, dtype=np.float64)
        w = np.asarray(it, dtype=np.float64) ** 0.5 if mzpow else np.sqrt(np.asarray(it, dtype=np.float64))
        if mzpow:
            w = w * mz ** mzpow
        w = w / max(w.sum(), 1e-12)
        prepped.append((mz, w, ION_SHIFT.get(add, PROTON)))
    for ci, s in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(s)
        if mol is None or mol.GetNumAtoms() < 2:
            continue
        am, bu, bv, ring, rp = mol_graph(mol)
        fm, fc = enumerate_fragments(am, bu, bv, ring, rp, max_pairs)
        if len(fm) == 0:
            continue
        tot = am.sum()
        a = b = c = 0.0
        for mz, w, sh in prepped:
            if hmask is None:
                e1, e2, n = explain(fm, fc, mz, w, sh, tol_da, tol_ppm, tot, max_h)
            else:
                e1, e2, n = explain_mask(fm, fc, mz, w, sh, tol_da, tol_ppm, tot, hmask)
            a += e1; b += e2; c += n / max(len(mz), 1)
        k = max(len(prepped), 1)
        out[ci] = (a / k, b / k, c / k, 1.0)
    return out
