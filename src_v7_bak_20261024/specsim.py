"""Fast spectral similarity functions (numba). Peaks must be sorted by m/z."""
import numpy as np
from numba import njit


@njit(cache=True)
def _match_pairs(mz1, mz2, tol):
    """All (i,j) with |mz1[i]-mz2[j]|<=tol (two-pointer over sorted arrays)."""
    n1, n2 = len(mz1), len(mz2)
    ii = []; jj = []
    j0 = 0
    for i in range(n1):
        while j0 < n2 and mz2[j0] < mz1[i] - tol:
            j0 += 1
        j = j0
        while j < n2 and mz2[j] <= mz1[i] + tol:
            ii.append(i); jj.append(j)
            j += 1
    return ii, jj


@njit(cache=True)
def cosine_greedy(mz1, w1, mz2, w2, tol):
    """Greedy cosine; w1/w2 are (already transformed) intensities. Returns (score, n_matched)."""
    ii, jj = _match_pairs(mz1, mz2, tol)
    m = len(ii)
    if m == 0:
        return 0.0, 0
    prod = np.empty(m)
    for k in range(m):
        prod[k] = w1[ii[k]] * w2[jj[k]]
    order = np.argsort(-prod)
    used1 = np.zeros(len(mz1), dtype=np.bool_); used2 = np.zeros(len(mz2), dtype=np.bool_)
    s = 0.0; nm = 0
    for k in order:
        a = ii[k]; b = jj[k]
        if not used1[a] and not used2[b]:
            used1[a] = True; used2[b] = True
            s += prod[k]; nm += 1
    n1 = np.sqrt(np.sum(w1 * w1)); n2 = np.sqrt(np.sum(w2 * w2))
    if n1 == 0 or n2 == 0:
        return 0.0, 0
    return s / (n1 * n2), nm


@njit(cache=True)
def _entropy(p):
    s = 0.0
    for x in p:
        if x > 0:
            s -= x * np.log(x)
    return s


@njit(cache=True)
def _weight(p):
    """Entropy-based intensity weighting (Li et al. 2021)."""
    q = p / np.sum(p)
    S = _entropy(q)
    if S < 3.0:
        w = 0.25 + S * 0.25
        q = np.power(q, w)
        q = q / np.sum(q)
    return q


@njit(cache=True)
def entropy_sim(mz1, i1, mz2, i2, tol):
    """Weighted spectral entropy similarity with greedy peak matching. i1/i2 raw (relative) intensities."""
    if len(mz1) == 0 or len(mz2) == 0:
        return 0.0
    p = _weight(i1.astype(np.float64)); q = _weight(i2.astype(np.float64))
    ii, jj = _match_pairs(mz1, mz2, tol)
    m = len(ii)
    if m == 0:
        return 0.0
    prod = np.empty(m)
    for k in range(m):
        prod[k] = p[ii[k]] * q[jj[k]]
    order = np.argsort(-prod)
    used1 = np.zeros(len(mz1), dtype=np.bool_); used2 = np.zeros(len(mz2), dtype=np.bool_)
    # merged spectrum entropy: unmatched peaks keep p/2 and q/2; matched peaks sum
    pm = p / 2.0; qm = q / 2.0
    merged = []
    for k in order:
        a = ii[k]; b = jj[k]
        if not used1[a] and not used2[b]:
            used1[a] = True; used2[b] = True
            merged.append(pm[a] + qm[b])
    for a in range(len(p)):
        if not used1[a]:
            merged.append(pm[a])
    for b in range(len(q)):
        if not used2[b]:
            merged.append(qm[b])
    Sab = _entropy(np.array(merged))
    Sa = _entropy(p); Sb = _entropy(q)
    return 1.0 - (2.0 * Sab - Sa - Sb) / np.log(4.0)


@njit(cache=True)
def match_fracs(mz1, i1, mz2, i2, tol):
    """Fraction of spectrum-1 intensity having a spectrum-2 peak within tol, and the converse (non-exclusive matching)."""
    if len(mz1) == 0 or len(mz2) == 0:
        return 0.0, 0.0
    ii, jj = _match_pairs(mz1, mz2, tol)
    u1 = np.zeros(len(mz1), dtype=np.bool_); u2 = np.zeros(len(mz2), dtype=np.bool_)
    for k in range(len(ii)):
        u1[ii[k]] = True; u2[jj[k]] = True
    s1 = np.sum(i1); s2 = np.sum(i2)
    return (np.sum(i1[u1]) / s1 if s1 > 0 else 0.0), (np.sum(i2[u2]) / s2 if s2 > 0 else 0.0)
