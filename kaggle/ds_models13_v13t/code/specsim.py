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


@njit(cache=True)
def hybrid_entropy(mz1, i1, mz2, i2, tol, shift):
    """Weighted spectral entropy similarity where a peak pair matches unshifted or with mz2 shifted by `shift` (the precursor
    difference: fragments that keep the modification), one-to-one greedy by weight product (hybrid / modified analog search).
    Peaks sorted by m/z; i1/i2 raw relative intensities. shift = 0 gives entropy_sim up to the order of tied products."""
    if len(mz1) == 0 or len(mz2) == 0:
        return 0.0
    p = _weight(i1.astype(np.float64)); q = _weight(i2.astype(np.float64))
    ii, jj = _match_pairs(mz1, mz2, tol)
    if shift != 0.0:
        ii2, jj2 = _match_pairs(mz1, mz2 + shift, tol)
        for k in range(len(ii2)):
            ii.append(ii2[k]); jj.append(jj2[k])
    m = len(ii)
    if m == 0:
        return 0.0
    prod = np.empty(m)
    for k in range(m):
        prod[k] = p[ii[k]] * q[jj[k]]
    order = np.argsort(-prod, kind='mergesort')
    used1 = np.zeros(len(mz1), dtype=np.bool_); used2 = np.zeros(len(mz2), dtype=np.bool_)
    merged = []
    for k in order:
        x = ii[k]; y = jj[k]
        if not used1[x] and not used2[y]:
            used1[x] = True; used2[y] = True
            merged.append(p[x] / 2.0 + q[y] / 2.0)
    for x in range(len(p)):
        if not used1[x]:
            merged.append(p[x] / 2.0)
    for y in range(len(q)):
        if not used2[y]:
            merged.append(q[y] / 2.0)
    return 1.0 - (2.0 * _entropy(np.array(merged)) - _entropy(p) - _entropy(q)) / np.log(4.0)


@njit(cache=True)
def hybrid_pool(qmz, qit, qoff, qprec, qpos, pool, lmz, lit, loff, lprec, lpos, tol):
    """Hybrid entropy of every pool library spectrum against the query spectra (flattened: spectrum k = qmz[qoff[k]:qoff[k+1]]),
    maximum over the query spectra of the same polarity. Library spectrum r = lmz[loff[r]:loff[r+1]]."""
    h = np.zeros(len(pool))
    for j in range(len(pool)):
        r = pool[j]
        a = loff[r]; b = loff[r + 1]
        best = 0.0
        for k in range(len(qoff) - 1):
            if qpos[k] != lpos[r]:
                continue
            s = hybrid_entropy(qmz[qoff[k]:qoff[k + 1]], qit[qoff[k]:qoff[k + 1]], lmz[a:b], lit[a:b], tol, qprec[k] - lprec[r])
            if s > best:
                best = s
        h[j] = best
    return h


@njit(cache=True)
def lib_peaks_flat(mz, it, off, spec_idx, prec, cut, thr, kmax):
    """Library spectra for the hybrid analog search, flattened: peaks >= thr below precursor - cut, the kmax most intense (stable
    order among ties), sorted by m/z. Returns (mz, intensity, offsets per library row)."""
    n = len(spec_idx)
    cnt = np.zeros(n + 1, np.int64)
    for r in range(n):
        i = spec_idx[r]; a = off[i]; b = off[i + 1]; c = 0
        for k in range(a, b):
            if it[k] >= thr and mz[k] <= prec[r] - cut:
                c += 1
        cnt[r + 1] = min(c, kmax)
    loff = np.cumsum(cnt)
    lmz = np.empty(loff[-1], np.float64); lit = np.empty(loff[-1], np.float64)
    for r in range(n):
        i = spec_idx[r]; a = off[i]; b = off[i + 1]
        idx = []
        for k in range(a, b):
            if it[k] >= thr and mz[k] <= prec[r] - cut:
                idx.append(k)
        if len(idx) == 0:
            continue
        ix = np.array(idx)
        if len(ix) > kmax:
            o = np.argsort(-it[ix], kind='mergesort')[:kmax]
            ix = np.sort(ix[o])
        s = loff[r]
        for j in range(len(ix)):
            lmz[s + j] = mz[ix[j]]; lit[s + j] = it[ix[j]]
    return lmz, lit, loff
