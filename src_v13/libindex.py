"""Reference spectral library index over train spectra.

- exact structure lookup: candidate ik14 -> reference spectra (for class-1 library matching)
- analog search: sparse binned fragment vectors and neutral-loss vectors -> cosine against all references
  (finds related structures with different precursor masses)."""
import numpy as np, pandas as pd, scipy.sparse as sp

BIN = 0.01
MAXMZ = 1300.0
NB = int(MAXMZ / BIN) + 2


def binned_vector(mz, it, prec=None, nl=False, topn=40, floor=0.01):
    """sqrt-intensity binned vector; if nl, bins of neutral losses (prec - mz)."""
    m = it >= floor
    mz, it = mz[m], it[m]
    if len(mz) > topn:
        idx = np.argsort(-it)[:topn]; mz, it = mz[idx], it[idx]
    x = (prec - mz) if nl else mz
    ok = (x > 0.5) & (x < MAXMZ)
    x, w = x[ok], np.sqrt(it[ok])
    b = np.rint(x / BIN).astype(np.int64)
    if len(b) == 0:
        return b, w
    # merge duplicates
    ub, inv = np.unique(b, return_inverse=True)
    uw = np.zeros(len(ub)); np.add.at(uw, inv, w)
    n = np.sqrt((uw ** 2).sum())
    return ub, uw / max(n, 1e-12)


def build_matrix(spec_list, nl=False):
    """spec_list: iterable of (mz, it, prec). Returns CSR [n_spec, NB] (L2-normalised rows)."""
    indptr = [0]; indices = []; data = []
    for mz, it, prec in spec_list:
        b, w = binned_vector(mz, it, prec, nl=nl)
        indices.append(b); data.append(w); indptr.append(indptr[-1] + len(b))
    indices = np.concatenate(indices) if indices else np.zeros(0, np.int64)
    data = np.concatenate(data) if data else np.zeros(0)
    return sp.csr_matrix((data.astype(np.float32), indices.astype(np.int32), np.asarray(indptr, dtype=np.int64)), shape=(len(indptr) - 1, NB))


def query_vectors(spec_list, nl=False, smear=True):
    """Query vectors, smeared to +-1 neighbouring bins (weight 1) to tolerate bin-edge effects."""
    M = build_matrix(spec_list, nl=nl)
    if smear:
        M = M + _shift(M, 1) + _shift(M, -1)
        M.data = np.minimum(M.data, 1.0)
    return M


def _shift(M, k):
    M = M.tocoo()
    c = M.col + k
    ok = (c >= 0) & (c < M.shape[1])
    return sp.csr_matrix((M.data[ok], (M.row[ok], c[ok])), shape=M.shape)
