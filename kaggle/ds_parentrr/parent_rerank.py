"""GLACIER re-rank of database-edit parents (2026-11-01; docs/RESULTS.md 'GLACIER parent feature'). The parent ranker has no forward-model signal. For the ranker's top rows of a molecule, GLACIER predicts each
parent's spectrum; the query is compared with it unshifted and with the parent-to-query mass shift (fragments that keep the edit move by that shift, as modified cosine does on library analogs). A small
LambdaRank model re-orders those rows and the first N become the generator's parents. Separate module: genpool.py stays byte-identical, because its md5 is recorded in the deployed generator config."""
import os, numpy as np, pandas as pd
TOPK = int(os.environ.get('CASMI_PARENT_TOPK', '300'))
FEATS = ['z_oof', 'lrk', 'z_cos', 'z_ent', 'z_hyb', 'z_gain', 'cos', 'ent', 'hyb', 'gain']


def parent_pool(GP, M, ref_smiles, n_ref_a, enc_lp, spectra, topk=TOPK):
    """Top rows by the all-task parent ranker: the deployed selection of genpool._db_edit_parents_lgb with N_DBPAR replaced by topk (fold None, no exclusion, as at inference). Returns (smiles, z, s, mono)."""
    C = GP.dbpar_candidates(M, ref_smiles, n_ref_a, enc_lp, spectra, ppm=10.0)
    if C is None or not len(C):
        return []
    P = C[C['pool'].values]
    s = GP.dbpar_score(P, None); z = GP._zf(np.asarray(s, np.float64)); o = np.argsort(-s, kind='stable')[:topk]
    sm = P['smiles'].values; mono = np.asarray(GP.R['DB'].mono[P['db_row'].values.astype(np.int64)])
    return [(sm[i], float(z[i]), float(s[i]), float(mono[i])) for i in o]


def _z(x):
    x = np.asarray(x, np.float64); m = np.isfinite(x)
    if m.sum() < 2:
        return np.zeros(len(x))
    sd = x[m].std(ddof=1); sd = sd if sd > 0 else 1.0
    return np.where(m, (x - x[m].mean()) / sd, 0.0)


def similarities(qkey, spectra, smiles, dm, pred):
    """Mean over spectra of cosine, entropy and shifted entropy between the query and each predicted parent, exactly as work/pg_1101/parent_gl.py."""
    from glacier_feat import coalesce, merge_avg
    from specsim import cosine_greedy, entropy_sim, hybrid_entropy
    n = len(smiles); A = np.full((3, n, max(len(spectra), 1)), np.nan)
    for si, s in enumerate(spectra):
        keep = np.asarray(s['it']) >= .005; qmz = np.asarray(s['mz'])[keep]; qw = np.sqrt(np.asarray(s['it'])[keep].astype(np.float64))
        if not len(qmz):
            continue
        for ci in range(n):
            p_ = [pred.get(f'{qkey}|{si}|{ci}|{float(ce)}') for ce in (s.get('ce') or [30.0])]
            p_ = [coalesce(x[0], np.clip(x[1], 0, None)) for x in p_ if x is not None]
            if not p_:
                continue
            pm, pw = merge_avg(p_) if len(p_) > 1 else p_[0]
            if not len(pm) or pw.sum() <= 0:
                continue
            A[0, ci, si] = cosine_greedy(qmz, qw, pm, pw, .01)[0]; A[1, ci, si] = entropy_sim(qmz, qw, pm, pw, .01); A[2, ci, si] = hybrid_entropy(qmz, qw, pm, pw, .01, float(dm[ci]))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return np.nanmean(A, 2)


def features(s, sim):
    """Model inputs of one molecule. s: ranker scores, in ranker order; sim: [cos, ent, hyb] x rows."""
    cos, ent, hyb = sim; gain = hyb - ent; lrk = np.log(np.arange(1, len(s) + 1, dtype=np.float64))
    return np.column_stack([_z(s), lrk, _z(cos), _z(ent), _z(hyb), _z(gain), cos, ent, hyb, gain])


def rerank(model, rows, sim, n):
    """rows: parent_pool output. Returns the first n as genpool expects, (smiles, z). z stays the ranker's value, so the frozen stage B sees its usual scale; the order is the new one."""
    X = features(np.array([r[2] for r in rows]), sim).astype(np.float32); o = np.argsort(-model.predict(X, num_threads=1), kind='stable')[:n]
    return [(rows[i][0], rows[i][1]) for i in o]
