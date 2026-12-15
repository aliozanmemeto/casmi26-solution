"""Shared helpers for ranker training/evaluation."""
import numpy as np, pandas as pd

NON_FEAT = {'qid', 'db_idx', 'label', 'label_std', 'smiles', 'formula_id', 'truth_in_window', 'fr_ok', 's1', 'cid', 'cond', 'qkey', 'struct',
            'scoreB', 'score', 'fold'}


def query_weights(df, key):
    """C2 (no-library) queries are reweighted toward obscure truths (real class-2 molecules have no public spectra,
    hence are rarely famous); C1 queries keep weight 1. Returns a row-aligned weight vector."""
    t = df[df.label].groupby(key).n_pmid.first()
    w = pd.Series(1.0, index=t.index)
    cond = df.groupby(key)['cond'].first() if 'cond' in df else pd.Series('C2', index=t.index)
    c2 = cond.reindex(t.index) == 'C2'
    w[c2 & (t > 2)] = 0.25
    w[c2 & (t > 20)] = 0.08
    return df[key].map(w).fillna(1.0).values


def query_weights_sid(df, key):
    """Stronger tilt toward obscure class-2 truths (real class-2 molecules have no public spectra): C2 queries weighted by the
    truth's PubChem SID count (<=20: 1, <=100: 0.2, more: 0.05); other conditions keep weight 1."""
    t = df[df.label].groupby(key).n_sid.first()
    w = pd.Series(1.0, index=t.index)
    cond = df.groupby(key)['cond'].first() if 'cond' in df else pd.Series('C2', index=t.index)
    c2 = cond.reindex(t.index) == 'C2'
    w[c2 & (t > 20)] = 0.2
    w[c2 & (t > 100)] = 0.05
    return df[key].map(w).fillna(1.0).values


# Truth popularity (PubChem SID) bins and the share of COCONUT structures without training spectra (157-1159 Da) in each:
# the expected popularity mix of real class-2 molecules, which by definition have no public spectra.
SID_BINS = [-1, 2, 5, 10, 20, 50, 100, 1e12]
SID_TARGET = [0.089, 0.240, 0.223, 0.233, 0.158, 0.036, 0.021]


def query_weights_target(df, key):
    """Importance weights moving the C2 truth-popularity mix to SID_TARGET (w = target share / CV share of the truth's SID bin,
    normalised to mean 1 over C2 queries, clipped to [0.05, 10]); other conditions keep weight 1."""
    t = df[df.label].groupby(key).n_sid.first()
    cond = df.groupby(key)['cond'].first().reindex(t.index) if 'cond' in df else pd.Series('C2', index=t.index)
    c2 = cond == 'C2'
    b = pd.cut(t[c2], SID_BINS, labels=False)
    cv = b.value_counts(normalize=True).reindex(range(len(SID_TARGET))).fillna(0).values
    wb = np.where(cv > 0, np.asarray(SID_TARGET) / np.maximum(cv, 1e-9), 0.0)
    wq = pd.Series(wb[b.values], index=b.index)
    wq = (wq / wq.mean()).clip(0.05, 10.0)
    w = pd.Series(1.0, index=t.index); w[wq.index] = wq
    return df[key].map(w).fillna(1.0).values


def _split_map():
    qm = {}
    for qf in ['work/queries_H.parquet', 'work/queries_R.parquet']:
        qq = pd.read_parquet(qf, columns=['qid', 'split']); qm.update(dict(zip(qq.qid, qq.split)))
    return qm


def mrr_table(d, score_cols, k=25):
    """MRR@k per (cond, split) for several score columns; queries without the truth count as 0."""
    qm = _split_map()
    rows = []
    for qk, g in d.groupby('qkey', sort=False):
        r = {'cond': g['cond'].iloc[0], 'split': qm.get(g.qid.iloc[0], '?')}
        t_pmid = g.loc[g.label, 'n_pmid']
        r['lowpop'] = bool(len(t_pmid) and t_pmid.iloc[0] <= 2)
        for c in score_cols:
            if not g.label.any():
                r[c] = 0.0; continue
            s = g[c].values; t = s[g.label.values].max(); rank = 1 + (s > t).sum()
            r[c] = 1.0 / rank if rank <= k else 0.0
        rows.append(r)
    res = pd.DataFrame(rows)
    out = res.groupby(['cond', 'split'])[score_cols].mean().round(4)
    out['n'] = res.groupby(['cond', 'split']).size()
    low = res[res.lowpop].groupby(['cond', 'split'])[score_cols].mean().round(4)
    low.columns = [c + '_lowpop' for c in low.columns]
    return out.join(low)


def add_query_context_df(df, key):
    """Vectorized equivalent of featurize.add_query_context over a multi-query table (groups = key)."""
    g = df.groupby(key, sort=False)
    n = g[key].transform('size').clip(lower=1)
    for c in ['lib_max', 'an_max', 'an_tmax10', 'll_mean', 'n_pmid', 'n_sid', 'dre_max', 'dre_tmax10']:
        if c not in df:
            continue
        v = df[c].astype('float64')
        df['qc_' + c + '_gap'] = v - g[c].transform('max')
        # fraction of candidates with a strictly greater value (tie-aware; matches featurize.add_query_context)
        df['qc_' + c + '_rk'] = (g[c].rank(method='min', ascending=False) - 1) / n
    df['qc_lib_top'] = g['lib_max'].transform('max')
    df['qc_n_lib'] = (df['lib_max'] > 0.5).groupby(df[key]).transform('sum').astype('float64')
    df['qc_n_coc'] = g['in_coc'].transform('sum').astype('float64')
    df['qc_frac_coc'] = df['qc_n_coc'] / n
    if 'formula_id' in df:
        gf = df.groupby([key, 'formula_id'], sort=False)
        for c in ['z_mean', 'll_mean', 'fr_e2', 'an_max']:
            if c in df:
                df['qf_' + c + '_gap'] = df[c] - gf[c].transform('max')
        df['qf_n_same'] = gf['formula_id'].transform('size').astype('float64')
    return df
