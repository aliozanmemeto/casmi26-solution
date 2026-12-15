"""Shared helpers for ranker training/evaluation."""
import numpy as np, pandas as pd

NON_FEAT = {'qid', 'db_idx', 'label', 'label_std', 'smiles', 'formula_id', 'truth_in_window', 'fr_ok', 's1', 's1_rk', 's1_z', 'cid', 'cond', 'qkey', 'struct',
            'scoreB', 'score', 'fold'}


def swap_fr(df, spec, key, relative=True):
    """Tuning F1: replace fr_e1/fr_e2/fr_frac of database rows by a patch_frag.py cell ('side.parquet:cell') and recompute their
    within-shortlist gap and rank (featurize.add_stage2 semantics; qf_fr_e2_gap is recomputed by add_query_context_df)."""
    path, cell = spec.split(':')
    cols = [f'{c}__{cell}' for c in ('fr_e1', 'fr_e2', 'fr_frac')]
    side = pd.read_parquet(path, columns=['qid', 'cond', 'db_idx'] + cols)
    df = df.merge(side, on=['qid', 'cond', 'db_idx'], how='left')
    db = df.is_gen.fillna(0).values != 1 if 'is_gen' in df else np.ones(len(df), bool)
    miss = db & df[cols[0]].isna().values
    assert not miss.any(), f'fragment patch lacks {int(miss.sum())} database rows'
    g = df.groupby(key, sort=False); n = g[key].transform('size').clip(lower=1)
    for c, sc in zip(('fr_e1', 'fr_e2', 'fr_frac'), cols):
        df.loc[db, c] = df.loc[db, sc].astype(df[c].dtype)
        if relative and c + '_gap' in df:   # stage-B tables hold only the top rows: their stage-A relatives are not recomputed there
            df[c + '_gap'] = (df[c] - g[c].transform('max')).astype(df[c + '_gap'].dtype)   # same arithmetic dtype as featurize (float32)
            df[c + '_rk'] = (g[c].rank(method='min', ascending=False) - 1) / n
    return df.drop(columns=cols)


def write_fcfg(table_path, cfg):
    """Sidecar <table>.fcfg.json with the feature settings a table was built with (featurize.feature_config + CV-only keys)."""
    import json
    json.dump(cfg, open(table_path.replace('.parquet', '.fcfg.json'), 'w'), indent=1)


def read_fcfg(paths):
    """Feature settings shared by all the given tables (CV-only simulation keys under 'cv' are ignored); fails if they differ."""
    import json, os
    cfgs = []
    for p in paths:
        f = p.replace('.parquet', '.fcfg.json')
        assert os.path.exists(f), f'missing feature config {f} (table built before provenance was recorded?)'
        c = json.load(open(f)); c.pop('cv', None); cfgs.append(c)
    assert all(c == cfgs[0] for c in cfgs), f'tables were built with different feature settings: {cfgs}'
    return cfgs[0]


def struct_fold(structs, folds=5, fold_seed=0):
    """Deterministic fold of each structure (metric IK14 = qid prefix): md5(seed:struct) mod folds. Shared by train_stage1, cv_ranker and
    train_stageB2 so that stacked stages use matching folds whatever queries each script keeps."""
    import hashlib
    return np.array([int(hashlib.md5(f'{fold_seed}:{x}'.encode()).hexdigest()[:8], 16) % folds for x in structs], dtype=np.int64)


def training_hygiene(df, drop_orphans=True, drop_c1_dups=True, log=print):
    """Remove simulated queries that cannot occur in the test or are counted twice (needs qid, cond, label, in_pc, in_coc, in_tr):
    orphans  = C1/C1s/C2 queries whose truth is in neither PubChem nor COCONUT and has no library spectra left (a knockout
               signature: class-2 test molecules are in PubChem/COCONUT by definition);
    C1 dups  = C1/C1s queries whose truth has no library spectra left while the same qid also has a C2 query (identical content).
    Returns the filtered frame."""
    key = df.qid.astype(str) + '|' + df['cond'].astype(str)
    lab = df.label.astype(bool)
    if 'is_gen' in df:   # judge orphans by the DATABASE truth row; generated rows carry all-zero membership flags by construction
        lab &= df.is_gen.fillna(0).values != 1
    t = df[lab]
    tkey = t.qid.astype(str) + '|' + t['cond'].astype(str)
    drop = set()
    if drop_orphans:
        m = t['cond'].isin(['C1', 'C1s', 'C2']) & (t.in_pc.fillna(0) <= 0) & (t.in_coc.fillna(0) <= 0) & (t.in_tr.fillna(0) <= 0)
        orph = set(tkey[m]); drop |= orph
        log(f'hygiene: orphan-truth queries dropped {len(orph)}')
    if drop_c1_dups:
        c2_qids = set(df.qid[df['cond'] == 'C2'])
        m = t['cond'].isin(['C1', 'C1s']) & (t.in_tr.fillna(0) <= 0) & t.qid.isin(c2_qids)
        dup = set(tkey[m]) - drop; drop |= dup
        log(f'hygiene: C1/C1s copies of C2 queries dropped {len(dup)}')
    out = df[~key.isin(drop)]
    log(f'hygiene: queries {key.nunique()} -> {key[~key.isin(drop)].nunique()}')
    return out


def _truth_and_class2(df, key, col):
    """Per query: value of `col` on the database truth row, and whether the query is class-2-like (C2, or C1/C1s whose truth
    has no library spectra left). Generated rows are ignored when present."""
    lab = df.label.astype(bool)
    if 'is_gen' in df:
        lab &= df.is_gen.fillna(0).values != 1
    t = df[lab].groupby(key)
    v = t[col].first()
    cond = df.groupby(key)['cond'].first().reindex(v.index) if 'cond' in df else pd.Series('C2', index=v.index)
    nolib = t['in_tr'].first().reindex(v.index).fillna(0) <= 0 if 'in_tr' in df else pd.Series(False, index=v.index)
    c2 = (cond == 'C2') | (cond.isin(['C1', 'C1s']) & nolib)
    return v, c2


def query_weights(df, key):
    """C2 (no-library) queries are reweighted toward obscure truths (real class-2 molecules have no public spectra,
    hence are rarely famous); C1 queries keep weight 1. Returns a row-aligned weight vector."""
    t, c2 = _truth_and_class2(df, key, 'n_pmid')
    w = pd.Series(1.0, index=t.index)
    w[c2 & (t > 2)] = 0.25
    w[c2 & (t > 20)] = 0.08
    return df[key].map(w).fillna(1.0).values


def query_weights_sid(df, key):
    """Stronger tilt toward obscure class-2 truths (real class-2 molecules have no public spectra): C2 queries weighted by the
    truth's PubChem SID count (<=20: 1, <=100: 0.2, more: 0.05); other conditions keep weight 1."""
    t, c2 = _truth_and_class2(df, key, 'n_sid')
    w = pd.Series(1.0, index=t.index)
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
    t, c2 = _truth_and_class2(df, key, 'n_sid')
    b = pd.cut(t[c2], SID_BINS, labels=False)
    cv = b.value_counts(normalize=True).reindex(range(len(SID_TARGET))).fillna(0).values
    wb = np.where(cv > 0, np.asarray(SID_TARGET) / np.maximum(cv, 1e-9), 0.0)
    wq = pd.Series(wb[b.values], index=b.index)
    wq = (wq / wq.mean()).clip(0.05, 10.0)
    w = pd.Series(1.0, index=t.index); w[wq.index] = wq
    return df[key].map(w).fillna(1.0).values


def query_weights_docshift(df, key, path=None):
    """Importance weights moving the documentation of class-2 truths to the real class-2 population (build_docshift_w.py:
    classifier on the truth's log documentation counts vs COCONUT structures without public spectra, tempered). Applied to
    class-2-like queries and normalised to mean 1 over them; other queries keep weight 1. Struct = qid prefix of the key."""
    import os
    path = path or os.environ.get('CASMI_DOCSHIFT_W', 'work/docshift_w.parquet')
    _, c2 = _truth_and_class2(df, key, 'in_tr')
    ws = pd.read_parquet(path).set_index('struct').w
    st = pd.Series(c2.index.astype(str), index=c2.index).str.split('|').str[0].str.rsplit('_', n=1).str[0]
    wq = st.map(ws).fillna(1.0)
    w = pd.Series(1.0, index=c2.index)
    m = c2.values.astype(bool)
    if m.any():
        w[m] = wq[m] / wq[m].mean()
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


QC_EXTRA = {'qc': ['z_mean', 'z_max', 'fr_e1', 'fr_e2', 'npl', 'w_dre_max'],               # tuning candidates A2 (screening only:
             'qf': ['dre_max', 'dre_tmax10', 'an_tmax10', 'lib_max', 'npl', 'fr_e1', 'z_max']}   # not computed at inference yet)


def add_query_context_df(df, key, extra=()):
    """Vectorized equivalent of featurize.add_query_context over a multi-query table (groups = key). extra: A2 candidate bundles
    ('qc': more within-query gaps/ranks, 'qf': more within-formula gaps and ranks) - screening only, featurize does not compute them."""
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
    if 'qc' in extra:
        for c in QC_EXTRA['qc']:
            if c in df:
                v = df[c].astype('float64')
                df['qcx_' + c + '_gap'] = v - g[c].transform('max')
                df['qcx_' + c + '_rk'] = (g[c].rank(method='min', ascending=False) - 1) / n
    if 'qf' in extra and 'formula_id' in df:
        gf = df.groupby([key, 'formula_id'], sort=False)
        for c in QC_EXTRA['qf']:
            if c in df:
                df['qfx_' + c + '_gap'] = df[c].astype('float64') - gf[c].transform('max')
        nf = gf['formula_id'].transform('size').clip(lower=1)
        for c in ['z_mean', 'dre_max']:
            if c in df:
                df['qfx_' + c + '_rk'] = (gf[c].rank(method='min', ascending=False) - 1) / nf
    return df


# spectra-per-query distribution of the visible test (bins of k: 1, 2, 3-4, >=5), as compare_paired.NS_TARGET
NS_BINS = [0, 1, 2, 4, 1000]
NS_TARGET = np.array([0.138, 0.242, 0.512, 0.108])


def ns_query_factor(df, key):
    """Row-aligned factor moving each condition group's spectra-per-query distribution (column k; C2 vs C1/C1s) to NS_TARGET,
    normalised to mean 1 over queries (review plan #10: training is 30-41% single-spectrum queries vs 13.8% in the test)."""
    q = df.groupby(key, sort=False).agg(k=('k', 'first'), cond=('cond', 'first'))
    b = pd.cut(q.k, NS_BINS, labels=False).fillna(1).astype(int).values
    grp = np.where(q['cond'].astype(str).values == 'C2', 1, 0)
    f = np.ones(len(q))
    for g in (0, 1):
        sel = grp == g
        if not sel.any():
            continue
        cv = np.bincount(b[sel], minlength=len(NS_TARGET)) / sel.sum()
        f[sel] = np.where(cv[b[sel]] > 0, NS_TARGET[b[sel]] / np.maximum(cv[b[sel]], 1e-9), 0.0)
    f = f / max(f.mean(), 1e-9)
    return df[key].map(pd.Series(f, index=q.index)).values
