"""Stage-B feature set over the union of top-K DB candidates and generated (novel) candidates.
Only features defined for both kinds of candidate are used; relative features are recomputed within the stage-B set.
Shared by training (train_stageB2.py) and inference (kaggle_infer.py)."""
import numpy as np, pandas as pd

ABS = ['ppm', 'abs_ppm', 'ms_spread', 'k', 'n_cand', 'll_mean', 'll_max', 'll_norm', 'z_mean', 'z_max', 'lib_max', 'lib_same', 'lib_nref',
       'n_sid', 'n_pmid', 'n_syn', 'n_patent', 'n_cid', 'in_pc', 'in_coc', 'in_tr', 'tr_nspec', 'tr_nlib', 'np_likeness', 'coc_annot',
       'n_org', 'n_coll', 'an_max', 'an_wmean', 'an_top1', 'an_sim1', 'an_tmax10', 'f_C', 'f_H', 'f_N', 'f_O', 'f_S', 'f_P', 'f_X',
       'f_rdbe', 'f_HC', 'f_OC', 'f_NC', 'fr_e1', 'fr_e2', 'fr_frac', 'gl_mean', 'gl_max', 'gl_n', 'stageA', 'is_gen',
       'gen_src', 'gen_parent_rank', 'gen_parent_stageA', 'gen_analog_rank', 'gen_analog_sim', 'gen_edit_id', 'pop',
       'an2_max', 'an2_wmean', 'an2_top1', 'an2_sim1', 'an2_tmax10']   # v10: hybrid analogs (featurize.AN2_COLS)
REL = ['z_mean', 'll_mean', 'fr_e1', 'fr_e2', 'an_max', 'an_tmax10', 'gl_mean', 'gl_max', 'pop', 'lib_max', 'an2_max', 'an2_tmax10']
FREL = ['z_mean', 'll_mean', 'fr_e2', 'gl_mean']
# DreaMS-analog features (only for stage-B data built with --dreams; see feature_list)
DRE_ABS = ['dre_max', 'dre_wmean', 'dre_top1', 'dre_sim1', 'dre_tmax10', 'gen_analog_dre']
DRE_REL = ['dre_max', 'dre_tmax10']
# NP-likeness of every candidate (only for stage-B data built on a structure DB with f_npl.npy; see feature_list)
NPL_ABS = ['npl']
NPL_REL = ['npl']
# additional GLACIER similarity measures (only when the GLACIER table has them; see feature_list)
GL2_ABS = ['gl_raw', 'gl_ent', 'gl_rec', 'gl_prec', 'gl_ceb', 'gl_ents']   # v10: + gl_ents (glacier_feat v2)
GL2_REL = ['gl_ent', 'gl_raw', 'gl_ceb', 'gl_ents']


# Tuning candidates S2 (stage-B features): within-formula gaps/ranks (96-97% of class-2 errors are same-formula isomers) and more
# relative columns. Always computed by add_stageB_relative, used only when a ranker was trained with feature_list(s2=True).
S2_FREL = ['stageA', 'pop', 'dre_max', 'an_max', 'npl', 'gl_raw', 'lib_max']
S2_FRK = ['stageA', 'gl_ent']
S2_REL = ['z_max', 'fr_frac', 'gl_rec', 'gl_prec', 'dre_wmean', 'an_wmean']


def _rank_frac(v):
    srt = np.sort(v)
    return (len(v) - np.searchsorted(srt, v, side='right')) / max(len(v), 1)


def add_stageB_relative(q):
    """q: rows of ONE query (DB top-K + generated). Adds b_* relative features."""
    q = q.copy()
    pop = np.log1p(q['n_sid'].astype(float)) + np.log1p(q['n_pmid'].astype(float))
    q['pop'] = q['pop'].fillna(pop) if 'pop' in q else pop
    # generation columns are absent when a query has no generated candidates (e.g. small molecules whose isomers are all known)
    for c in ['is_gen', 'gen_src', 'gen_parent_rank', 'gen_parent_stageA', 'gen_analog_rank', 'gen_analog_sim', 'gen_edit_id',
              'gen_analog_dre']:
        if c not in q:
            q[c] = np.nan
    q['is_gen'] = q['is_gen'].fillna(0.0)
    q['gen_src'] = q['gen_src'].fillna(-1.0)
    q['gen_edit_id'] = q['gen_edit_id'].fillna(-1.0)
    if 'gen_analog_dre' in q:
        q['gen_analog_dre'] = q['gen_analog_dre'].astype(np.float64)
    for c in REL + [c for c in DRE_REL + NPL_REL + GL2_REL if c in q]:
        v = q[c].astype(np.float64).fillna(-1e9).values
        q['b_' + c + '_rk'] = _rank_frac(v)
        q['b_' + c + '_gap'] = q[c].astype(np.float64).values - np.nanmax(q[c].astype(np.float64).values)
    for c in FREL + (['gl_ent'] if 'gl_ent' in q else []):
        q['b_' + c + '_fgap'] = q[c].values - q.groupby('formula_id')[c].transform('max').values
    a = q['stageA'].astype(np.float64)   # scale-free stage-A position among the DB candidates (generated rows: NaN)
    q['b_stageA_z'] = (a - a.mean()) / (a.std() + 1e-6)
    q['b_stageA_rk'] = _rank_frac(a.fillna(-1e9).values)
    if 'p_class1' in q:   # query-level router probability (answer is a library structure) and its candidate-level interactions
        lib = (q['in_tr'].fillna(0).values > 0).astype(float)
        p1 = float(q['p_class1'].iloc[0])
        q['p_class1'] = p1; q['lib_x_p1'] = lib * p1; q['nolib_x_p0'] = (1 - lib) * (1 - p1)
    fg = q.groupby('formula_id')
    for c in S2_FREL:
        if c in q:
            q['b_' + c + '_fgap'] = q[c].astype(np.float64).values - fg[c].transform('max').astype(np.float64).values
    for c in S2_FRK:   # share of same-formula candidates strictly greater (missing values lowest)
        if c in q:
            v = q[c].astype(np.float64).fillna(-1e9)
            q['b_' + c + '_frk'] = (v.groupby(q['formula_id']).rank(ascending=False, method='min').values - 1) / fg['formula_id'].transform('size').values
    q['b_fcount'] = fg['formula_id'].transform('size').astype(np.float64).values
    for c in S2_REL:
        if c in q:
            v = q[c].astype(np.float64)
            q['b_' + c + '_rk'] = _rank_frac(v.fillna(-1e9).values)
            q['b_' + c + '_gap'] = v.values - np.nanmax(v.values) if v.notna().any() else np.nan
    q['b_n_gen'] = float(q.is_gen.sum()); q['b_n'] = float(len(q))
    q['b_n_edit'] = float((q.gen_src == 1).sum())
    return q


def feature_list(dreams=False, npl=False, gl2=False, route=False, s2=False):
    f = ABS + [f'b_{c}_rk' for c in REL] + [f'b_{c}_gap' for c in REL] + [f'b_{c}_fgap' for c in FREL] + ['b_n_gen', 'b_n', 'b_n_edit',
                                                                                                      'b_stageA_z', 'b_stageA_rk']
    if dreams:
        f += DRE_ABS + [f'b_{c}_rk' for c in DRE_REL] + [f'b_{c}_gap' for c in DRE_REL]
    if npl:
        f += NPL_ABS + [f'b_{c}_rk' for c in NPL_REL] + [f'b_{c}_gap' for c in NPL_REL]
    if gl2:
        f += GL2_ABS + [f'b_{c}_rk' for c in GL2_REL] + [f'b_{c}_gap' for c in GL2_REL] + ['b_gl_ent_fgap']
    if route:
        f += ['p_class1', 'lib_x_p1', 'nolib_x_p0']
    if s2:
        ok = lambda c: (c not in ('dre_max', 'dre_wmean') or dreams) and (c != 'npl' or npl) and (c not in ('gl_raw', 'gl_rec', 'gl_prec', 'gl_ent') or gl2)
        f += [f'b_{c}_fgap' for c in S2_FREL if ok(c)] + [f'b_{c}_frk' for c in S2_FRK if ok(c)] + ['b_fcount']
        f += [f'b_{c}_{s}' for c in S2_REL if ok(c) for s in ('rk', 'gap')]
    return f
