"""GLACIER re-rank of database-edit parents (2026-11-01; docs/RESULTS.md 'GLACIER parent feature'). The parent ranker has no forward-model signal. For the ranker's top rows of a molecule, GLACIER predicts each
parent's spectrum; the query is compared with it unshifted and with the parent-to-query mass shift (fragments that keep the edit move by that shift, as modified cosine does on library analogs). A small
LambdaRank model re-orders those rows and the first N become the generator's parents. Separate module: genpool.py stays byte-identical, because its md5 is recorded in the deployed generator config."""
import os, numpy as np, pandas as pd
TOPK = int(os.environ.get('CASMI_PARENT_TOPK', '300'))
FEATS = ['z_oof', 'lrk', 'z_cos', 'z_ent', 'z_hyb', 'z_gain', 'cos', 'ent', 'hyb', 'gain']
# L5p (work/l5p/STAMP_L5P.md md5 05af2dad, sections 2.1-2.5; docs/RESULTS.md 'L5p STAMPED', 2026-11-07 12:51:55 CET): the COCONUT parent
# stratum ON TOP of the deployed TOPK 300, env CASMI_PARENT_ONTOP. This file = kaggle/ds_v13te/parent_rerank.py (d108eeed) with every one of
# its top-level statements unchanged and in its order, plus new statements: the four assignments below, the definitions after rerank(), one
# alias line and the final 'if ONTOP:' block. Unset (or any value but '1'): nothing is rebound, so parent_pool / rerank / similarities / features / _z are
# the deployed functions and the deployed code path runs unchanged (work/l5p/code/ut_ontop.py test A; kernel gate K1). '1': the final block
# binds parent_pool = parent_pool_ontop and rerank = rerank_ontop:
#   parent_pool_ontop  one GP.dbpar_candidates(..., _f64=True) call per molecule. ob = the flag-off TOPK (the deployed arithmetic on the
#                      candidate rows cast to dbpar_candidates' own output dtypes by L5's _cast; C3S exclusion after scoring in CV); then,
#                      inside try, L5's COCONUT stratum (_stratum, 720840f7, unchanged), the hard rank recomputed over K-100 + new rows,
#                      pool = hard <= 400 | in40 | stratum, oc = L5's COC TOPK; added = the rows of oc not in ob. Returned list U1 = ob in
#                      its order, then the added rows sorted by -s (stable). z = (s - mean) / sd with the flag-off pool's statistics. Any
#                      exception inside the try returns ob and counts 'ONTOP failed'.
#   rerank_ontop       sorts the rows by -s (stable) before features() and permutes the similarity columns alike (lrk is a list-position
#                      feature), then runs the deployed rerank(); it also sums each molecule's ONTOP record in the main process.
# At exit the main process prints 'ONTOP: molecules M, rows added A, failed F, wall W s, CPU C s' (molecules that reached rerank()).
# CV harnesses call parent_pool_ontop / parent_pool_cv / rerank_ontop directly (fold, lib_excl, excl_fp, detail); their defaults are the
# inference call. Nothing here is in GEN_MODULES or FEATURE_MODULES.
ONTOP = os.environ.get('CASMI_PARENT_ONTOP', '0') == '1'
COC_K = 100   # stratum rows per window (PR-1 step 2, L5 720840f7)
_MAIN_PID = os.getpid()
_ON = {'mol': 0, 'rows': 0, 'failed': 0, 'wall': 0.0, 'cpu': 0.0}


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


# ------------------------------------------------- L5p: new definitions (used only through the calls named above) -------------------------------------------------

class _Rows(list):
    """parent_pool_ontop output: a plain list to every reader, carrying the molecule's ONTOP record (rows added, wall s, CPU s, failed 0/1) from the
    pool worker to the main process (pickled with the list, as L5's COCSTRAT timing)."""
    ontop = None


def _zstats(x):
    """mean and SD + 1e-6 of the finite entries, dtype kept: exactly genpool._zf's statistics."""
    ok = np.isfinite(x)
    return x[ok].mean(), x[ok].std() + 1e-6


def _stratum(GP, M, ref_smiles, n_ref_a, enc_lp, spectra, C64, lib_excl, excl_fp, ppm=10.0):
    """New candidate rows of the COCONUT stratum (raw and K-100-normalised features, as dbpar_candidates computes them) and the db_rows of every stratum row."""
    from fingerprints import mol_from_smiles, maccs_bits, fp_bits, MORGAN_BITS, _morgan
    DB = GP.R['DB']; TFM = GP._TFM; PC = GP._PC
    pm = [mol_from_smiles(x) for x in ref_smiles]
    refs = [m for m in pm if m is not None]
    nA = sum(m is not None for m in pm[:int(n_ref_a)])
    rmac = np.stack([np.packbits(maccs_bits(m)) for m in refs])
    nr = PC[rmac].sum(1)
    rmor64 = np.stack([np.packbits(_morgan.GetFingerprintAsNumPy(m).astype(bool)) for m in refs]).view(np.uint64)
    lp, ln = enc_lp
    mlp = lp[:, -167:].mean(0); mln = ln[:, -167:].mean(0)
    edits = [(n_, sg, sg * d) for n_, d in TFM.DELTA.items() for sg in (1, -1)] + [('H2', 1, TFM.DELTA_H2), ('H2', -1, -TFM.DELTA_H2)]
    eid = {n_: i for i, n_ in enumerate(list(TFM.DELTA) + ['H2'])}
    have = set(int(j) for j in C64['db_row'].values)
    strat, new = set(), {}
    for name, sg, dm in edits:
        lo, hi = DB.window(M - dm, ppm)
        if hi <= lo:
            continue
        mac = np.asarray(DB.maccs[lo:hi])
        jx = GP._window_rows(lo, hi, lib_excl)   # GEN_C3_HIDDEN rows absent from a CV task's database (None at inference)
        if jx is not None:
            if not len(jx):
                continue
            mac = mac[jx]
        ic = np.asarray(DB.f['in_coc'][lo:hi]) > 0
        if jx is not None:
            ic = ic[jx]
        if not ic.any():
            continue
        inter = PC[mac[:, None, :] & rmac[None, :, :]].sum(2)
        uni = PC[mac].sum(1)[:, None] + nr[None, :] - inter
        sim = (inter / np.maximum(uni, 1)).max(1)
        order = np.argsort(-sim, kind='stable')
        oc = order[ic[order]][:COC_K]
        pos = np.empty(len(order), np.int64); pos[order] = np.arange(len(order))
        sup = 0.0
        if sg > 0 and name != 'H2':   # neutral-loss support, as dbpar_candidates
            sup = max((float(np.asarray(s['it'])[np.abs(np.asarray(s['mz']) - (s['prec'] - dm)) <= s['prec'] * 15e-6 + 0.002].max(initial=0.0))
                       for s in (spectra or [])), default=0.0)
        lw = float(np.log(len(mac)))
        tn = [t for t in oc if (lo + int(t if jx is None else jx[t])) not in have and (lo + int(t if jx is None else jx[t])) not in new]
        mll = None
        if tn:
            bits = np.unpackbits(mac[np.asarray(tn, np.int64)], axis=1)[:, :167].astype(np.float32)
            mll = bits @ mlp + (1 - bits) @ mln
        k_ = 0
        for t in oc:
            j = lo + int(t if jx is None else jx[t])
            strat.add(j)
            if j in have or j in new:
                continue
            new[j] = (float(sim[t]), int(pos[t]), lw, eid[name], sg, float(dm), sup, float(mll[k_])); k_ += 1
    if not new:
        return None, np.array(sorted(strat), np.int64)
    rows = np.array(sorted(new), np.int64)
    smis = DB.smiles(rows)
    maccs_st = np.asarray(DB.maccs[rows])
    kept, ksmi, heavy, fb = [], [], [], []
    for i, smi in enumerate(smis):
        m = mol_from_smiles(smi)
        if m is None:
            continue
        kept.append(i); ksmi.append(smi); heavy.append(m.GetNumHeavyAtoms())
        fb.append(fp_bits(m, np.unpackbits(maccs_st[i])[:167]))
    if not kept:
        return None, np.array(sorted(strat), np.int64)
    jj = rows[np.asarray(kept, np.int64)]; n = len(jj)
    fb = np.stack(fb)
    mor64 = np.ascontiguousarray(np.packbits(fb[:, :MORGAN_BITS].astype(bool), axis=1)).view(np.uint64)
    T = np.empty((n, len(refs)))
    for k in range(len(refs)):
        a_, u_ = GP._bitcount_rows(mor64, rmor64[k])
        T[:, k] = a_ / np.maximum(u_, 1)
    ll = np.empty(n, np.float32); nb = lp.shape[1]
    for c0 in range(0, n, 2048):
        b = fb[c0:c0 + 2048, :nb].astype(np.float32)
        ll[c0:c0 + 2048] = (b @ lp.T + (1 - b) @ ln.T).mean(1)
    vals = [new[int(j)] for j in jj]
    mor_max = T.max(1)
    ft = {'maccs_sim': np.array([v[0] for v in vals], np.float64), 'maccs_rk': np.array([v[1] for v in vals], np.int64),
          'log_win': np.array([v[2] for v in vals], np.float64), 'edit_id': np.array([v[3] for v in vals], np.int64),
          'edit_sign': np.array([v[4] for v in vals], np.int64), 'edit_dm': np.array([v[5] for v in vals], np.float64),
          'nl_sup': np.array([v[6] for v in vals], np.float64), 'mll': np.array([v[7] for v in vals], np.float64)}
    m_, s_ = _zstats(C64['mll'].to_numpy()); ft['mll_z'] = (ft['mll'] - m_) / s_                 # K-100 statistics
    ft['mor_max'] = mor_max
    ft['mor_mean3'] = np.sort(T, axis=1)[:, -3:].mean(1)
    ft['mor_A1'] = T[:, 0] if nA else np.full(n, np.nan)
    ft['mor_an1'] = T[:, nA] if T.shape[1] > nA else np.full(n, np.nan)
    m_, s_ = _zstats(C64['mor_max'].to_numpy()); ft['mor_z'] = (mor_max - m_) / s_
    ft['n_heavy'] = np.asarray(heavy, np.int64)
    for k in GP._DBPAR_DBF:
        ft[k] = np.asarray(DB.f[k][jj], np.float64)
    if (ft['in_tr'] > 0).any():   # library membership as dbpar_candidates (spectra left after the task's exclusions; full count)
        LIB = GP.R['LIB']
        for i in np.flatnonzero(ft['in_tr'] > 0):
            ik = DB.ik14[jj[i]].decode()
            nrem = LIB.remaining(ik, exclude_rows=lib_excl)[0]
            ft['in_tr'][i] = float(nrem > 0); ft['tr_nlib'][i] = float(LIB.remaining(ik)[1]) if nrem > 0 else 0.0
    for k in GP._DBPAR_LOG:
        ft[k] = np.log1p(np.clip(ft[k], 0, None))
    ft['ll'] = ll
    l100 = C64['ll'].to_numpy(); m_, s_ = _zstats(l100); ft['ll_z'] = (ll - m_) / s_
    n100 = len(l100); ft['ll_rk'] = np.minimum(1.0, (n100 - np.searchsorted(np.sort(l100.astype(np.float64)), ll.astype(np.float64), side='right') + 1) / n100)
    ft['simll'] = np.full(n, np.nan)
    excl = np.zeros(n, bool)
    if excl_fp is not None:
        e64 = np.packbits(np.asarray(excl_fp, bool)).view(np.uint64)
        a_, u_ = GP._bitcount_rows(mor64, e64)
        excl = a_ >= 0.7 * np.maximum(u_, 1)
    out = pd.DataFrame({'db_row': jj, 'smiles': ksmi})
    for k in GP.DBPAR_FEATS:
        out[k] = ft[k]
    out['in40'] = False
    out['excl'] = excl
    return out, np.array(sorted(strat), np.int64)


def _cast(df, GP):
    """dbpar_candidates' output dtypes (int32 for DBPAR_INT, float32 otherwise) from its _f64 frame: the same values the deployed call returns."""
    out = df[['db_row', 'smiles']].copy()
    for k in GP.DBPAR_FEATS:
        out[k] = df[k].to_numpy().astype(np.int32 if k in GP.DBPAR_INT else np.float32)
    for k in ('in40', 'excl'):
        out[k] = df[k].to_numpy()
    return out


def u1_added(ob_key, oc_key, oc_s):
    """U1's added rows (stamp 2.2): positions into oc of the rows whose key (db_row) is not in ob, sorted by -s (stable). The returned list is ob in
    its order, then oc[u1_added(...)]. Shared by parent_pool_ontop and harnesses that build U1 from stored ob / oc lists."""
    a = np.flatnonzero(~np.isin(np.asarray(oc_key), np.asarray(ob_key)))
    return a[np.argsort(-np.asarray(oc_s, np.float64)[a], kind='stable')]


def parent_pool_ontop(GP, M, ref_smiles, n_ref_a, enc_lp, spectra, topk=TOPK, fold=None, lib_excl=None, excl_fp=None, detail=False):
    """L5p parent pool U1 (stamp 2.1-2.4). Returns a _Rows list of (smiles, z, s, mono): ob = the flag-off TOPK in its order, then the rows of L5's
    COC TOPK that ob lacks, sorted by -s (stable). Defaults = the inference call (fold None: ranker 'all'; no exclusions).
    fold / lib_excl / excl_fp (CV only): the task's fold model, the library rows it hides (GEN_C3_HIDDEN) and the C3S strict exclusion (after scoring).
    detail (CV only): also return a dict (n_ob = len(ob): rows[:n_ob] is the flag-off TOPK; per returned row db_row / strat / new; oc_db_row = L5's
    COC TOPK in its order; the flag-off pool's rows, s and z; counts; timers; failed). detail='full' adds the union frame with pool flags, s and z."""
    import time
    C64 = GP.dbpar_candidates(M, ref_smiles, n_ref_a, enc_lp, spectra, excl_fp=excl_fp, ppm=10.0, lib_excl=lib_excl, _f64=True)   # the one candidate call
    if C64 is None or not len(C64):
        return ([], None) if detail else []
    w0, c0 = time.perf_counter(), time.process_time()
    # ob: the flag-off TOPK. dbpar_candidates' rows (ascending db_row) cast to its own output dtypes; the flag-off pool scored and cut with the
    # deployed arithmetic, so (smiles, z, s, mono, order) are the flag-off parent_pool's (gate M3)
    base = C64['pool'].to_numpy()
    K = _cast(C64, GP)
    P = K[base]
    s0 = GP.dbpar_score(P, fold); z0 = GP._zf(np.asarray(s0, np.float64))
    if excl_fp is None:
        ob = np.argsort(-s0, kind='stable')[:topk]
    else:   # C3S (CV): strict exclusion after scoring, z over the full flag-off pool, as genpool._db_edit_parents_lgb
        ok = np.flatnonzero(~P['excl'].values); ob = ok[np.argsort(-s0[ok], kind='stable')][:topk]
    smP = P['smiles'].values; drP = P['db_row'].values.astype(np.int64); monoP = np.asarray(GP.R['DB'].mono[drP])
    rows = _Rows((smP[i], float(z0[i]), float(s0[i]), float(monoP[i])) for i in ob)
    n_x, failed, err, inf = 0, 0, '', {}
    try:   # the ONTOP branch: any exception leaves this molecule on ob (the flag-off result) and counts 'ONTOP failed' (stamp 2.4)
        NEW, sdr = _stratum(GP, M, ref_smiles, n_ref_a, enc_lp, spectra, C64, lib_excl, excl_fp)
        K['pool0'] = base; K['new'] = False
        # hard rank over every candidate row (K-100 rows: dbpar_candidates' own z arrays; new rows: K-100 statistics), rows in db_row order (L5 720840f7)
        hz = {c: C64[c].to_numpy() for c in ('mor_z', 'll_z', 'simll')}
        if NEW is not None:
            N_ = _cast(NEW, GP); N_['pool0'] = False; N_['new'] = True
            U = pd.concat([K, N_], ignore_index=True)
            hz = {c: np.concatenate([hz[c].astype(np.float64), NEW[c].to_numpy().astype(np.float64)]) for c in hz}
        else:
            U = K
        o_ = np.argsort(U['db_row'].to_numpy(), kind='stable'); U = U.iloc[o_].reset_index(drop=True); hz = {c: np.asarray(v, np.float64)[o_] for c, v in hz.items()}
        hard = np.minimum(np.minimum(GP._rank_first_desc(hz['mor_z']), GP._rank_first_desc(hz['ll_z'])), GP._rank_first_desc(hz['simll']))
        strat = np.isin(U['db_row'].to_numpy(), sdr)
        pool = (hard <= GP.DBPAR_POOL) | U['in40'].to_numpy() | strat
        need = pool | U['pool0'].to_numpy()                      # the flag-off pool rows are scored too (their scores give the z statistics)
        S = U[need].reset_index(drop=True); pool_s = pool[need]; strat_s = strat[need]
        b0 = S['pool0'].to_numpy()                                # the flag-off pool, in its own (db_row) order = P's order
        dS = S['db_row'].values.astype(np.int64)
        if not np.array_equal(dS[b0], drP):
            raise AssertionError('flag-off pool rows out of db_row order in the union')
        s = np.empty(len(S), np.float64); s[b0] = s0             # LightGBM scores each row on its own: the flag-off rows keep s0
        if (~b0).any():
            s[~b0] = GP.dbpar_score(S[~b0], fold)
        mu, sd = _zstats(np.asarray(s0, np.float64))              # the flag-off pool's statistics (PR-1 step 5)
        z = (s - mu) / sd
        idx = np.flatnonzero(pool_s)
        if excl_fp is not None:   # C3S: strict exclusion after scoring
            idx = idx[~S['excl'].to_numpy()[idx]]
        oc = idx[np.argsort(-s[idx], kind='stable')][:topk]       # L5's COC TOPK
        add = oc[u1_added(drP[ob], dS[oc], s[oc])]                # the rows of oc that are not in ob, sorted by -s (stable)
        smS = S['smiles'].values; monoA = np.asarray(GP.R['DB'].mono[dS[add]])
        rows.extend((smS[i], float(z[i]), float(s[i]), float(monoA[k])) for k, i in enumerate(add))
        n_x = len(add)
        if detail:
            nw = S['new'].to_numpy()
            inf = dict(db_row=np.concatenate([drP[ob], dS[add]]), strat=np.concatenate([np.zeros(len(ob), bool), strat_s[add]]),
                       new=np.concatenate([np.zeros(len(ob), bool), nw[add]]), oc_db_row=dS[oc], oc_s=s[oc], oc_z=z[oc], oc_strat=strat_s[oc],
                       oc_new=nw[oc], mu=float(mu), sd=float(sd), n_cand=len(U), n_pool=int(pool_s.sum()), n_new=int(nw[pool_s].sum()),
                       n_strat=int(strat.sum()), n_add=0 if NEW is None else len(NEW))
            if detail == 'full':   # tests: every candidate row with its pool flags, scores (NaN when unscored) and z
                F = U.copy(); F['pool'] = pool; F['strat'] = strat; F['s'] = np.nan; F['z'] = np.nan
                F.loc[need, 's'] = s; F.loc[need, 'z'] = z; inf['frame'] = F
    except Exception as e:
        del rows[len(ob):]; n_x, failed, err = 0, 1, f'{type(e).__name__} {str(e)[:200]}'
        print(f'ONTOP failed (molecule keeps the flag-off pool): {err}', flush=True)
    t_w, t_c = time.perf_counter() - w0, time.process_time() - c0
    rows.ontop = (n_x, t_w, t_c, failed)   # rows added on top of the flag-off TOPK (the 'rows added' of the exit line), wall s, CPU s, failed
    if not detail:
        return rows
    info = dict(n_ob=len(ob), db_row=drP[ob], strat=np.zeros(len(ob), bool), new=np.zeros(len(ob), bool), base_db_row=drP,
                base_s=np.asarray(s0, np.float64), base_z=np.asarray(z0, np.float64), n_cand0=len(C64), n_pool0=int(base.sum()), n_x=n_x,
                t_wall=t_w, t_cpu=t_c, failed=failed, err=err)
    if not failed:
        info.update(inf)
    return rows, info


def parent_pool_cv(GP, M, ref_smiles, n_ref_a, enc_lp, spectra, topk=TOPK, fold=None, lib_excl=None, excl_fp=None, detail=False):
    """The flag-off parent pool with the CV arguments (L5 720840f7's flag-off branch): the reference of gate M3 in CV (C3S: strict exclusion after
    scoring, z over the full pool). With the default arguments its rows equal the deployed parent_pool's."""
    C = GP.dbpar_candidates(M, ref_smiles, n_ref_a, enc_lp, spectra, excl_fp=excl_fp, ppm=10.0, lib_excl=lib_excl)
    if C is None or not len(C):
        return ([], None) if detail else []
    P = C[C['pool'].values]
    s = GP.dbpar_score(P, fold); z = GP._zf(np.asarray(s, np.float64))
    if excl_fp is None:
        o = np.argsort(-s, kind='stable')[:topk]
    else:
        ok = np.flatnonzero(~P['excl'].values); o = ok[np.argsort(-s[ok], kind='stable')][:topk]
    sm = P['smiles'].values; mono = np.asarray(GP.R['DB'].mono[P['db_row'].values.astype(np.int64)])
    rows = [(sm[i], float(z[i]), float(s[i]), float(mono[i])) for i in o]
    if not detail:
        return rows
    dr = P['db_row'].values.astype(np.int64)
    return rows, dict(db_row=dr[o], n_cand=len(C), n_pool=len(P), base_db_row=dr, base_s=np.asarray(s, np.float64), base_z=np.asarray(z, np.float64))


def rerank_ontop(model, rows, sim, n):
    """L5p re-rank (stamp 2.3): the rows sorted by the ranker score -s (stable) and the similarity columns permuted alike, then the deployed
    rerank() (lrk = log list position, as in its TOPK-300 training pools). A no-op permutation on a list already in -s order (the deployed list,
    or ob alone). Sums the molecule's ONTOP record (parent_pool_ontop) for the exit line."""
    cs = getattr(rows, 'ontop', None)
    if cs is not None:
        _ON['mol'] += 1; _ON['rows'] += int(cs[0]); _ON['wall'] += float(cs[1]); _ON['cpu'] += float(cs[2]); _ON['failed'] += int(cs[3])
    o = np.argsort(-np.array([r[2] for r in rows], np.float64), kind='stable')
    return _rerank0(model, [rows[i] for i in o], np.asarray(sim)[:, o], n)


def _ontop_report():
    if os.getpid() == _MAIN_PID and _ON['mol']:
        print(f"ONTOP: molecules {_ON['mol']}, rows added {_ON['rows']}, failed {_ON['failed']}, wall {_ON['wall']:.1f} s, CPU {_ON['cpu']:.1f} s", flush=True)


_parent_pool0, _rerank0 = parent_pool, rerank   # the deployed functions
if ONTOP:
    parent_pool, rerank = parent_pool_ontop, rerank_ontop
    import atexit
    atexit.register(_ontop_report)
