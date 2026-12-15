"""Per-query candidate featurization shared by local validation (run_features.py) and Kaggle inference (kaggle_infer.py)."""
import os, json
import numpy as np, pandas as pd, scipy.sparse as sp, torch, torch.nn.functional as F
from structdb import StructDB
from pipeline import prep_peaks, consensus_mass, cand_fps, formula_feats, FORMULA_COLS, Library, PPM
from encoder_model import batch_from_peaks, encode_spectra, N_FP
from libindex import query_vectors
import fragtool
from fragtool import frag_features_cfg
from specsim import hybrid_pool, lib_peaks_flat

FEAT_KEYS = ['n_sid', 'n_pmid', 'n_syn', 'n_patent', 'n_cid', 'in_pc', 'in_coc', 'in_tr', 'tr_nspec', 'tr_nlib', 'tr_e180',
             'np_likeness', 'coc_annot', 'n_org', 'n_coll']
R = {}  # global resources (populated by load_resources before forking workers)


def load_resources(W, D_structdb):
    R['DB'] = StructDB(D_structdb)
    R['LIB'] = Library(W)
    # library x bin matrices, stored transposed (bins x library) once: same products as Q @ M.T, ~30x faster, no per-call copy
    R['MFT'] = sp.load_npz(f'{W}/lib_frag.npz').T.tocsr(); R['MNT'] = sp.load_npz(f'{W}/lib_nl.npz').T.tocsr()
    ds = R['LIB'].ds
    R['LIB_POS'] = ds.pos.values.astype(bool)
    fpk = np.load(f'{W}/train_struct_fp_packed.npy')
    R['FPM'] = np.unpackbits(fpk[:, :512], axis=1).astype(bool)
    R['STRUCT_ROW'] = pd.read_parquet(f'{W}/train_ds.parquet', columns=['struct_row']).struct_row.values
    R['ADD'] = json.load(open(f'{W}/vocab.json'))['ADDUCT_LIST']
    # v10 hybrid analogs: analog structures in the candidate-database drawing, and the library spectra prepared once for the
    # hybrid re-score (peaks >= 0.002 below precursor - AN2_CUT, 100 most intense)
    R['FPD'] = np.unpackbits(np.load(f'{W}/train_struct_fp_db_packed.npy')[:, :512], axis=1).astype(bool)
    assert R['FPD'].shape == R['FPM'].shape, 'database-drawing fingerprints do not align with train_struct_rep'
    lib = R['LIB']; lprec = ds.prec_mz.values.astype(np.float64)
    lmz, lit, loff = lib_peaks_flat(np.asarray(lib.MZ, np.float64), np.asarray(lib.IT, np.float64), np.asarray(lib.OFF, np.int64),
                                    ds.spec_idx.values.astype(np.int64), lprec, AN2_CUT, 0.002, 100)
    R['HYB'] = (lmz, lit, loff, lprec, R['LIB_POS'])


def load_stage1(d, cross_fit=False):
    """Learned stage-1 shortlist model (train_stage1.py): boosters averaged over seeds; uses W1_FEATS.
    cross_fit (training tables only): queries whose structure was in the stage-1 training windows are scored by the fold model
    that held that structure out, so the stage-1 score is out-of-sample for every training query (as at test time)."""
    import lightgbm as lgb, glob as _glob
    feats = json.load(open(f'{d}/features.json'))['features']
    assert feats == W1_FEATS, 'stage-1 model was trained on a different window feature list'
    R['S1'] = [lgb.Booster(model_file=f) for f in sorted(_glob.glob(f'{d}/lgb_seed*.txt'))]
    assert R['S1'], f'no stage-1 boosters in {d}'
    if cross_fit:
        R['S1_FOLD'] = json.load(open(f'{d}/folds/struct_fold.json'))
        R['S1_FOLDM'] = {k: lgb.Booster(model_file=f'{d}/folds/lgb_fold{k}.txt') for k in range(5)}


def enable_dreams(lib_emb_path, ckpt_path):
    """Turn on DreaMS-analog features: library embeddings (n_lib x 1024, float16, L2-normalised) + embedding model.
    Loaded lazily onto the GPU by the first score_shortlist call (main process only; workers never touch CUDA)."""
    R['DRE_PATHS'] = (lib_emb_path, ckpt_path)


def _dreams_ready(dev):
    if 'DRE_PATHS' not in R:
        return False
    if 'DRE_M' not in R:   # atomic: nothing is registered unless every part loaded (a failed load must not leave half a state)
        from dreams_lite import load_dreams
        E = torch.from_numpy(np.load(R['DRE_PATHS'][0])).to(dev)
        P = torch.from_numpy(R['LIB_POS']).to(dev)
        M = load_dreams(R['DRE_PATHS'][1], dev)
        R['DRE_E'], R['DRE_POS'], R['DRE_M'] = E, P, M
    return True


# Binned analog similarity. The +-1-bin query smear summed three bins without renormalising and blurred fragments by ~0.015 Da;
# without it, analog retrieval improves on every measure (audit verifier, fresh C2 sample: truth Tanimoto to the top analog 0.380 ->
# 0.423, single-feature MRR of an_max 0.292 -> 0.350; own check on 600 NP queries: +0.046 [+0.029, +0.062]). The neutral-loss weight
# stays 0.5: 1.0 lowered the C2 an_* features (-0.03, mostly e180), was neutral on C1/H_np and only helped edit-parent coverage.
# CASMI_ANALOG_SMEAR=1 restores v7.
ANALOG_SMEAR = os.environ.get('CASMI_ANALOG_SMEAR', '0') == '1'
ANALOG_NLW = float(os.environ.get('CASMI_ANALOG_NLW', '0.5'))


FEATURE_VERSION = 'v10'   # bump whenever feature code changes values (rank ties, analog similarity, library cap, fragment settings, ...)

# v10 hybrid analogs (review plan #9; stage-A screen 2026-10-25: class 2 +0.017, class 1 +0.009, J_obs z 3.5): the top-AN2_POOL library
# spectra of the binned search are re-scored by a tolerance-based, shift-aware entropy similarity on spectra without the precursor
# region, best spectrum per structure, top-AN2_N structures; propagated to candidates with database-drawing fingerprints (an2_*).
AN2_POOL, AN2_N, AN2_CUT, AN2_TOL = 1000, 50, 1.6, 0.01
AN2_COLS = ['an2_max', 'an2_wmean', 'an2_top1', 'an2_sim1', 'an2_tmax10']


# v10: two code fingerprints. FEATURE_MODULES compute the database rows' stage-A features and the labels (stage-A tables, stage-1
# dumps) -> 'code' in feature_config, asserted for every model. GEN_MODULES generate novel candidates and compute stage-B / GLACIER
# features -> GEN_CODE in genpool.gen_config, recorded with the stage-B ranker and asserted at inference. A generator change then
# needs only the stage-B part of a rebuild (stage-B data, GLACIER, stage B), not new stage-A tables.
FEATURE_MODULES = ['featurize', 'pipeline', 'chem_utils', 'encoder_model', 'libindex', 'fragtool', 'specsim', 'fingerprints', 'structdb',
                   'dreams_lite', 'metric']
GEN_MODULES = ['genpool', 'regio', 'transforms', 'stageb', 'glacier_feat']
CODE_MODULES = FEATURE_MODULES + GEN_MODULES


def _md5_of(mods):
    import hashlib
    h = hashlib.md5()
    d = os.path.dirname(os.path.abspath(__file__))
    for m in mods:
        with open(os.path.join(d, m + '.py'), 'rb') as fh:
            h.update(m.encode() + b'\0' + fh.read() + b'\0')
    return h.hexdigest()


def code_md5():
    """md5 over the sources of the modules that compute database-row feature values and labels (FEATURE_MODULES)."""
    return _md5_of(FEATURE_MODULES)


def gen_code_md5():
    """md5 over the generator / stage-B / GLACIER-scoring modules (GEN_MODULES)."""
    return _md5_of(GEN_MODULES)


def feature_config():
    """Settings that change feature values. Recorded with every feature table and model during training and adopted from the models
    at inference (set_feature_config), so a model is never fed features computed under other settings."""
    import encoder_model as EM
    return {'version': FEATURE_VERSION, 'instr_policy': str(EM.INSTR_POLICY), 'analog_smear': bool(ANALOG_SMEAR),
            'analog_nlw': float(ANALOG_NLW), 'frag': str(fragtool.FRAG_CFG_NAME), 'code': code_md5()}


def set_feature_config(cfg):
    """Adopt the feature settings a model was trained with (call before any worker pool is forked)."""
    import encoder_model as EM
    global ANALOG_SMEAR, ANALOG_NLW
    assert cfg.get('version') == FEATURE_VERSION, f"models were trained with feature code {cfg.get('version')}, this code is {FEATURE_VERSION}"
    EM.INSTR_POLICY = str(cfg['instr_policy']); ANALOG_SMEAR = bool(cfg['analog_smear']); ANALOG_NLW = float(cfg['analog_nlw'])
    assert cfg.get('code') == code_md5(), f"feature code differs from the code the models were trained with ({cfg.get('code')} vs {code_md5()})"
    assert cfg['frag'] in fragtool.FRAG_CFGS, cfg['frag']
    fragtool.FRAG_CFG_NAME = str(cfg['frag'])


def _topk_det(S, k):
    """Indices of the k largest values, ordered by (-S, index): deterministic under ties (argpartition alone picks an arbitrary
    subset of tied values at the boundary and argsort an arbitrary order among them)."""
    k = min(k, len(S))
    thr = S[np.argpartition(-S, k - 1)[:k]].min()
    cand = np.flatnonzero(S >= thr)
    return cand[np.lexsort((cand, -S[cand]))][:k]


def binned_sim(spectra):
    """[n_spectra, n_library] binned fragment + neutral-loss similarity of the query spectra to every library spectrum."""
    vec = [(s['mz'], s['it'], s['prec']) for s in spectra]
    return (query_vectors(vec, nl=False, smear=ANALOG_SMEAR) @ R['MFT']).toarray() + \
        ANALOG_NLW * (query_vectors(vec, nl=True, smear=ANALOG_SMEAR) @ R['MNT']).toarray()


def dreams_analogs(spectra, excl_rows, dev, n_analog=50):
    """Top library spectra by DreaMS cosine (max over the query's spectra, same polarity, excl_rows removed).
    Returns (struct rows, cosine clipped at 0) best first."""
    from dreams_lite import preprocess
    X = np.stack([preprocess(s['mz'], s['it'], s['prec']) for s in spectra])
    with torch.no_grad(), torch.autocast(dev if dev != 'cpu' else 'cpu', dtype=torch.bfloat16):
        eq = F.normalize(R['DRE_M'](torch.from_numpy(X).to(dev)).float(), dim=-1).half()
    with torch.no_grad():
        S = (eq @ R['DRE_E'].T).float()
        qpos = torch.tensor([bool(s['pos']) for s in spectra], device=S.device)
        S = S.masked_fill(R['DRE_POS'][None, :] != qpos[:, None], -1.0).max(0).values
        if excl_rows is not None and len(excl_rows):
            S[torch.from_numpy(np.asarray(excl_rows)).to(S.device)] = -1
        sim, top = torch.topk(S, n_analog)
    return R['STRUCT_ROW'][top.cpu().numpy()], sim.clamp_min(0).cpu().numpy().astype(np.float32)


def stage1(spectra, excl_rows=None, truth_std=None, n_analog=50):
    """CPU stage: candidates in mass window, fingerprints, library matches, analog search."""
    DB, LIB = R['DB'], R['LIB']
    M, ms = consensus_mass(spectra)
    lo, hi = DB.window(M, PPM)
    idx = np.arange(lo, hi)
    smiles = DB.smiles(idx)
    fps, ok = cand_fps(smiles, None if DB.maccs is None else DB.maccs[lo:hi])
    lib = np.zeros((len(idx), 6), np.float32)   # best, best_same, n_rem, n_libs_rem, e180_rem, (unused)
    in_tr = DB.f['in_tr'][lo:hi]
    for j in np.flatnonzero(in_tr):
        ik = DB.ik14[lo + j].decode()
        lib[j, :3] = LIB.match(ik, spectra, exclude_rows=excl_rows)
        n, nl, e = LIB.remaining(ik, exclude_rows=excl_rows)
        lib[j, 3] = nl; lib[j, 4] = float(e)
    S = binned_sim(spectra)
    for k, s in enumerate(spectra):
        S[k, R['LIB_POS'] != bool(s['pos'])] = 0
    S = S.max(0)
    if excl_rows is not None and len(excl_rows):
        S[excl_rows] = 0
    top = _topk_det(S, n_analog)
    an2_rows, an2_sim = hybrid_analogs(spectra, S)
    return dict(M=M, ms_spread=float(np.ptp(ms) / M * 1e6) if len(ms) > 1 else 0.0, lo=lo, hi=hi, fps=fps, ok=ok, lib=lib,
                truth_std=truth_std, analog_rows=R['STRUCT_ROW'][top], analog_sim=S[top].astype(np.float32), spectra=spectra, smiles=smiles,
                excl=excl_rows, an2_rows=an2_rows, an2_sim=an2_sim)


def hybrid_analogs(spectra, S, n_analog=AN2_N):
    """v10 analog list: the top-AN2_POOL library spectra of the binned similarity S (polarity mask and exclusions already applied,
    zeros dropped) re-scored by specsim.hybrid_entropy against every same-polarity query spectrum (precursor region removed on both
    sides, max over the query spectra), ordered by (-score, row), best spectrum per structure, top n. Returns (struct rows, scores)."""
    pool = _topk_det(S, AN2_POOL)
    pool = pool[S[pool] > 0]
    if len(pool) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.float32)
    qmz, qit, qoff, qprec, qpos = [], [], [0], [], []
    for s in spectra:
        m = np.asarray(s['mz']) <= s['prec'] - AN2_CUT
        qmz.append(np.asarray(s['mz'], np.float64)[m]); qit.append(np.asarray(s['it'], np.float64)[m])
        qoff.append(qoff[-1] + int(m.sum())); qprec.append(float(s['prec'])); qpos.append(bool(s['pos']))
    lmz, lit, loff, lprec, lpos = R['HYB']
    h = hybrid_pool(np.concatenate(qmz), np.concatenate(qit), np.asarray(qoff, np.int64), np.asarray(qprec, np.float64),
                    np.asarray(qpos, np.bool_), pool.astype(np.int64), lmz, lit, loff, lprec, lpos, AN2_TOL)
    rows, sims, seen = [], [], set()
    for j in np.lexsort((pool, -h)):
        st = int(R['STRUCT_ROW'][pool[j]])
        if st in seen:
            continue
        seen.add(st); rows.append(st); sims.append(h[j])
        if len(rows) == n_analog:
            break
    return np.asarray(rows, np.int64), np.asarray(sims, np.float32)


def an2_feats(cand_fp, rows, sim):
    """an2_* propagation (same forms as an_*): max_j T*sim^3, weighted mean, top-1 T*sim, top-1 sim, max_{j<10} T; T = Tanimoto of
    the candidates' Morgan bits with the analogs' database-drawing bits."""
    if len(rows) == 0:
        return np.zeros((len(cand_fp), len(AN2_COLS)), np.float32)
    T = tanimoto_rows(cand_fp, R['FPD'][rows])
    w3 = np.asarray(sim, np.float32) ** 3
    return np.stack([(T * w3[None, :]).max(1), (T * w3[None, :]).sum(1) / (w3.sum() + 1e-9), T[:, 0] * sim[0], np.full(len(T), sim[0]),
                     T[:, :10].max(1)], 1).astype(np.float32)


def add_an2_ranks(sl):
    """Within-shortlist percentile rank of each an2 column (pandas rank, ties min, descending), recomputed whenever rows leave the
    shortlist (C3/C3S re-scoring)."""
    for c in AN2_COLS:
        sl[c + '_rk'] = sl[c].rank(ascending=False, method='min', pct=True).values
    return sl


def analog_lists(spectra, excl_rows=None, n_analog=50):
    """Binned and hybrid analog lists for generated-candidate features and edit parents (stage-1 semantics)."""
    S = binned_sim(spectra)
    for k, s in enumerate(spectra):
        S[k, R['LIB_POS'] != bool(s['pos'])] = 0
    S = S.max(0)
    if excl_rows is not None and len(excl_rows):
        S[excl_rows] = 0
    top = _topk_det(S, n_analog)
    a2r, a2s = hybrid_analogs(spectra, S)
    return dict(analog_rows=R['STRUCT_ROW'][top], analog_sim=S[top].astype(np.float32), an2_rows=a2r, an2_sim=a2s)


_SHIFTS = {}


def _unpack(fp_packed_t, n):
    dev = fp_packed_t.device
    if dev not in _SHIFTS:
        _SHIFTS[dev] = torch.arange(7, -1, -1, device=dev, dtype=torch.uint8)
    return ((fp_packed_t.unsqueeze(-1) >> _SHIFTS[dev]) & 1).reshape(n, fp_packed_t.shape[1] * 8)[:, :N_FP].float()


def rank_desc(v):
    """Tie-aware descending rank as a fraction: share of entries strictly greater (NaN counts as lowest). Equals the old
    double-argsort position when there are no ties; with ties it is deterministic (independent of the CPU sort kernel)."""
    v = np.asarray(v, dtype=np.float64)
    v = np.where(np.isnan(v), -np.inf, v)
    srt = np.sort(v)
    return (len(v) - np.searchsorted(srt, v, side='right')) / max(len(v), 1)


def add_s1_feats(sl):
    """s1_rk: fraction of shortlist candidates with a strictly higher stage-1 score; s1_z: z-score within the shortlist."""
    v = sl['s1'].values.astype(np.float64)
    srt = np.sort(v)
    sl['s1_rk'] = (len(v) - np.searchsorted(srt, v, side='right')) / max(len(v), 1)
    sl['s1_z'] = (v - v.mean()) / (v.std() + 1e-6)
    return sl


def tanimoto_rows(A, B):
    inter = A.astype(np.float32) @ B.T.astype(np.float32)
    return inter / (A.sum(1, keepdims=True) + B.sum(1)[None, :] - inter + 1e-9)


DRE_COLS = ['dre_max', 'dre_wmean', 'dre_top1', 'dre_sim1', 'dre_tmax10']


def dreams_feats(cand_fp, analog_fp, sim):
    """Propagation features from DreaMS analogs (same form as the binned-analog an_* features).
    cand_fp/analog_fp: boolean Morgan bits; sim: DreaMS cosine of the analogs (best first, clipped at 0)."""
    T = tanimoto_rows(cand_fp, analog_fp)
    w3 = sim ** 3
    return np.stack([(T * w3[None, :]).max(1), (T * w3[None, :]).sum(1) / (w3.sum() + 1e-9), T[:, 0] * sim[0],
                     np.full(len(T), sim[0]), T[:, :10].max(1)], 1).astype(np.float32)


W1_FEATS = ['ll_mean', 'll_max', 'll_norm', 'z_mean', 'z_max', 'lib_max', 'lib_same', 'lib_nref', 'abs_ppm', 'n_sid', 'n_pmid', 'n_syn',
            'n_patent', 'n_cid', 'in_pc', 'in_coc', 'in_tr', 'tr_nspec', 'np_likeness', 'coc_annot', 'n_org', 'n_coll', 'form_frac', 'pop',
            'll_mean_zq', 'z_mean_zq', 'pop_zq', 'll_mean_rk', 'z_mean_rk', 'pop_rk', 'n_cand', 'k',
            'w_an_max', 'w_an_tmax10', 'w_an_max_rk', 'w_dre_max', 'w_dre_tmax10', 'w_dre_max_rk', 'npl', 'npl_rk']


def _window_analog_feats(bits, rows, sim):
    """Analog propagation for every window candidate (GPU): max_j T_ij*sim_j^3 and max_{j<10} T_ij, Morgan bits = bits[:, :4096]."""
    A = torch.from_numpy(R['FPM'][rows]).to(bits.device).float()
    Bm = bits[:, :A.shape[1]]
    inter = Bm @ A.T
    T = inter / (Bm.sum(1, keepdim=True) + A.sum(1)[None, :] - inter + 1e-9)
    w3 = torch.from_numpy(np.asarray(sim, np.float32) ** 3).to(bits.device)
    return (T * w3[None, :]).max(1).values.cpu().numpy(), T[:, :10].max(1).values.cpu().numpy()


def score_shortlist(r, enc, mol, qid, shortlist=300, dev='cuda', window_out=None):
    """GPU scoring of all candidates + cheap features; returns shortlist DataFrame (without fragmentation features).
    Shortlist = top `shortlist` by the stage-1 score (learned model R['S1'] if loaded, else a fixed formula) + library matches.
    window_out: optional list that receives the whole window's stage-1 features (training data for the stage-1 model)."""
    DB = R['DB']
    n = r['hi'] - r['lo']; lo, hi = r['lo'], r['hi']
    if n == 0 or not r['ok'].any():
        return None
    with torch.no_grad(), torch.autocast(dev if dev != 'cpu' else 'cpu', dtype=torch.bfloat16):
        lg, z = encode_spectra(enc, r['spectra'], dev)
    with torch.no_grad():
        lp = F.logsigmoid(lg.float()); ln = F.logsigmoid(-lg.float())
        bits = _unpack(torch.from_numpy(r['fps']).to(dev), n)
        ll = bits @ lp.T + (1 - bits) @ ln.T
        nb = bits.sum(1).clamp_min(1)
        cz = mol(bits) @ z.float().T
    ll = ll.cpu().numpy(); cz = cz.cpu().numpy(); nbits = nb.cpu().numpy()
    df = pd.DataFrame({'qid': qid, 'db_idx': np.arange(lo, hi), 'ok': r['ok']})
    df['label'] = (DB.ik14[lo:hi] == r['truth_std'].encode()) if r['truth_std'] else False
    mono = np.asarray(DB.mono[lo:hi]); df['ppm'] = (mono - r['M']) / r['M'] * 1e6; df['abs_ppm'] = df.ppm.abs()
    df['ms_spread'] = r['ms_spread']; df['k'] = len(r['spectra']); df['n_cand'] = n
    df['ll_mean'] = ll.mean(1); df['ll_max'] = ll.max(1); df['ll_norm'] = ll.mean(1) / nbits
    df['z_mean'] = cz.mean(1); df['z_max'] = cz.max(1)
    df['lib_max'], df['lib_same'], df['lib_nref'] = r['lib'][:, 0], r['lib'][:, 1], r['lib'][:, 2]
    for kk in FEAT_KEYS:
        df[kk] = np.asarray(DB.f[kk][lo:hi]).astype(np.float32)
    # library-membership features must reflect the (query-specific) library after exclusions
    df['in_tr'] = (r['lib'][:, 2] > 0).astype(np.float32)
    df['tr_nspec'] = r['lib'][:, 2]; df['tr_nlib'] = r['lib'][:, 3]; df['tr_e180'] = r['lib'][:, 4]
    fid = np.asarray(DB.f['formula_id'][lo:hi]); df['formula_id'] = fid
    fc = pd.Series(fid).map(pd.Series(fid).value_counts()).values
    df['form_count'] = fc; df['form_frac'] = fc / n
    df['pop'] = np.log1p(df.n_sid) + np.log1p(df.n_pmid)
    if DB.npl is not None:   # NP-likeness of every candidate (test molecules were chosen to resemble natural products)
        df['npl'] = np.asarray(DB.npl[lo:hi]).astype(np.float32)
        df['npl_rk'] = rank_desc(np.nan_to_num(df['npl'].values, nan=-99.0))
    for c in ['ll_mean', 'z_mean', 'pop']:
        v = df[c].values; df[c + '_zq'] = (v - v.mean()) / (v.std() + 1e-6)
        df[c + '_rk'] = rank_desc(v)
    df['s1'] = df.z_mean_zq + 0.5 * df.ll_mean_zq + 0.3 * df.pop_zq + 5 * df.lib_max
    dre_on = _dreams_ready(dev)
    if dre_on:
        r['dre_rows'], r['dre_sim'] = dreams_analogs(r['spectra'], r.get('excl'), dev)
    if window_out is not None or 'S1' in R:
        with torch.no_grad():
            df['w_an_max'], df['w_an_tmax10'] = _window_analog_feats(bits, r['analog_rows'], r['analog_sim'])
            if dre_on:
                df['w_dre_max'], df['w_dre_tmax10'] = _window_analog_feats(bits, r['dre_rows'], r['dre_sim'])
            else:
                df['w_dre_max'] = np.nan; df['w_dre_tmax10'] = np.nan
        for c in ['w_an_max', 'w_dre_max']:
            df[c + '_rk'] = rank_desc(df[c].fillna(0).values)
        for c in ['npl', 'npl_rk']:
            if c not in df:
                df[c] = np.nan
        if window_out is not None:
            window_out.append(df[['qid', 'db_idx', 'label', 's1'] + W1_FEATS].copy())
        if 'S1' in R:   # learned stage-1 score replaces the formula for shortlisting
            st = str(qid).rsplit('_', 1)[0]
            if 'S1_FOLD' in R and st in R['S1_FOLD']:
                df['s1'] = R['S1_FOLDM'][R['S1_FOLD'][st]].predict(df[W1_FEATS].values.astype(np.float32))   # float32 as in training
            else:
                df['s1'] = np.mean([b.predict(df[W1_FEATS].values.astype(np.float32)) for b in R['S1']], 0)
    keep = np.zeros(n, bool)
    keep[np.argsort(-df.s1.values, kind='stable')[:shortlist]] = True
    keep |= df.lib_max.values > 0.3
    keep &= df.ok.values
    df['truth_in_window'] = bool(df.label.any())
    sl = df[keep].copy()
    if 'S1' in R:   # learned stage-1 score as scale-free stage-A features (position within the shortlist)
        add_s1_feats(sl)
    if df.label.any():   # diagnostics only (never used as features): truth rank among all window candidates
        ti = np.flatnonzero(df.label.values)[0]
        for nm, v in [('s1', df.s1.values), ('z', df.z_mean.values), ('ll', df.ll_mean.values), ('pop', df['pop'].values),
                      ('zpop', df.z_mean_zq.values + 0.5 * df.pop_zq.values), ('zll', df.z_mean_zq.values + df.ll_mean_zq.values)]:
            sl['diag_rank_' + nm] = int((v > v[ti]).sum()) + 1
    sl['smiles'] = [r['smiles'][j] for j in np.flatnonzero(keep)]
    cand_fp = np.unpackbits(r['fps'][keep][:, :512], axis=1).astype(bool)
    T = tanimoto_rows(cand_fp, R['FPM'][r['analog_rows']])
    w3 = r['analog_sim'] ** 3
    sl['an_max'] = (T * w3[None, :]).max(1); sl['an_wmean'] = (T * w3[None, :]).sum(1) / (w3.sum() + 1e-9)
    sl['an_top1'] = T[:, 0] * r['analog_sim'][0]; sl['an_sim1'] = r['analog_sim'][0]; sl['an_tmax10'] = T[:, :10].max(1)
    f2 = an2_feats(cand_fp, r['an2_rows'], r['an2_sim'])
    for j, c in enumerate(AN2_COLS):
        sl[c] = f2[:, j]
    add_an2_ranks(sl)
    if dre_on:   # DreaMS analogs (same exclusions as the binned search); kept in r for novel-candidate generation
        fe = dreams_feats(cand_fp, R['FPM'][r['dre_rows']], r['dre_sim'])
        for j, c in enumerate(DRE_COLS):
            sl[c] = fe[:, j]
    ff = np.array([formula_feats(DB.formulas[j]) for j in sl.formula_id.values], dtype=np.float32)
    for i, c in enumerate(FORMULA_COLS):
        sl[c] = ff[:, i]
    return sl


def stage2(item):
    smiles, spectra = item
    return frag_features_cfg(smiles, spectra)


def add_stage2(sl, fr):
    sl['fr_e1'], sl['fr_e2'], sl['fr_frac'], sl['fr_ok'] = fr[:, 0], fr[:, 1], fr[:, 2], fr[:, 3]
    for c in ['fr_e1', 'fr_e2', 'fr_frac']:
        v = sl[c].values; sl[c + '_gap'] = v - v.max(); sl[c + '_rk'] = rank_desc(v)
    sl = add_query_context(sl)
    return sl.drop(columns=['ok'])


def add_query_context(sl):
    """Within-query relative features (shared by training and inference; computed on the stage-A shortlist)."""
    n = max(len(sl), 1)
    for c in ['lib_max', 'an_max', 'an_tmax10', 'll_mean', 'n_pmid', 'n_sid', 'dre_max', 'dre_tmax10']:
        if c not in sl:
            continue
        v = sl[c].values.astype(np.float64)
        sl['qc_' + c + '_gap'] = v - v.max()
        srt = np.sort(v)
        sl['qc_' + c + '_rk'] = (len(v) - np.searchsorted(srt, v, side='right')) / n   # fraction strictly greater (tie-aware)
    sl['qc_lib_top'] = float(sl['lib_max'].max()) if 'lib_max' in sl else 0.0
    sl['qc_n_lib'] = float((sl['lib_max'] > 0.5).sum()) if 'lib_max' in sl else 0.0
    sl['qc_n_coc'] = float(sl['in_coc'].sum()) if 'in_coc' in sl else 0.0
    sl['qc_frac_coc'] = sl['qc_n_coc'] / n
    if 'formula_id' in sl:   # within-formula gaps: most errors are same-formula isomers
        for c in ['z_mean', 'll_mean', 'fr_e2', 'an_max']:
            if c in sl:
                sl['qf_' + c + '_gap'] = sl[c].values - sl.groupby('formula_id')[c].transform('max').values
        sl['qf_n_same'] = sl.groupby('formula_id')['formula_id'].transform('size').values.astype(np.float64)
    return sl


def analog_search(spectra, excl_rows=None, n_analog=50):
    """Analog part of stage1 only (for generated-candidate features): top library spectra by binned similarity."""
    S = binned_sim(spectra)
    for k, s in enumerate(spectra):
        S[k, R['LIB_POS'] != bool(s['pos'])] = 0
    S = S.max(0)
    if excl_rows is not None and len(excl_rows):
        S[excl_rows] = 0
    top = _topk_det(S, n_analog)
    return R['STRUCT_ROW'][top], S[top].astype(np.float32)
