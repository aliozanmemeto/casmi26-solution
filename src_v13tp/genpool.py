"""Generated (novel) candidates, featurized with the same columns as DB candidates (priors = 0) plus generation features:
  gen_src 0: isomers of the top stage-A candidates (regio.group_moves), pre-selected by the encoder;
  gen_src 1: one substituent edit of a top spectral analog that lands on the query mass (transforms.py).
Candidates already in the DB window are dropped (they are scored as DB candidates).
Shared by training-data generation (gen_stageB_data.py) and Kaggle inference."""
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from rdkit import Chem, RDLogger
import os
from regio import regioisomers, group_moves, isomer_moves
from transforms import transform_products, transform_products2, EDIT_NAMES
from pipeline import cand_fps, formula_feats, FORMULA_COLS
from featurize import R, _unpack, tanimoto_rows, FEAT_KEYS, dreams_feats, DRE_COLS, an2_feats, AN2_COLS
from encoder_model import batch_from_peaks, encode_spectra
from fragtool import frag_features_cfg
import metric as _metric
import transforms as _TFM

RDLogger.DisableLog('rdApp.*')
N_PARENTS = int(os.environ.get('GEN_PARENTS', '5'))
MAX_PER_PARENT = int(os.environ.get('GEN_MAXV', '400'))
KEEP = int(os.environ.get('GEN_KEEP', '100'))
GENERATOR = {'group': group_moves, 'iso': isomer_moves, 'ring': regioisomers}[os.environ.get('GEN_MODE', 'group')]   # iso = group moves + double-bond shifts
ANALOG_EDITS = os.environ.get('GEN_ANALOG', '1') == '1'
N_ANALOG = 50
KEEP_EDIT = 60
EDIT2 = os.environ.get('GEN_EDIT2', '0') == '1'   # two-edit chains from the top N_ANALOG2 analogs (gen_src 2)
PRESEL_DRE = os.environ.get('GEN_PRESEL_DRE', '0') == '1'   # DreaMS-analog similarity in the isomer pre-selection score
DEDUP = os.environ.get('GEN_DEDUP', '0') == '1'   # drop generated candidates metric-identical to shortlist / analog structures
N_ANALOG2 = 20
# gen_src 3 (2026-10-25 reach benchmark: novel-like natural products have a one-edit neighbour in the structure database for 52%,
# in the spectral library for 4%): database structures in the windows at M - delta(edit) as edit parents, ranked by MACCS then
# Morgan similarity to the stage-A top candidates and the top hybrid analogs; products pre-selected by the encoder (KEEP_DB).
DB_EDIT = os.environ.get('GEN_DBEDIT', '0') == '1'
N_DBPAR = int(os.environ.get('GEN_DBPAR', '20'))
DBPAR_PER_EDIT = int(os.environ.get('GEN_DBPAR_EDIT', '40'))
KEEP_DB = int(os.environ.get('GEN_KEEP_DB', '60'))
DBPAR_SCORE = os.environ.get('GEN_DBPAR_SCORE', 'sim')   # parent ranking: 'sim' (Morgan to references) | 'll' (encoder fingerprint
# log-likelihood of the query; needs enc_lp) | 'simll' (sum of both, z-scored within the prefiltered parents) | 'lgb' (v13: learned
# LambdaRank parent ranker over the dbpar_candidates pool; models in GEN_DBPAR_MODEL, trained by parent_ranker_train.py; needs enc_lp)
DBPAR_PRE = os.environ.get('GEN_DBPAR_PRE', 'sim')
assert DBPAR_PRE in ('sim', 'simll'), f'GEN_DBPAR_PRE must be sim or simll, not {DBPAR_PRE!r}'
assert DBPAR_SCORE in ('sim', 'll', 'simll', 'lgb'), f'GEN_DBPAR_SCORE must be sim, ll, simll or lgb, not {DBPAR_SCORE!r}'
# per-window pre-filter: 'sim' (MACCS Tanimoto to the references) | 'simll' (+ z of the
# encoder's MACCS log-likelihood of each window row from the structdb2 MACCS keys, z-scored within the window; needs enc_lp)
# 'lgb' mode (v13): candidates = per-window MACCS top-GEN_DBPAR_EDIT (100 for the learned ranker); scored pool = union of the task's
# top-GEN_DBPAR_POOL by z Morgan / z ll / production simll plus every row in the per-window MACCS top-GEN_DBPAR_K0 (production's 40).
# GEN_DBPAR_MODEL: directory with fold0..4.txt (struct_fold models, CV generation), all.txt (inference) and features.json. The path
# is not recorded, the md5 of its files is (GEN_DBPAR_MODEL_MD5 in gen_config; when that variable is set, e.g. by kaggle_infer from
# the stage-B ranker's gen config, the loaded files must match it).
DBPAR_MODEL = os.environ.get('GEN_DBPAR_MODEL', '')
DBPAR_POOL = int(os.environ.get('GEN_DBPAR_POOL', '400'))
DBPAR_K0 = int(os.environ.get('GEN_DBPAR_K0', '40'))
# GEN_C3_HIDDEN=1 (v13, parent-ranker audit F1/F2): CV tasks treat structures whose library spectra the task hides (lib_excl; C3S / C3L:
# every training structure with Morgan Tanimoto >= 0.7 to the truth) as a real class-3 query would see them. A structure that is in the
# structure database ONLY through the training library (static in_tr, neither PubChem nor COCONUT) and has every library spectrum hidden
# does not exist in that task: it is dropped from the database-edit parent windows (db_edit_parents, every scoring mode, and
# dbpar_candidates) and, in gen_stageB_data, from the C3S / C3L stage-A rows, whose library features are recomputed under the task
# exclusion. Without it such rows carry in_pc = in_coc = in_tr = 0, a combination that cannot occur at inference (where lib_excl is None
# and the setting has no effect) and that marks hidden relatives of the truth (forward-verified true parents ~16% vs ~0.1% base rate).
# Recorded in gen_config only when on (default off = src_v12 output).
C3_HIDDEN = os.environ.get('GEN_C3_HIDDEN', '0') == '1'
EDIT_ID = {e: i for i, e in enumerate(EDIT_NAMES)}
GEN_ENV = ['GEN_VERSION', 'GEN_MODE', 'GEN_PARENTS', 'GEN_MAXV', 'GEN_KEEP', 'GEN_ANALOG', 'GEN_EDIT2', 'GEN_PRESEL_DRE', 'GEN_DEDUP', 'GEN_DBEDIT',
           'GEN_DBPAR', 'GEN_DBPAR_EDIT', 'GEN_KEEP_DB', 'GEN_DBPAR_SCORE', 'GEN_DBPAR_PRE', 'GEN_DBPAR_MODEL', 'GEN_DBPAR_POOL', 'GEN_DBPAR_K0',
           'GEN_DBPAR_MODEL_MD5', 'GEN_C3_HIDDEN']


def gen_config():
    """Generator settings in effect (recorded with the stage-B ranker so inference regenerates candidates the same way)."""
    import transforms
    from featurize import gen_code_md5
    cfg = {'GEN_CODE': gen_code_md5(), 'GEN_VERSION': str(transforms.GEN_VERSION), 'GEN_MODE': os.environ.get('GEN_MODE', 'group'),
           'GEN_PARENTS': str(N_PARENTS), 'GEN_MAXV': str(MAX_PER_PARENT), 'GEN_KEEP': str(KEEP),
           'GEN_ANALOG': '1' if ANALOG_EDITS else '0', 'GEN_EDIT2': '1' if EDIT2 else '0', 'GEN_PRESEL_DRE': '1' if PRESEL_DRE else '0',
           'GEN_DEDUP': '1' if DEDUP else '0', 'GEN_DBEDIT': '1' if DB_EDIT else '0', 'GEN_DBPAR': str(N_DBPAR),
           'GEN_DBPAR_EDIT': str(DBPAR_PER_EDIT), 'GEN_KEEP_DB': str(KEEP_DB), 'GEN_DBPAR_SCORE': DBPAR_SCORE,
           'GEN_DBPAR_PRE': DBPAR_PRE if DBPAR_SCORE in ('ll', 'simll') else 'sim'}   # effective: the pre-filter needs enc_lp, computed only for ll / simll
    if DBPAR_SCORE == 'lgb':   # learned parent ranker: pool settings and the identity of the model files (not their path)
        cfg.update(GEN_DBPAR_POOL=str(DBPAR_POOL), GEN_DBPAR_K0=str(DBPAR_K0), GEN_DBPAR_MODEL_MD5=dbpar_model_md5())
    if C3_HIDDEN:   # CV-simulation setting (no effect at inference); recorded only when on, so default configs equal src_v12's
        cfg['GEN_C3_HIDDEN'] = '1'
    return cfg
_REP = None


def rep_smiles():
    """SMILES of the training structures (indexed by struct_row); load before forking workers."""
    global _REP
    if _REP is None:
        _REP = pd.read_parquet(os.environ.get('CASMI_REP', 'work/train_struct_rep.parquet'), columns=['normalized_smiles']).normalized_smiles.values
    return _REP


_NPFS = None


def np_score(smi):
    """Ertl NP-likeness (RDKit Contrib NP_Score); NaN if unparseable."""
    global _NPFS
    import sys
    from rdkit.Chem import RDConfig
    if _NPFS is None:
        sys.path.append(os.path.join(RDConfig.RDContribDir, 'NP_Score'))
        import npscorer
        _NPFS = (npscorer, npscorer.readNPModel())
    m = Chem.MolFromSmiles(smi)
    try:
        return float(_NPFS[0].scoreMol(m, _NPFS[1])) if m is not None else np.nan
    except Exception:
        return np.nan


def std_ik14(smi):
    m = Chem.MolFromSmiles(smi)
    return Chem.MolToInchiKey(m)[:14] if m is not None else None


GEN_COLS = ['smiles', 'gen_ik14', 'gen_src', 'gen_parent_rank', 'gen_parent_stageA', 'formula_id', 'gen_analog_rank', 'gen_analog_sim',
            'gen_edit_id', 'gen_analog_dre']


def _edit_parents(analog_rows, analog_sim, dre_rows=None, dre_sim=None):
    """Analog parents for edits: binned-similarity analogs, interleaved with DreaMS analogs when given; deduplicated by
    structure, best first, at most N_ANALOG. Returns [(struct_row, similarity, from_dreams)]."""
    a = [(int(r), float(x), 0) for r, x in zip(analog_rows, analog_sim)]
    if dre_rows is not None:
        b = [(int(r), float(x), 1) for r, x in zip(dre_rows, dre_sim)]
        a = [t for pair in zip(a, b) for t in pair] + a[len(b):] + b[len(a):]
    out, seen = [], set()
    for t in a:
        if t[0] not in seen:
            seen.add(t[0]); out.append(t)
    return out[:N_ANALOG]


_PC = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)


def hidden_absent(db_rows, lib_excl):
    """GEN_C3_HIDDEN: boolean mask of the given structure-database rows that do not exist in a CV task's database: in the database only
    through the training library (static in_tr, not in PubChem, not in COCONUT) and every library spectrum of the structure (pipeline
    Library.by_ik, standard IK14) hidden by the task (lib_excl). Rows whose IK14 has no library spectra at all (static in_tr but no
    library key, 586 training-only rows) are kept: they look the same at inference. All False when the setting is off or lib_excl is None
    (inference). db_rows: int array or a slice of consecutive rows (a window)."""
    n = (db_rows.stop - db_rows.start) if isinstance(db_rows, slice) else len(db_rows)
    out = np.zeros(n, bool)
    if not C3_HIDDEN or lib_excl is None or not len(lib_excl) or n == 0:
        return out
    DB, LIB = R['DB'], R['LIB']
    f = DB.f
    c = np.flatnonzero((np.asarray(f['in_tr'][db_rows]) > 0) & ~(np.asarray(f['in_pc'][db_rows]) > 0) & ~(np.asarray(f['in_coc'][db_rows]) > 0))
    if not len(c):
        return out
    rows = np.arange(db_rows.start, db_rows.stop)[c] if isinstance(db_rows, slice) else np.asarray(db_rows, np.int64)[c]
    for i, j in zip(c, rows):
        ik = DB.ik14[int(j)].decode()
        out[i] = len(LIB.by_ik.get(ik, ())) > 0 and LIB.remaining(ik, exclude_rows=lib_excl)[0] == 0
    return out


def _window_rows(lo, hi, lib_excl):
    """Window rows present in this task: None = all of [lo, hi) (always with GEN_C3_HIDDEN off / at inference), else the kept offsets."""
    ab = hidden_absent(slice(lo, hi), lib_excl)
    return np.flatnonzero(~ab) if ab.any() else None


def db_edit_parents(M, ref_smiles, excl_fp=None, excl_thr=0.7, ppm=10.0, enc_lp=None, fold=None, spectra=None, n_ref_a=None, lib_excl=None):
    """Database edit parents for gen_src 3: for every signed edit (substituent add/remove, +-H2) the structure-database window at
    M - delta(edit) is searched; rows are ranked by MACCS Tanimoto to the reference structures (the stage-A top candidates and top
    analogs; max over references; DBPAR_PRE 'simll' adds the query's encoder MACCS log-likelihood), the best DBPAR_PER_EDIT per
    window are re-scored by Morgan Tanimoto, and the best N_DBPAR rows
    overall are returned as (smiles, score). excl_fp (CV strict class 3): parents with Morgan Tanimoto >= excl_thr to it are skipped.
    DBPAR_SCORE 'lgb' (v13): dbpar_candidates + the learned ranker (fold model `fold` in CV generation, 'all' when fold is None), the
    strict exclusion applied after scoring, score = z of the model score over the scored pool; needs enc_lp, spectra (neutral-loss
    feature), n_ref_a (how many of ref_smiles are stage-A candidates) and lib_excl (library rows hidden in this task; None at
    inference). Without enc_lp (encoder failure) 'lgb' falls back to Morgan-similarity ranking below. GEN_C3_HIDDEN (every mode):
    window rows absent from this task's database (hidden_absent with lib_excl) are removed before the window is ranked. The other modes
    ignore fold / spectra / n_ref_a, and lib_excl unless GEN_C3_HIDDEN is on (output identical to src_v12 with the defaults)."""
    if DBPAR_SCORE == 'lgb' and enc_lp is not None:
        return _db_edit_parents_lgb(M, ref_smiles, n_ref_a, enc_lp, spectra, excl_fp, excl_thr, ppm, lib_excl, fold)
    from fingerprints import mol_from_smiles, maccs_bits, _morgan
    import transforms as TF
    DB = R['DB']
    if DB.maccs is None or not ref_smiles:
        return []
    refs = [m for m in (mol_from_smiles(x) for x in ref_smiles) if m is not None]
    if not refs:
        return []
    rmac = np.stack([np.packbits(maccs_bits(m)) for m in refs])            # [r, 21] packed like f_maccs.npy
    rmor = np.stack([_morgan.GetFingerprintAsNumPy(m).astype(bool) for m in refs])
    nr = _PC[rmac].sum(1)
    edits = [(n, sg, sg * d) for n, d in TF.DELTA.items() for sg in (1, -1)] + [('H2', 1, TF.DELTA_H2), ('H2', -1, -TF.DELTA_H2)]
    mlp = mln = None
    if DBPAR_PRE == 'simll' and enc_lp is not None:   # MACCS block = last 167 encoder bits (cand_fps order Morgan | AtomPair | MACCS)
        mlp = enc_lp[0][:, -167:].mean(0).astype(np.float32); mln = enc_lp[1][:, -167:].mean(0).astype(np.float32)
    picked = {}
    for name, sg, dm in edits:
        lo, hi = DB.window(M - dm, ppm)
        if hi <= lo:
            continue
        mac = np.asarray(DB.maccs[lo:hi])
        jx = _window_rows(lo, hi, lib_excl)   # GEN_C3_HIDDEN: rows absent from this CV task's database (None: all rows, as src_v12)
        if jx is not None:
            if not len(jx):
                continue
            mac = mac[jx]
        inter = _PC[mac[:, None, :] & rmac[None, :, :]].sum(2)
        uni = _PC[mac].sum(1)[:, None] + nr[None, :] - inter
        sim = (inter / np.maximum(uni, 1)).max(1)
        pre = sim
        if mlp is not None and len(sim) > 1:
            bits = np.unpackbits(mac, axis=1)[:, :167].astype(np.float32)
            ll = bits @ mlp + (1 - bits) @ mln
            pre = (sim - sim.mean()) / (sim.std() + 1e-6) + (ll - ll.mean()) / (ll.std() + 1e-6)
        top = np.argsort(-pre, kind='stable')[:DBPAR_PER_EDIT]
        for t in top:
            j = lo + int(t if jx is None else jx[t])
            if sim[t] > picked.get(j, -1.0):
                picked[j] = float(sim[t])
    if not picked:
        return []
    rows = np.array(sorted(picked), np.int64)
    smis = DB.smiles(rows)
    keep_s, keep_r, sims = [], [], []
    for j, smi in zip(rows, smis):
        m = mol_from_smiles(smi)
        if m is None:
            continue
        fp = _morgan.GetFingerprintAsNumPy(m).astype(bool)
        if excl_fp is not None and (fp & excl_fp).sum() >= excl_thr * max((fp | excl_fp).sum(), 1):
            continue
        keep_s.append(smi); keep_r.append(j); sims.append(float(((fp[None, :] & rmor).sum(1) / np.maximum((fp[None, :] | rmor).sum(1), 1)).max()))
    if not keep_s:
        return []
    score = np.asarray(sims)
    if DBPAR_SCORE in ('ll', 'simll') and enc_lp is not None:   # encoder fingerprint log-likelihood of the query spectra
        lp, ln = enc_lp
        fps, ok = cand_fps(keep_s, maccs_packed=np.asarray(DB.maccs[np.asarray(keep_r, np.int64)]))   # stored MACCS: identical, ~70% cheaper
        bits = np.unpackbits(fps, axis=1)[:, :lp.shape[1]].astype(np.float32)
        ll = (bits @ lp.T + (1 - bits) @ ln.T).mean(1)
        ll = np.where(ok, ll, -np.inf)
        zl = (ll - ll[ok].mean()) / (ll[ok].std() + 1e-6) if ok.any() else np.zeros(len(ll))
        if DBPAR_SCORE == 'll':
            score = zl
        else:
            score = zl + (score - score.mean()) / (score.std() + 1e-6)
    o = np.argsort(-score, kind='stable')[:N_DBPAR]
    return [(keep_s[i], float(score[i])) for i in o]


# ---------------- v13: learned database-edit parent ranker (training rows: gen_stageB_data --dump_parents) ----------------
# Feature list of src_v13/parent_ranker_cv.py (offline potential study). Production definitions (dbpar_candidates): references and
# exclusions of the generating task; in_tr = library spectra left after the task's exclusions, tr_nlib = the structure's full library
# count when in_tr (the stage-A tables' featurize.stage1 + full_counts semantics; at inference nothing is hidden, and both equal the
# Library lookup, which differs from the static structdb flags for the 4,849 static-in_tr rows whose IK14 is not a library key);
# with GEN_C3_HIDDEN, rows absent from the task's database are not candidates (no CV-only in_pc = in_coc = in_tr = 0 rows).
DBPAR_FEATS = ['maccs_sim', 'maccs_rk', 'log_win', 'edit_id', 'edit_sign', 'edit_dm', 'nl_sup', 'mll', 'mll_z', 'mor_max', 'mor_mean3', 'mor_A1',
               'mor_an1', 'mor_z', 'n_heavy', 'n_sid', 'n_pmid', 'in_pc', 'in_coc', 'in_tr', 'tr_nlib', 'np_likeness', 'coc_annot', 'n_org', 'll',
               'll_z', 'll_rk', 'simll']
DBPAR_INT = ['maccs_rk', 'edit_id', 'edit_sign', 'n_heavy']   # stored as int32; every other feature float32 (model input = float32)
DBPAR_CAT = ['edit_id']
_DBPAR_DBF = ['n_sid', 'n_pmid', 'in_pc', 'in_coc', 'in_tr', 'tr_nlib', 'np_likeness', 'coc_annot', 'n_org']
_DBPAR_LOG = ['n_sid', 'n_pmid', 'tr_nlib', 'n_org']


def _zf(x):
    """z-score over the finite entries, dtype kept (parent_ranker_data.z; with float32 ll this is genpool's production simll arithmetic)."""
    ok = np.isfinite(x)
    return (x - x[ok].mean()) / (x[ok].std() + 1e-6) if ok.any() else np.zeros(len(x))


def _rank_first_desc(x):
    """1-based descending rank, ties by position (pandas rank(ascending=False, method='first')); NaN -> inf."""
    x = np.asarray(x, np.float64)
    r = np.full(len(x), np.inf)
    idx = np.flatnonzero(~np.isnan(x))
    o = idx[np.argsort(-x[idx], kind='stable')]
    r[o] = np.arange(1, len(o) + 1)
    return r


def _bitcount_rows(a64, b64):
    """Per-row popcounts of a & b and a | b for uint64-packed bit rows (a [n, w], b [w])."""
    return np.bitwise_count(a64 & b64).sum(1, dtype=np.int64), np.bitwise_count(a64 | b64).sum(1, dtype=np.int64)


def dbpar_candidates(M, ref_smiles, n_ref_a, enc_lp, spectra, excl_fp=None, excl_thr=0.7, ppm=10.0, lib_excl=None, K=None, K0=None,
                     pool=None, _f64=False):
    """Candidate parents + features for the learned ranker; ONE function for the training dump (gen_stageB_data --dump_parents) and
    for scoring (DBPAR_SCORE 'lgb'). Windows, references and similarities exactly as db_edit_parents: for every signed edit the
    structdb window at M - delta is ranked by MACCS Tanimoto to the references (max over the parseable ref_smiles; the first n_ref_a
    entries are the stage-A candidates, the rest hybrid analogs); the per-window top-K are candidates (the first window that lists a
    row gives its edit / window features; in40 = the row is in the top-K0 of ANY window = production's picked set when K0 equals
    production's GEN_DBPAR_EDIT). Rows whose SMILES do not parse are dropped (as in production). Returns None (no references / no
    stored MACCS / no enc_lp / no window) or a DataFrame in ascending db_row order with db_row, smiles, DBPAR_FEATS, in40, pool
    (= union of the top-`pool` by mor_z, ll_z and simll, plus every in40 row) and excl (Morgan Tanimoto >= excl_thr to excl_fp, the
    production C3S rule; all False without excl_fp). Features never depend on excl_fp (the strict exclusion acts after scoring).
    simll = production's db_edit_parents 'simll' score over the in40 rows without exclusion (NaN elsewhere). lib_excl: library rows
    hidden in this task (needs R['LIB']): in_tr = spectra left after it, tr_nlib = full count when in_tr; with GEN_C3_HIDDEN the window
    rows absent from the task's database (hidden_absent) are removed before ranking, exactly as in db_edit_parents (window features
    count the rows present). Any edit to this function or its helpers changes dbpar_feat_md5(): re-dump and retrain the ranker.
    _f64: keep float64 features (tests only)."""
    from fingerprints import mol_from_smiles, maccs_bits, fp_bits, MORGAN_BITS, _morgan
    K = DBPAR_PER_EDIT if K is None else int(K)
    K0 = DBPAR_K0 if K0 is None else int(K0)
    pool = DBPAR_POOL if pool is None else int(pool)
    DB = R['DB']
    if DB.maccs is None or not ref_smiles or enc_lp is None:
        return None
    pm = [mol_from_smiles(x) for x in ref_smiles]
    refs = [m for m in pm if m is not None]
    if not refs:
        return None
    nA = sum(m is not None for m in pm[:int(n_ref_a)])
    rmac = np.stack([np.packbits(maccs_bits(m)) for m in refs])
    nr = _PC[rmac].sum(1)
    rmor64 = np.stack([np.packbits(_morgan.GetFingerprintAsNumPy(m).astype(bool)) for m in refs]).view(np.uint64)   # [r, 64]
    lp, ln = enc_lp
    mlp = lp[:, -167:].mean(0); mln = ln[:, -167:].mean(0)   # MACCS block = last 167 encoder bits (parent_ranker_data)
    edits = [(n_, sg, sg * d) for n_, d in _TFM.DELTA.items() for sg in (1, -1)] + [('H2', 1, _TFM.DELTA_H2), ('H2', -1, -_TFM.DELTA_H2)]
    eid = {n_: i for i, n_ in enumerate(list(_TFM.DELTA) + ['H2'])}
    cand, minrk, n_abs = {}, {}, 0
    for name, sg, dm in edits:
        lo, hi = DB.window(M - dm, ppm)
        if hi <= lo:
            continue
        mac = np.asarray(DB.maccs[lo:hi])
        jx = _window_rows(lo, hi, lib_excl)   # GEN_C3_HIDDEN: rows absent from this CV task's database (as db_edit_parents)
        if jx is not None:
            n_abs += (hi - lo) - len(jx)
            if not len(jx):
                continue
            mac = mac[jx]
        inter = _PC[mac[:, None, :] & rmac[None, :, :]].sum(2)
        uni = _PC[mac].sum(1)[:, None] + nr[None, :] - inter
        sim = (inter / np.maximum(uni, 1)).max(1)
        order = np.argsort(-sim, kind='stable')[:K]
        sup = 0.0
        if sg > 0 and name != 'H2':   # neutral-loss support: relative intensity at precursor - delta (15 ppm + 0.002 Da)
            sup = max((float(np.asarray(s['it'])[np.abs(np.asarray(s['mz']) - (s['prec'] - dm)) <= s['prec'] * 15e-6 + 0.002].max(initial=0.0))
                       for s in (spectra or [])), default=0.0)
        bits = np.unpackbits(mac[order], axis=1)[:, :167].astype(np.float32)
        mll = bits @ mlp + (1 - bits) @ mln
        lw = float(np.log(len(mac)))   # rows present in the window (= hi - lo unless GEN_C3_HIDDEN removed some)
        for r_, t in enumerate(order):
            j = lo + int(t if jx is None else jx[t])
            if j in cand:
                minrk[j] = min(minrk[j], r_)
                continue
            cand[j] = (float(sim[t]), r_, lw, eid[name], sg, float(dm), sup, float(mll[r_]))
            minrk[j] = r_
    if not cand:
        return None
    rows = np.array(sorted(cand), np.int64)
    smis = DB.smiles(rows)
    maccs_st = np.asarray(DB.maccs[rows])
    kept, ksmi, heavy, fb = [], [], [], []
    for i, smi in enumerate(smis):
        m = mol_from_smiles(smi)
        if m is None:
            continue
        kept.append(i); ksmi.append(smi); heavy.append(m.GetNumHeavyAtoms())
        fb.append(fp_bits(m, np.unpackbits(maccs_st[i])[:167]))   # = cand_fps(smiles, stored MACCS) bits (same parse, stereo removed)
    if not kept:
        return None
    jj = rows[np.asarray(kept, np.int64)]; n = len(jj)
    fb = np.stack(fb)                                                   # [n, 6311] uint8: Morgan 4096 | AtomPair 2048 | MACCS 167
    mor64 = np.ascontiguousarray(np.packbits(fb[:, :MORGAN_BITS].astype(bool), axis=1)).view(np.uint64)
    T = np.empty((n, len(refs)))   # Morgan Tanimoto to every reference (integer counts: identical to db_edit_parents)
    for k in range(len(refs)):
        a_, u_ = _bitcount_rows(mor64, rmor64[k])
        T[:, k] = a_ / np.maximum(u_, 1)
    in40 = np.array([minrk[int(j)] < K0 for j in jj], bool)
    ll = np.empty(n, np.float32)   # encoder fingerprint log-likelihood, mean over the query spectra (production simll formula); the in40
    nb = lp.shape[1]               # rows in ONE product over exactly production's matrix (float32 BLAS results depend on a row's position)
    i40, io = np.flatnonzero(in40), np.flatnonzero(~in40)
    if len(i40):
        b = fb[i40, :nb].astype(np.float32)
        ll[i40] = (b @ lp.T + (1 - b) @ ln.T).mean(1)
    for c0 in range(0, len(io), 2048):   # the other rows in blocks (memory); deterministic for a given candidate table
        ix = io[c0:c0 + 2048]; b = fb[ix, :nb].astype(np.float32)
        ll[ix] = (b @ lp.T + (1 - b) @ ln.T).mean(1)
    del b
    vals = [cand[int(j)] for j in jj]
    mor_max = T.max(1)
    ft = {'maccs_sim': np.array([v[0] for v in vals], np.float64), 'maccs_rk': np.array([v[1] for v in vals], np.int64),
          'log_win': np.array([v[2] for v in vals], np.float64), 'edit_id': np.array([v[3] for v in vals], np.int64),
          'edit_sign': np.array([v[4] for v in vals], np.int64), 'edit_dm': np.array([v[5] for v in vals], np.float64),
          'nl_sup': np.array([v[6] for v in vals], np.float64), 'mll': np.array([v[7] for v in vals], np.float64)}
    ft['mll_z'] = _zf(ft['mll'])
    ft['mor_max'] = mor_max
    ft['mor_mean3'] = np.sort(T, axis=1)[:, -3:].mean(1)
    ft['mor_A1'] = T[:, 0] if nA else np.full(n, np.nan)
    ft['mor_an1'] = T[:, nA] if T.shape[1] > nA else np.full(n, np.nan)
    ft['mor_z'] = _zf(mor_max)
    ft['n_heavy'] = np.asarray(heavy, np.int64)
    for k in _DBPAR_DBF:
        ft[k] = np.asarray(DB.f[k][jj], np.float64)
    if (ft['in_tr'] > 0).any():   # library membership as the stage-A tables define it (featurize.stage1 + run_features full_counts,
        LIB = R['LIB']            # refcounts 'full'): in_tr = spectra left after this task's exclusions; tr_nlib = the structure's FULL
        for i in np.flatnonzero(ft['in_tr'] > 0):   # library count when any are left, else 0 (= the inference value whenever in_tr = 1)
            ik = DB.ik14[jj[i]].decode()
            nrem = LIB.remaining(ik, exclude_rows=lib_excl)[0]
            ft['in_tr'][i] = float(nrem > 0); ft['tr_nlib'][i] = float(LIB.remaining(ik)[1]) if nrem > 0 else 0.0
    for k in _DBPAR_LOG:
        ft[k] = np.log1p(np.clip(ft[k], 0, None))
    ft['ll'] = ll
    ft['ll_z'] = _zf(ll)
    ft['ll_rk'] = pd.Series(ll).rank(ascending=False).values / n
    simll = np.full(n, np.nan)
    if in40.any():   # = db_edit_parents 'simll' (float32 z of ll + float64 z of Morgan max over the picked rows, no exclusion)
        simll[in40] = _zf(ll[in40]) + _zf(mor_max[in40])
    ft['simll'] = simll
    hard = np.minimum(np.minimum(_rank_first_desc(ft['mor_z']), _rank_first_desc(ft['ll_z'])), _rank_first_desc(simll))
    excl = np.zeros(n, bool)
    if excl_fp is not None:   # production C3S rule (db_edit_parents), flagged here, applied after scoring
        e64 = np.packbits(np.asarray(excl_fp, bool)).view(np.uint64)
        a_, u_ = _bitcount_rows(mor64, e64)
        excl = a_ >= excl_thr * np.maximum(u_, 1)
    out = pd.DataFrame({'db_row': jj, 'smiles': ksmi})
    for k in DBPAR_FEATS:
        out[k] = ft[k] if _f64 else ft[k].astype(np.int32 if k in DBPAR_INT else np.float32)
    out['in40'] = in40
    out['pool'] = (hard <= pool) | in40
    out['excl'] = excl
    out.attrs['n_absent'] = int(n_abs)   # window rows removed by GEN_C3_HIDDEN (summed over windows; diagnostics: dump task column)
    return out


_DBPAR = {}


def dbpar_feat_md5():
    """Identity of the code that computes the learned parent ranker's candidate features (audit TIS-1): md5 over the source of
    dbpar_candidates and its helpers, the feature lists, the edit masses in their edit-id order, the popcount table, and
    featurize.code_md5() (fingerprints, structdb windows / flags, pipeline.Library, ...). Written into the dump sidecar, copied into the
    model's features.json by parent_ranker_train and asserted by dbpar_model_cfg (gen_stageB_data and kaggle_infer fail hard)."""
    import hashlib, inspect
    from featurize import code_md5
    h = hashlib.md5()
    for fn in (dbpar_candidates, hidden_absent, _window_rows, _zf, _rank_first_desc, _bitcount_rows):
        h.update(inspect.getsource(fn).encode() + b'\0')
    h.update(repr((DBPAR_FEATS, DBPAR_INT, _DBPAR_DBF, _DBPAR_LOG)).encode() + b'\0')
    h.update(repr((list(_TFM.DELTA.items()), _TFM.DELTA_H2)).encode() + b'\0')
    h.update(_PC.astype(np.int64).tobytes() + b'\0')
    h.update(code_md5().encode())
    return h.hexdigest()


def dbpar_cand_cfg():
    """Candidate settings of the learned mode in effect (must equal the model's training dump: features.json['cand'])."""
    return dict(K=DBPAR_PER_EDIT, K0=DBPAR_K0, pool=DBPAR_POOL, ppm=10.0, gen_version=int(_TFM.GEN_VERSION), c3_hidden=bool(C3_HIDDEN))


def dbpar_model_md5(d=None):
    """md5 over the learned parent ranker's files (features.json, fold*.txt, all.txt; names and bytes, sorted by name)."""
    import hashlib
    d = d or DBPAR_MODEL
    assert d and os.path.isdir(d), f'GEN_DBPAR_SCORE=lgb needs GEN_DBPAR_MODEL (a directory), got {d!r}'
    h = hashlib.md5()
    for f in sorted(os.listdir(d)):
        if f == 'features.json' or (f.endswith('.txt') and (f.startswith('fold') or f == 'all.txt')):
            h.update(f.encode()); h.update(open(os.path.join(d, f), 'rb').read())
    return h.hexdigest()


def dbpar_model_cfg():
    """features.json of the learned parent ranker, checked against this generator: feature list, candidate settings (incl.
    GEN_C3_HIDDEN), model-file md5 when GEN_DBPAR_MODEL_MD5 is set, and the candidate-feature code (dbpar_feat_md5; hard failure)."""
    if 'cfg' not in _DBPAR:
        import json
        cfg = json.load(open(os.path.join(DBPAR_MODEL, 'features.json')))
        assert cfg['features'] == DBPAR_FEATS, 'parent ranker trained on another feature list'
        c = cfg['cand']
        now = dbpar_cand_cfg()
        assert all(c.get(k) == v for k, v in now.items()), f'parent ranker candidates {c} != this generator {now}'
        assert cfg.get('feat_code') == dbpar_feat_md5(), (
            f"parent ranker trained on candidate features of code {cfg.get('feat_code')}, this generator computes {dbpar_feat_md5()} "
            f"(dbpar_candidates, its helpers, the feature lists or the FEATURE_MODULES changed): re-dump, relabel and retrain")
        want = os.environ.get('GEN_DBPAR_MODEL_MD5', '')
        if want:
            assert dbpar_model_md5() == want, f'parent ranker files {dbpar_model_md5()} != expected {want} (GEN_DBPAR_MODEL_MD5)'
        from featurize import gen_code_md5
        if cfg.get('gen', {}).get('GEN_CODE') != gen_code_md5():   # other generator modules changed (forward edits, stage B, ...)
            print(f"WARNING: parent ranker trained on candidates dumped by generator code {cfg.get('gen', {}).get('GEN_CODE')}, running "
                  f"{gen_code_md5()} (candidate features are identical: feat_code checked; labels used the dump's transforms)", flush=True)
        _DBPAR['cfg'] = cfg
    return _DBPAR['cfg']


def dbpar_model(name):
    """LightGBM booster 'fold0'..'fold4' or 'all' (cached per process; load before forking workers with dbpar_preload)."""
    if name not in _DBPAR:
        import lightgbm as lgb
        dbpar_model_cfg()
        _DBPAR[name] = lgb.Booster(model_file=os.path.join(DBPAR_MODEL, f'{name}.txt'))
    return _DBPAR[name]


def dbpar_preload(folds=True):
    cfg = dbpar_model_cfg()
    for nm in ([f'fold{k}' for k in range(int(cfg['folds']))] if folds else []) + ['all']:
        dbpar_model(nm)
    return cfg


def dbpar_score(P, fold=None):
    """Learned parent-ranker scores of candidate rows P (dbpar_candidates columns): fold model in CV generation, 'all' at inference."""
    m = dbpar_model('all' if fold is None else f'fold{int(fold)}')
    return m.predict(P[DBPAR_FEATS].to_numpy(np.float32), num_threads=1)


def _db_edit_parents_lgb(M, ref_smiles, n_ref_a, enc_lp, spectra, excl_fp, excl_thr, ppm, lib_excl, fold):
    assert n_ref_a is not None and spectra is not None, 'GEN_DBPAR_SCORE=lgb needs n_ref_a and the query spectra'
    assert ppm == 10.0, 'the learned parent ranker was trained on 10 ppm windows'
    C = dbpar_candidates(M, ref_smiles, n_ref_a, enc_lp, spectra, excl_fp=excl_fp, excl_thr=excl_thr, ppm=ppm, lib_excl=lib_excl)
    if C is None or not len(C):
        return []
    P = C[C['pool'].values]
    s = dbpar_score(P, fold)
    z = _zf(np.asarray(s, np.float64))   # scale-free score (fold and all-task models need not share a scale)
    ok = np.flatnonzero(~P['excl'].values)   # strict exclusion after scoring (offline CV strict arm)
    o = ok[np.argsort(-s[ok], kind='stable')][:N_DBPAR]
    sm = P['smiles'].values
    return [(sm[i], float(z[i])) for i in o]


def generate(parents, window_ik14, analog_rows=None, analog_sim=None, M=None, dre_rows=None, dre_sim=None, ref_smiles=None, db_parents=None):
    """parents: list of (smiles, parent_rank, parent_stageA, formula_id); analog_rows/analog_sim: spectral analogs (struct rows,
    best first); M: query neutral mass. Returns DataFrame of novel candidates (not in window_ik14). Analog edits come first so
    that a structure produced by both generators is kept as an edit (edits are not subject to encoder pre-selection).
    ref_smiles: stage-A shortlist structures; with GEN_DEDUP, candidates metric-identical to them or to the edit parents go."""
    seen = set(window_ik14); rows = []; eparents = []
    if ANALOG_EDITS and analog_rows is not None and M is not None:
        rep = rep_smiles()
        eparents = _edit_parents(analog_rows, analog_sim, dre_rows, dre_sim)
        for ark, (sr, sim, isd) in enumerate(eparents):
            for v, e in transform_products(rep[sr], M):
                k = std_ik14(v)
                if k is None or k in seen:
                    continue
                seen.add(k)
                rows.append((v, k, 1, np.nan, np.nan, -1, ark + 1, sim, EDIT_ID.get(e, -1), isd))
        if EDIT2:
            for ark, (sr, sim, isd) in enumerate(eparents[:N_ANALOG2]):
                for v, e in transform_products2(rep[sr], M):
                    k = std_ik14(v)
                    if k is None or k in seen:
                        continue
                    seen.add(k)
                    rows.append((v, k, 2, np.nan, np.nan, -1, ark + 1, sim, -1, isd))
    if db_parents and M is not None:   # gen_src 3: edits of database structures one edit away (parent rank / similarity in the analog columns)
        for prk, (psmi, psc) in enumerate(db_parents):
            for v, e in transform_products(psmi, M):
                k = std_ik14(v)
                if k is None or k in seen:
                    continue
                seen.add(k)
                rows.append((v, k, 3, np.nan, np.nan, -1, prk + 1, psc, EDIT_ID.get(e, -1), np.nan))
    for smi, prk, psc, fid in parents:
        for v in GENERATOR(smi, max_out=MAX_PER_PARENT):
            k = std_ik14(v)
            if k is None or k in seen:
                continue
            seen.add(k)
            rows.append((v, k, 0, prk, psc, fid, np.nan, np.nan, -1, np.nan))
    gen = pd.DataFrame(rows, columns=GEN_COLS)
    if DEDUP:
        gen = dedupe_known(gen, list(ref_smiles if ref_smiles is not None else []) + [rep_smiles()[sr] for sr, _, _ in eparents])
    return gen


skeleton = _metric.skeleton   # moved to metric.py (window-dump labels are a feature concern)


def dedupe_known(gen, ref_smiles):
    """Drop generated candidates that are metric-identical (canonical tautomer IK14) to a reference structure (the stage-A
    shortlist and the edit-parent analogs: database structures, so not novel). Skeleton keys limit canonicalisation to a few."""
    if len(gen) == 0 or not len(ref_smiles):
        return gen
    from metric import canon_ik14
    ref = {}
    for s in ref_smiles:
        k = skeleton(s)
        if k is not None:
            ref.setdefault(k, []).append(s)
    drop = np.zeros(len(gen), bool)
    rkey = {}
    for i, s in enumerate(gen.smiles.values):
        k = skeleton(s)
        if k is None or k not in ref:
            continue
        ck = canon_ik14(s)
        for rs in ref[k]:
            if rs not in rkey:
                rkey[rs] = canon_ik14(rs)
            if ck is not None and ck == rkey[rs]:
                drop[i] = True; break
    return gen[~drop].reset_index(drop=True)


def gen_fps(gen):
    """CPU: packed fingerprints for generated candidates (drops unparseable)."""
    if len(gen) == 0:
        return gen, np.zeros((0, (6311 + 7) // 8), np.uint8)
    fps, ok = cand_fps(gen.smiles.tolist())
    return gen[ok].reset_index(drop=True), fps[ok]


def encoder_select(gen, fps, spectra, enc, mol, dev='cuda', keep=KEEP, r=None):
    """GPU: encoder scores for generated candidates. Isomers and 2-edit chains (gen_src 0/2): keep the top `keep` (all if
    keep<=0) by z+0.5*ll (+0.5*an_max if the stage-1 context r is given; all z-scored within the query); single analog edits
    (gen_src 1): keep the first KEEP_EDIT by analog rank; database edits (gen_src 3): the best KEEP_DB by the same score.
    Output order: pre-selected pool (best first), then analog edits, then database edits."""
    n = len(gen)
    if n == 0:
        return None, None
    with torch.no_grad(), torch.autocast(dev if dev != 'cpu' else 'cpu', dtype=torch.bfloat16):
        lg, z = encode_spectra(enc, spectra, dev)
    with torch.no_grad():
        lp = F.logsigmoid(lg.float()); ln = F.logsigmoid(-lg.float())
        bits = _unpack(torch.from_numpy(fps).to(dev), n)
        ll = (bits @ lp.T + (1 - bits) @ ln.T).cpu().numpy()
        nb = bits.sum(1).clamp_min(1).cpu().numpy()
        cz = (mol(bits) @ z.float().T).cpu().numpy()
    df = gen.copy()
    df['ll_mean'] = ll.mean(1); df['ll_max'] = ll.max(1); df['ll_norm'] = ll.mean(1) / nb
    df['z_mean'] = cz.mean(1); df['z_max'] = cz.max(1)
    pre = (df.z_mean - df.z_mean.mean()) / (df.z_mean.std() + 1e-6) + 0.5 * (df.ll_mean - df.ll_mean.mean()) / (df.ll_mean.std() + 1e-6)
    if r is not None:   # + similarity to the spectral analogs (an_max), which lifts truth coverage at KEEP (C3 proxy)
        cfp = np.unpackbits(fps[:, :512], axis=1).astype(bool)
        T = tanimoto_rows(cfp, R['FPM'][r['analog_rows']])
        am = (T * (r['analog_sim'] ** 3)[None, :]).max(1)
        pre = pre + 0.5 * (am - am.mean()) / (am.std() + 1e-6)
        if PRESEL_DRE and r.get('dre_rows') is not None:
            Td = tanimoto_rows(cfp, R['FPM'][r['dre_rows']])
            dm = (Td * (r['dre_sim'] ** 3)[None, :]).max(1)
            pre = pre + 0.5 * (dm - dm.mean()) / (dm.std() + 1e-6)
    src = df.gen_src.values
    pv = pre.fillna(0).values
    i0 = np.flatnonzero((src != 1) & (src != 3)); i0 = i0[np.argsort(-pv[i0], kind='stable')]   # isomers and 2-edit chains share one budget
    if keep > 0:
        i0 = i0[:keep]
    i1 = np.flatnonzero(src == 1)[:KEEP_EDIT]
    i3 = np.flatnonzero(src == 3); i3 = i3[np.argsort(-pv[i3], kind='stable')][:KEEP_DB]   # database edits: own budget, best first
    idx = np.concatenate([i0, i1, i3])
    return df.iloc[idx].reset_index(drop=True), fps[idx]


def gen_features_cpu(df, fps, spectra, r, qid):
    """CPU: remaining features for selected generated candidates (same columns as DB candidates, priors = 0)."""
    from rdkit.Chem import rdMolDescriptors
    from chem_utils import formula_mass
    df = df.copy()
    df['qid'] = qid; df['db_idx'] = -1; df['label'] = False
    forms = [rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(x)) for x in df.smiles]
    mono = np.array([formula_mass(f) for f in forms])
    if 'FID' not in R:
        R['FID'] = {f: i for i, f in enumerate(R['DB'].formulas)}
    unk = {f: -2 - i for i, f in enumerate(sorted(set(forms) - set(R['FID'])))}
    df['formula_id'] = [R['FID'].get(f, unk.get(f, -1)) for f in forms]
    df['ppm'] = (mono - r['M']) / r['M'] * 1e6; df['abs_ppm'] = df.ppm.abs()
    df['ms_spread'] = r['ms_spread']; df['k'] = len(spectra); df['n_cand'] = r['hi'] - r['lo']
    df['lib_max'] = 0.0; df['lib_same'] = 0.0; df['lib_nref'] = 0.0
    for kk in FEAT_KEYS:
        df[kk] = 0.0
    df['np_likeness'] = -99.0
    df['pop'] = 0.0
    if R['DB'].npl is not None:   # same NP-likeness score as the database column (computed on the fly for novel structures)
        df['npl'] = [np_score(x) for x in df.smiles]
    cand_fp = np.unpackbits(fps[:, :512], axis=1).astype(bool)
    T = tanimoto_rows(cand_fp, R['FPM'][r['analog_rows']])
    w3 = r['analog_sim'] ** 3
    df['an_max'] = (T * w3[None, :]).max(1); df['an_wmean'] = (T * w3[None, :]).sum(1) / (w3.sum() + 1e-9)
    df['an_top1'] = T[:, 0] * r['analog_sim'][0]; df['an_sim1'] = r['analog_sim'][0]; df['an_tmax10'] = T[:, :10].max(1)
    f2 = an2_feats(cand_fp, r['an2_rows'], r['an2_sim'])   # v10 hybrid analogs of the same query (stage-1 / task list)
    for j, c in enumerate(AN2_COLS):
        df[c] = f2[:, j]
    if r.get('dre_rows') is not None:
        fe = dreams_feats(cand_fp, R['FPM'][r['dre_rows']], r['dre_sim'])
        for j, c in enumerate(DRE_COLS):
            df[c] = fe[:, j]
    ff = np.array([formula_feats(f) for f in forms], dtype=np.float32)
    for i, c in enumerate(FORMULA_COLS):
        df[c] = ff[:, i]
    fr = frag_features_cfg(df.smiles.tolist(), spectra)
    df['fr_e1'], df['fr_e2'], df['fr_frac'], df['fr_ok'] = fr[:, 0], fr[:, 1], fr[:, 2], fr[:, 3]
    df['is_gen'] = 1.0
    return df
