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
# log-likelihood of the query; needs enc_lp) | 'simll' (sum of both, z-scored within the prefiltered parents)
EDIT_ID = {e: i for i, e in enumerate(EDIT_NAMES)}
GEN_ENV = ['GEN_VERSION', 'GEN_MODE', 'GEN_PARENTS', 'GEN_MAXV', 'GEN_KEEP', 'GEN_ANALOG', 'GEN_EDIT2', 'GEN_PRESEL_DRE', 'GEN_DEDUP', 'GEN_DBEDIT',
           'GEN_DBPAR', 'GEN_DBPAR_EDIT', 'GEN_KEEP_DB', 'GEN_DBPAR_SCORE']


def gen_config():
    """Generator settings in effect (recorded with the stage-B ranker so inference regenerates candidates the same way)."""
    import transforms
    from featurize import gen_code_md5
    return {'GEN_CODE': gen_code_md5(), 'GEN_VERSION': str(transforms.GEN_VERSION), 'GEN_MODE': os.environ.get('GEN_MODE', 'group'),
            'GEN_PARENTS': str(N_PARENTS), 'GEN_MAXV': str(MAX_PER_PARENT), 'GEN_KEEP': str(KEEP),
            'GEN_ANALOG': '1' if ANALOG_EDITS else '0', 'GEN_EDIT2': '1' if EDIT2 else '0', 'GEN_PRESEL_DRE': '1' if PRESEL_DRE else '0',
            'GEN_DEDUP': '1' if DEDUP else '0', 'GEN_DBEDIT': '1' if DB_EDIT else '0', 'GEN_DBPAR': str(N_DBPAR),
            'GEN_DBPAR_EDIT': str(DBPAR_PER_EDIT), 'GEN_KEEP_DB': str(KEEP_DB), 'GEN_DBPAR_SCORE': DBPAR_SCORE}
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


def db_edit_parents(M, ref_smiles, excl_fp=None, excl_thr=0.7, ppm=10.0, enc_lp=None):
    """Database edit parents for gen_src 3: for every signed edit (substituent add/remove, +-H2) the structure-database window at
    M - delta(edit) is searched; rows are ranked by MACCS Tanimoto to the reference structures (the stage-A top candidates and top
    analogs; max over references), the best DBPAR_PER_EDIT per window are re-scored by Morgan Tanimoto, and the best N_DBPAR rows
    overall are returned as (smiles, score). excl_fp (CV strict class 3): parents with Morgan Tanimoto >= excl_thr to it are skipped."""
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
    picked = {}
    for name, sg, dm in edits:
        lo, hi = DB.window(M - dm, ppm)
        if hi <= lo:
            continue
        mac = np.asarray(DB.maccs[lo:hi])
        inter = _PC[mac[:, None, :] & rmac[None, :, :]].sum(2)
        uni = _PC[mac].sum(1)[:, None] + nr[None, :] - inter
        sim = (inter / np.maximum(uni, 1)).max(1)
        top = np.argsort(-sim, kind='stable')[:DBPAR_PER_EDIT]
        for t in top:
            j = lo + int(t)
            if sim[t] > picked.get(j, -1.0):
                picked[j] = float(sim[t])
    if not picked:
        return []
    rows = np.array(sorted(picked), np.int64)
    smis = DB.smiles(rows)
    keep_s, sims = [], []
    for j, smi in zip(rows, smis):
        m = mol_from_smiles(smi)
        if m is None:
            continue
        fp = _morgan.GetFingerprintAsNumPy(m).astype(bool)
        if excl_fp is not None and (fp & excl_fp).sum() >= excl_thr * max((fp | excl_fp).sum(), 1):
            continue
        keep_s.append(smi); sims.append(float(((fp[None, :] & rmor).sum(1) / np.maximum((fp[None, :] | rmor).sum(1), 1)).max()))
    if not keep_s:
        return []
    score = np.asarray(sims)
    if DBPAR_SCORE in ('ll', 'simll') and enc_lp is not None:   # encoder fingerprint log-likelihood of the query spectra
        lp, ln = enc_lp
        fps, ok = cand_fps(keep_s)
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
