"""Build stage-B training rows: top-K DB candidates (by OOF stage A) + generated regioisomers of the top parents.
C2 tables additionally yield a C3 variant (truth removed from the DB part and from the novelty filter).
Usage: python gen_stageB_data.py --feats a.parquet,b.parquet --oof oofA.parquet --queries q1.parquet,q2.parquet --out work/sb_gen.parquet"""
import sys, os, argparse, time, json, glob
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd, torch
from multiprocessing import get_context
import featurize as FZ
from featurize import R, tanimoto_rows
from pipeline import prep_peaks, consensus_mass, formula_feats, FORMULA_COLS, PPM, cand_fps
from encoder_model import load_encoder, encode_spectra
import genpool as GP
from metric import canon_ik14
from chem_utils import heavy_key

p = argparse.ArgumentParser()
p.add_argument('--feats', required=True)
p.add_argument('--oof', required=True)
p.add_argument('--queries', required=True)
p.add_argument('--out', required=True)
p.add_argument('--enc', default='work/enc_v2/model.pt')
p.add_argument('--topk', type=int, default=40)
p.add_argument('--workers', type=int, default=12)
p.add_argument('--chunk', type=int, default=96)
p.add_argument('--pipeline', action='store_true', help='v12: keep the workers fed continuously (stage 1 / encoder pre-selection / stage 2\n'
               'overlap; results harvested in submission order) instead of a barrier per chunk')
p.add_argument('--limit', type=int, default=0)
p.add_argument('--sample', type=int, default=0, help='random subset of this many queries (seeded), instead of all')
p.add_argument('--diag_only', action='store_true', help='only report truth coverage of the generated pool (no features)')
p.add_argument('--dreams', action='store_true', help='DreaMS analogs: union edit parents + dre_* features for generated rows')
p.add_argument('--rankerA', default='', help='stage-A fold models (cv_ranker --save_models): C3/C3S tasks are re-scored without the\n'
               'removed rows (truth, and similar structures for C3S) by the fold model that holds the structure out, as at test time')
p.add_argument('--c3l', action='store_true', help='also a library-strict class-3 variant (C3L, trained and evaluated): truth removed from the\n'
               'database, every structure with Morgan Tanimoto >= 0.7 to it hidden from the LIBRARY (as C3S) but kept in the database -\n'
               'the situation of real novel natural products (library one-edit reach 4%, database reach ~50%)')
p.add_argument('--c3s', action='store_true', help='also a strict class-3 variant (C3S, evaluation only): every structure with Morgan\n'
               'Tanimoto >= 0.7 to the truth is removed from the database candidates and from the library')
p.add_argument('--only_variants', default='', help='comma-separated variants to build (e.g. C3L): an increment to merge with an existing\n'
               'stage-B table built by the same generator code; tasks are independent per (qid, variant), so the rows equal a full run\'s')
p.add_argument('--dump_parents', default='', help='v13: write the learned parent-ranker candidate table (genpool.dbpar_candidates with the\n'
               'task\'s production references, C3S stage-A filtering, library exclusions and excl_fp) of every --dump_variants task to\n'
               'this parquet (+ .json sidecar); the generated output is unchanged. Needs GEN_DBEDIT=1.')
p.add_argument('--dump_variants', default='C3S,C3L')
p.add_argument('--dump_k', type=int, default=100, help='dumped candidates: per-window MACCS top-K (= GEN_DBPAR_EDIT of the learned mode)')
p.add_argument('--dump_k0', type=int, default=40, help='per-window top-K0 always in the pool, rows of the simll feature (= GEN_DBPAR_K0)')
p.add_argument('--dump_pool', type=int, default=400, help='pool: union of the top-N by z Morgan / z ll / simll (= GEN_DBPAR_POOL)')
p.add_argument('--dump_pool_only', action='store_true', help='write only the pool rows (the ranker trains and scores on them)')
args = p.parse_args()
ONLY = set(v for v in args.only_variants.split(',') if v)
DUMP_V = set(v for v in args.dump_variants.split(',') if v) if args.dump_parents else set()
DBG = os.environ.get('CASMI_DBPAR_DEBUG', '')   # tests only: per-task pickles of the database-edit parent inputs and outputs
W = 'work'
FZ.load_resources(W, os.environ.get('CASMI_STRUCTDB', f'{W}/structdb'))
DS = pd.read_parquet(f'{W}/train_ds.parquet', columns=['spec_idx', 'adduct_id', 'pos', 'ce_min', 'ce_max', 'ce_n', 'prec_mz', 'lib', 'instr_id'])
META_STD = pd.read_parquet(f'{W}/train_meta2.parquet', columns=['inchikey14']).inchikey14.values
MZ = np.load(f'{W}/spec_mz.npy', mmap_mode='r'); IT = np.load(f'{W}/spec_int.npy', mmap_mode='r'); OFF = np.load(f'{W}/spec_off.npy', mmap_mode='r')
# realistic precursor errors for libraries that store theoretical m/z (prep_cv_prec_noise.py); CASMI_CV_PREC_NOISE=0 disables
PREC_NOISE = np.load(f'{W}/cv_prec_noise.npy') if os.environ.get('CASMI_CV_PREC_NOISE', '1') == '1' else np.zeros(len(DS))
_rep = pd.read_parquet(f'{W}/train_struct_rep.parquet', columns=['ik14_metric', 'molecular_formula'])
TFORM = dict(zip(_rep.ik14_metric, _rep.molecular_formula))   # truth formula by metric IK14 (= qid prefix)


def query_spectra(rows):
    out = []
    for r in rows:
        i = DS.spec_idx.values[r]; a, b = OFF[i], OFF[i + 1]
        prec = DS.prec_mz.values[r] * (1 + PREC_NOISE[r] * 1e-6)
        mz, it = prep_peaks(np.asarray(MZ[a:b]), np.asarray(IT[a:b]), prec)
        out.append(dict(mz=mz, it=it, prec=prec, adduct=R['ADD'][DS.adduct_id.values[r]], adduct_id=int(DS.adduct_id.values[r]),
                        pos=int(DS.pos.values[r]), instr_id=int(DS.instr_id.values[r]), ce_min=float(np.nan_to_num(DS.ce_min.values[r], nan=-1)),
                        ce_max=float(np.nan_to_num(DS.ce_max.values[r], nan=-1)), ce_n=float(DS.ce_n.values[r])))
    return out


DS_MET = pd.read_parquet(f'{W}/train_ds.parquet', columns=['ik14']).ik14.values
BY_MET = pd.Series(np.arange(len(DS_MET))).groupby(DS_MET).indices
COPY_EXCL = os.environ.get('CASMI_COPY_EXCL', '1') == '1'   # identical re-deposited copies of a query spectrum (any annotation)
MIRROR_THR = float(os.environ.get('CASMI_C1_MIRROR_THR', '0'))   # off by default: removing only the truth's twins taught rankers that
# lib_max >= 0.97 means decoy (no in-distribution gain; audit critic #0)   # <= 0 disables the mirror exclusion


def excl_rows_for(q, cond, truth_std, truth_met=None):
    excl = R['LIB'].by_ik.get(truth_std, np.zeros(0, int))
    if truth_met is not None:
        excl = np.union1d(excl, BY_MET.get(truth_met, np.zeros(0, int)))
    if cond == 'C1':
        excl = excl[DS.lib.values[excl] == q['src_lib']]
    elif cond == 'C1s':
        excl = np.zeros(0, int)
    return np.union1d(excl, np.asarray(q['rows']))


def task_excl(task):
    """Library rows hidden from the analog searches of this task (the table's condition; C3/C3S hide the truth like C2, C3S also
    hides every structure similar to the truth: task[8])."""
    qid, cond, variant, rows, src_lib = task[:5]
    truth_std = META_STD[DS.spec_idx.values[rows[0]]]
    excl = excl_rows_for({'rows': rows, 'src_lib': src_lib}, cond if variant not in ('C3', 'C3S', 'C3L') else 'C2', truth_std,
                         qid.rsplit('_', 1)[0] if variant in ('C1', 'C2', 'C3', 'C3S', 'C3L') else None)   # C1: of src_lib only
    if variant in ('C1', 'C1s') and MIRROR_THR > 0:   # as run_features.work1: drop re-deposited copies of the query measurement
        allt = np.union1d(R['LIB'].by_ik.get(truth_std, np.zeros(0, int)), BY_MET.get(qid.rsplit('_', 1)[0], np.zeros(0, int)))
        excl = np.union1d(excl, R['LIB'].mirror_rows(np.setdiff1d(allt, excl), query_spectra(rows), MIRROR_THR))
    if COPY_EXCL:   # as run_features.work1: identical copies of a query spectrum (any annotation)
        excl = np.union1d(excl, R['LIB'].copy_rows(rows))
    return np.union1d(excl, task[8]) if len(task) > 8 and task[8] is not None else excl


_FPK = None


_FPK64 = None


def similar_struct_rows(truth_sr, thr=0.7):
    """Training-structure rows with Morgan (4096) Tanimoto >= thr to the truth's structure row. v12: the packed fingerprints are held
    once as uint64 words and counted with np.bitwise_count (the v11 version re-read 140 MB and counted bytes on every call; same rows)."""
    global _FPK64
    if _FPK64 is None:
        _FPK64 = np.ascontiguousarray(np.load(f'{W}/train_struct_fp_packed.npy', mmap_mode='r')[:, :512]).view(np.uint64)
    t = _FPK64[truth_sr]
    inter = np.bitwise_count(_FPK64 & t).sum(1, dtype=np.int64); union = np.bitwise_count(_FPK64 | t).sum(1, dtype=np.int64)
    return np.flatnonzero(inter >= thr * np.maximum(union, 1))


def file_md5(path):
    import hashlib
    h = hashlib.md5()
    with open(path, 'rb') as fh:
        for blk in iter(lambda: fh.read(1 << 24), b''):
            h.update(blk)
    return h.hexdigest()


def qfold(qid):
    """Pipeline structure fold of a query (train_ranker_utils.struct_fold of the qid prefix, 5 folds, seed 0; as stage A / B)."""
    from train_ranker_utils import struct_fold
    return int(struct_fold([qid.rsplit('_', 1)[0]], 5, 0)[0])


CV3 = {'full_refcounts': True}   # set in main() from the feature tables' fcfg 'cv' (before the workers fork)
LIB_COLS = ['lib_max', 'lib_same', 'lib_nref', 'in_tr', 'tr_nspec', 'tr_nlib', 'tr_e180']


def lib_feats(ik, spectra, excl):
    """Library features of one database structure under a library exclusion, exactly as the stage-A tables compute them
    (featurize.stage1: LIB.match / LIB.remaining, score_shortlist columns; run_features full_counts when the tables were built with
    refcounts 'full': a structure with spectra left carries its FULL counts). Returns {LIB_COLS: value}."""
    LIB = R['LIB']
    best, same, nrem = LIB.match(ik, spectra, exclude_rows=excl)
    if CV3['full_refcounts']:
        n, nl, e = LIB.remaining(ik, exclude_rows=None) if nrem > 0 else (0, 0, False)
    else:
        n = nrem; _, nl, e = LIB.remaining(ik, exclude_rows=excl)
    return dict(lib_max=best, lib_same=same, lib_nref=n, in_tr=float(n > 0), tr_nspec=n, tr_nlib=nl, tr_e180=float(e))


def hide_library_relatives(gg, removed, spectra, lib_ex, extra):
    """GEN_C3_HIDDEN (parent-ranker audit F1/F2), database rows of a C3S / C3L task: the task hides the library spectra of every training
    structure similar to the truth (extra = task[8]), but the rows' stage-A library features come from the C2 table, where those spectra
    were visible (hidden relatives kept their spectral match and became generation parents / database-edit references). (1) Rows absent
    from this task's database (genpool.hidden_absent: in the structure database only through the training library, every spectrum
    hidden) leave the list and join `removed` (window features); (2) rows with library spectra among `extra` get their library features
    (LIB_COLS) recomputed under the task exclusion (lib_feats); rescore_without then refreshes the query context (qc_lib_*) and
    re-scores. Returns gg, removed, IK14 keys of the dropped rows (also absent from the novelty window), and a record for tests."""
    DB, LIB = R['DB'], R['LIB']
    dbi = gg.db_idx.values.astype(np.int64)
    ab = GP.hidden_absent(dbi, lib_ex)
    rec = dict(dropped=dbi[ab].copy(), relib=np.zeros(0, np.int64))
    gone = {x.decode() for x in DB.ik14[dbi[ab]]} if ab.any() else set()
    if ab.any():
        removed = pd.concat([removed, gg[ab]])
        gg = gg[~ab].copy(); dbi = dbi[~ab]
    extra = np.asarray(extra if extra is not None else np.zeros(0, np.int64), np.int64)
    if len(gg) and len(extra):
        pos, vals = [], []
        for i in np.flatnonzero(np.asarray(DB.f['in_tr'][dbi]) > 0):   # featurize.stage1 loops over the same rows (static in_tr)
            ik = DB.ik14[dbi[i]].decode()
            rows = LIB.by_ik.get(ik)
            if rows is not None and np.isin(rows, extra).any():
                pos.append(i); vals.append(lib_feats(ik, spectra, lib_ex))
        if pos:
            pos = np.asarray(pos)
            for c in LIB_COLS:
                if c in gg:
                    col = gg[c].to_numpy(copy=True); col[pos] = np.asarray([v[c] for v in vals], dtype=col.dtype); gg[c] = col
            rec['relib'] = dbi[pos]
    return gg, removed, gone, rec


def cpu_part(task):
    """task: (qid, cond, variant, rows, src_lib, parents, pos_keys, dre) -> generated candidates + context (no encoder)."""
    qid, cond, variant, rows, src_lib, parents, pos_keys, dre = task[:8]
    spectra = query_spectra(rows)
    truth_std = META_STD[DS.spec_idx.values[rows[0]]]
    M, ms = consensus_mass(spectra)
    lo, hi = R['DB'].window(M, PPM)
    win = set(x.decode() for x in R['DB'].ik14[lo:hi])
    if variant in ('C3', 'C3S', 'C3L'):   # the truth and its tautomer copies (C3S: and all similar structures) are absent from the database
        win.discard(truth_std); win.difference_update(pos_keys)
    lib_ex = task_excl(task)   # library rows hidden in this task (analog searches; v13: parent library-membership features)
    al = FZ.analog_lists(spectra, lib_ex)   # binned (edit parents, an_*) and v10 hybrid (an2_*) lists, task exclusions
    arows, asim = al['analog_rows'], al['analog_sim']
    drows, dsim = dre if dre is not None else (None, None)
    top = None
    deferred = task[11] if len(task) > 11 else None
    c3dbg = None
    if deferred is not None:   # v12: C3S / C3L database rows, moved here from the serial main loop (same lists, same exclusions):
        # analog features under the task exclusions, held-out stage-A re-scoring, then the top-K rows and the generation parents
        gg, removed = deferred['gg'], deferred['removed']
        if GP.C3_HIDDEN and len(gg):   # v13 audit F1/F2: hidden library relatives as a real class-3 query sees them (off: src_v12 rows)
            lib_before = gg[['db_idx'] + [c for c in LIB_COLS if c in gg]].copy() if DBG else None
            gg, removed, gone, c3dbg = hide_library_relatives(gg, removed, spectra, lib_ex, task[8])
            win.difference_update(gone)
            if DBG:   # tests: the rows as received, the C2-equivalent exclusion (task without task[8]) and the result
                c3dbg.update(lib_before=lib_before, lib_after=gg[['db_idx'] + [c for c in LIB_COLS if c in gg]].copy(),
                             extra=np.asarray(task[8]), base_ex=task_excl(task[:8]), gone=sorted(gone))
        if len(gg):   # Morgan bits of the rows recomputed here (deterministic; carrying them for every queued task cost ~15 GB)
            from fingerprints import _morgan, mol_from_smiles
            cbk = np.stack([_morgan.GetFingerprintAsNumPy(m_).astype(bool) if (m_ := mol_from_smiles(x)) is not None else np.zeros(4096, bool)
                            for x in gg.smiles])
            T = FZ.tanimoto_rows(cbk, R['FPM'][al['analog_rows']]); sm = al['analog_sim']; w3 = sm ** 3
            for c_, v_ in (('an_max', (T * w3[None, :]).max(1)), ('an_wmean', (T * w3[None, :]).sum(1) / (w3.sum() + 1e-9)),
                           ('an_top1', T[:, 0] * sm[0]), ('an_sim1', np.full(len(T), sm[0])), ('an_tmax10', T[:, :10].max(1))):
                gg[c_] = v_.astype(np.float32)
            gg['w_an_max'] = gg['an_max']; gg['w_an_tmax10'] = gg['an_tmax10']   # equal to an_* on shortlist rows
            f2 = FZ.an2_feats(cbk, al['an2_rows'], al['an2_sim'])
            for j_, c_ in enumerate(FZ.AN2_COLS):
                gg[c_] = f2[:, j_]
            if dre is not None and 'dre_max' in gg:   # the task's DreaMS analogs carry the same exclusions (main process, per chunk)
                fe = FZ.dreams_feats(cbk, R['FPM'][drows], dsim)
                for j_, c_ in enumerate(FZ.DRE_COLS):
                    gg[c_] = fe[:, j_].astype(np.float32)
                gg['w_dre_max'] = gg['dre_max']; gg['w_dre_tmax10'] = gg['dre_tmax10']   # equal on shortlist rows
            if RANKA:
                gg = rescore_without(gg, removed, qid)
        gg = gg.sort_values('stageA', ascending=False)
        top = gg.head(args.topk).copy(); top['cond'] = variant; top['is_gen'] = 0.0
        par = gg.head(GP.N_PARENTS)
        parents = [(s_, k + 1, sc, fid) for k, (s_, sc, fid) in enumerate(zip(par.smiles, par.stageA, par.formula_id))]
        task = task[:5] + (parents,) + task[6:9] + (gg.smiles.tolist() if GP.DEDUP else None,) + task[10:]
    dbp = None; dump = None
    if GP.DB_EDIT:   # gen_src 3: database edit parents near the stage-A top candidates and the top hybrid analogs
        refs = [x[0] for x in parents] + [GP.rep_smiles()[sr] for sr in al['an2_rows'][:10]]
        exfp = None
        if variant == 'C3S':   # strict class 3: no parent similar to the truth (Morgan Tanimoto >= 0.7, label drawing)
            global _FPK
            if _FPK is None:
                _FPK = np.load(f'{W}/train_struct_fp_packed.npy', mmap_mode='r')[:, :512]
            exfp = np.unpackbits(np.asarray(_FPK[int(R['STRUCT_ROW'][rows[0]])])).astype(bool)
        elp = task[10] if len(task) > 10 else None   # encoder log-probabilities (present for ll / simll / lgb, and for dumped tasks)
        fold = qfold(qid) if GP.DBPAR_SCORE == 'lgb' or variant in DUMP_V else None
        # v13: 'lgb' scores with the fold model that held this structure out (struct_fold; out-of-fold in CV generation); the other modes
        # get enc_lp exactly when src_v12 passed it (ll / simll) and ignore the extra arguments
        dbp = GP.db_edit_parents(M, refs, excl_fp=exfp, enc_lp=elp if GP.DBPAR_SCORE != 'sim' else None, fold=fold, spectra=spectra,
                                 n_ref_a=len(parents), lib_excl=lib_ex)
        if variant in DUMP_V:   # training rows of the learned parent ranker: the same task inputs, learned-mode candidates
            dump = GP.dbpar_candidates(M, refs, len(parents), elp, spectra, excl_fp=exfp, lib_excl=lib_ex, K=args.dump_k, K0=args.dump_k0,
                                       pool=args.dump_pool)
            if dump is not None:
                n_abs = int(dump.attrs.pop('n_absent', 0))   # window rows GEN_C3_HIDDEN removed (task column: OOF check without them)
                sig = (dump['in_pc'].values == 0) & (dump['in_coc'].values == 0) & (dump['in_tr'].values == 0)
                if sig.any():   # audit F1 guard: in_pc = in_coc = in_tr = 0 only for structures without library spectra at all (as at inference)
                    bad = [int(j) for j in dump['db_row'].values[sig] if len(R['LIB'].by_ik.get(R['DB'].ik14[int(j)].decode(), ())) > 0]
                    assert not bad, (f'{qid} {variant}: candidate rows {bad[:5]} carry in_pc = in_coc = in_tr = 0 although the structure has '
                                     f'library spectra (CV-only knockout signature; GEN_C3_HIDDEN must drop them)')
                if args.dump_pool_only:
                    dump = dump[dump['pool'].values].reset_index(drop=True)
                n_ = len(dump)   # task columns: truth_sr / struct are for labelling and folds only (never features)
                head = pd.DataFrame({'qid': np.full(n_, qid, dtype=object), 'cond': np.full(n_, variant, dtype=object),
                                     'struct': np.full(n_, qid.rsplit('_', 1)[0], dtype=object), 'fold': np.full(n_, fold, np.int8),
                                     'truth_sr': np.full(n_, int(R['STRUCT_ROW'][rows[0]]), np.int32), 'M': np.full(n_, M, np.float64),
                                     'n_ref_a': np.full(n_, len(parents), np.int8), 'n_ref': np.full(n_, len(refs), np.int8),
                                     'n_absent': np.full(n_, n_abs, np.int32)})
                dump = pd.concat([head, dump], axis=1)
        if DBG:   # tests: everything db_edit_parents / dbpar_candidates saw, and the parents production kept
            import pickle
            pickle.dump(dict(qid=qid, variant=variant, M=M, refs=refs, n_ref_a=len(parents), enc_lp=elp, spectra=spectra, excl_fp=exfp,
                             lib_excl=lib_ex, fold=fold, dbp=dbp, score_mode=GP.DBPAR_SCORE, c3_hidden=GP.C3_HIDDEN, c3=c3dbg,
                             parents=parents),
                        open(os.path.join(DBG, f'{qid}__{variant}.pkl'), 'wb'))
    gen = GP.generate(parents, win, arows, asim, M, drows, dsim, ref_smiles=task[9] if len(task) > 9 else None, db_parents=dbp)
    gen, gfps = GP.gen_fps(gen)
    r = dict(M=M, ms_spread=float(np.ptp(ms) / M * 1e6) if len(ms) > 1 else 0.0, lo=lo, hi=hi, analog_rows=arows, analog_sim=asim,
             dre_rows=drows, dre_sim=dsim, an2_rows=al['an2_rows'], an2_sim=al['an2_sim'])
    return qid, cond, variant, spectra, truth_std, gen, gfps, r, top, dump


def _formula_of(smi):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    m = Chem.MolFromSmiles(smi)
    return CalcMolFormula(m) if m is not None else ''


def cpu_part2(item):
    """Features of the selected generated candidates; label = metric identity with the truth (canon_ik14 on same-formula rows)."""
    df, fps, spectra, r, qid = item
    gf = GP.gen_features_cpu(df, fps, spectra, r, qid)
    truth_met = qid.rsplit('_', 1)[0]
    thk = heavy_key(TFORM.get(truth_met, '')) or '!'
    fv = R['DB'].formulas
    hk = np.array([heavy_key(fv[x]) if x >= 0 else heavy_key(_formula_of(s)) for x, s in zip(gf.formula_id.values, gf.smiles.values)], dtype=object)
    same = hk == thk   # same heavy atoms as the truth (protonation / charge ignored, as by the metric)
    lab = np.zeros(len(gf), bool)
    lab[same] = [canon_ik14(x) == truth_met for x in gf.smiles.values[same]]
    gf['label'] = lab
    return gf


def enc_logprobs(spectra):
    """Per-spectrum fingerprint log-probabilities (log sigmoid of the encoder logits, bit on / off) for genpool.db_edit_parents."""
    import torch.nn.functional as F_
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        lg, _ = encode_spectra(ENC['enc'], spectra, 'cuda')
    lg = lg.float()
    return F_.logsigmoid(lg).cpu().numpy(), F_.logsigmoid(-lg).cpu().numpy()


ENC = {}
RANKA = {}
# window-level stage-1 features (featurize.score_shortlist): rank = share of the whole window strictly greater (rank_desc on the
# value after the fill shown), zq = z-score over the window
WIN_RK = {'ll_mean_rk': ('ll_mean', None), 'z_mean_rk': ('z_mean', None), 'pop_rk': ('pop', None), 'npl_rk': ('npl', -99.0),
          'w_an_max_rk': ('w_an_max', 0.0), 'w_dre_max_rk': ('w_dre_max', 0.0)}
WIN_ZQ = ['ll_mean', 'z_mean', 'pop']


def window_without(gg, removed):
    """Window-level features of the remaining rows when the removed rows are deleted from the candidate window: n_cand, formula
    counts, window ranks (exact: the removed rows' values are known) and window z-scores (window mean/std recovered from two rows)."""
    m = len(removed)
    if m == 0 or len(gg) == 0:
        return gg
    n = float(gg['n_cand'].iloc[0]); n2 = max(n - m, 1.0)
    for rk, (c, fill) in WIN_RK.items():
        if rk not in gg or c not in gg:
            continue
        x = gg[c].values.astype(np.float64); xr = removed[c].values.astype(np.float64)
        if fill is not None:
            x = np.nan_to_num(x, nan=fill); xr = np.nan_to_num(xr, nan=fill)
        x = np.where(np.isnan(x), -np.inf, x); xr = np.where(np.isnan(xr), -np.inf, xr)
        gg[rk] = (np.rint(gg[rk].values * n) - (xr[None, :] > x[:, None]).sum(1)) / n2
    for c in WIN_ZQ:
        zc = c + '_zq'
        if zc not in gg or c not in gg:
            continue
        allx = np.concatenate([gg[c].values, removed[c].values]).astype(np.float64)
        allz = np.concatenate([gg[zc].values, removed[zc].values]).astype(np.float64)
        i, j = int(np.argmax(allx)), int(np.argmin(allx))
        if not allx[i] > allx[j] or not allz[i] > allz[j]:
            continue
        s = (allx[i] - allx[j]) / (allz[i] - allz[j]); mu = allx[i] - allz[i] * s; sd = max(s - 1e-6, 0.0)
        xr = removed[c].values.astype(np.float64)
        mu2 = (n * mu - xr.sum()) / n2
        var2 = max((n * (sd ** 2 + mu ** 2) - (xr ** 2).sum()) / n2 - mu2 ** 2, 0.0)
        gg[zc] = (gg[c].values.astype(np.float64) - mu2) / (np.sqrt(var2) + 1e-6)
    for fid, cnt in removed.formula_id.value_counts().items():
        mm = gg.formula_id.values == fid
        gg.loc[mm, 'form_count'] = gg.loc[mm, 'form_count'] - cnt
    gg['n_cand'] = n2
    gg['form_frac'] = gg['form_count'] / n2
    return gg


def rescore_without(gg, removed, qid):
    """Stage-A scores of the remaining shortlist rows when the removed rows (the truth, plus similar structures for C3S) are absent from
    the database, as for a real class-3 molecule: window-level features, shortlist-relative fragmentation features and the query
    context are recomputed, then the fold model that held this structure out re-scores the rows (OOF semantics, as cv_ranker)."""
    from train_ranker_utils import struct_fold
    if len(gg) == 0:   # e.g. C3S of a small window: every candidate was the truth or similar to it
        return gg
    gg = window_without(gg.copy(), removed)
    for c in ['fr_e1', 'fr_e2', 'fr_frac']:
        v = gg[c].values; gg[c + '_gap'] = v - v.max(); gg[c + '_rk'] = FZ.rank_desc(v)
    gg = FZ.add_query_context(gg)
    gg = FZ.add_an2_ranks(gg)   # v10: within-shortlist ranks of the hybrid analog features over the remaining rows
    k = int(struct_fold([qid.rsplit('_', 1)[0]], len(RANKA['models']), 0)[0])
    gg['stageA'] = RANKA['models'][k].predict(gg[RANKA['feats']])
    return gg


def main():
    assert not args.dump_parents or (GP.DB_EDIT and args.dump_parents.endswith('.parquet')), '--dump_parents needs GEN_DBEDIT=1 and a .parquet path'
    assert not args.dump_parents or GP.C3_HIDDEN, ('--dump_parents needs GEN_C3_HIDDEN=1: without it hidden training-only relatives of the truth '
                                                   'carry a CV-only in_pc = in_coc = in_tr = 0 signature (parent-ranker audit F1)')
    assert not (GP.C3_HIDDEN and (args.c3s or args.c3l)) or args.rankerA, \
        'GEN_C3_HIDDEN recomputes C3S / C3L library features: --rankerA is needed to re-score the rows (stage-A order and parents)'
    tcv = [json.load(open(f.replace('.parquet', '.fcfg.json'))).get('cv', {}) if os.path.exists(f.replace('.parquet', '.fcfg.json')) else {}
           for f in args.feats.split(',')]
    if GP.C3_HIDDEN:   # the library-feature recomputation follows the tables' reference-count semantics
        rc = {c.get('refcounts', 'post_exclusion') for c in tcv}   # tables written before the key existed used post-exclusion counts (v9)
        assert len(rc) == 1, f'feature tables built with different library reference counts: {rc}'
        CV3['full_refcounts'] = rc.pop() == 'full'
    d = pd.concat([pd.read_parquet(f) for f in args.feats.split(',')], ignore_index=True)
    d = d.merge(pd.read_parquet(args.oof), on=['qid', 'cond', 'db_idx'], how='inner')
    if args.sample:
        qs_all = np.sort(d.qid.unique()); keep_q = set(np.random.default_rng(0).choice(qs_all, min(args.sample, len(qs_all)), replace=False))
        d = d[d.qid.isin(keep_q)]
    qs = pd.concat([pd.read_parquet(f) for f in args.queries.split(',')]).drop_duplicates('qid').set_index('qid')
    from train_ranker_utils import read_fcfg, write_fcfg
    fcfg = read_fcfg(args.feats.split(','))
    assert fcfg == FZ.feature_config(), f'feature tables {fcfg} vs this run {FZ.feature_config()}: generated rows would be featurized differently'
    if args.rankerA:
        import lightgbm as lgb
        RANKA['feats'] = json.load(open(f'{args.rankerA}/features.json'))['features']
        RANKA['models'] = [lgb.Booster(model_file=f) for f in sorted(glob.glob(f'{args.rankerA}/lgb_seed*.txt'))]
        cfgA = json.load(open(f'{args.rankerA}/features.json'))
        assert cfgA.get('fcfg') == fcfg, f"stage-A models {cfgA.get('fcfg')} vs feature tables {fcfg}"
        assert cfgA.get('folds', 5) == len(RANKA['models']) and cfgA.get('fold_seed', 0) == 0, 'fold models / fold map mismatch'
        print('C3/C3S re-scoring with', len(RANKA['models']), 'stage-A fold models', flush=True)
    else:
        print('WARNING: no --rankerA; C3/C3S tasks reuse stage-A scores computed with the truth present', flush=True)
    GP.rep_smiles()
    R['FID'] = {f: i for i, f in enumerate(R['DB'].formulas)}   # built once before forking
    if args.dreams:
        FZ.enable_dreams(f'{W}/dreams_lib.npy', 'ext/weights/dreams/embedding_model.ckpt')
        FZ._dreams_ready('cuda')
    vocab = json.load(open(f'{W}/vocab.json'))
    enc, mol = load_encoder(args.enc, len(vocab['ADDUCT_LIST']), len(vocab['INSTR']))
    ENC['enc'] = enc
    tasks, db_parts = [], []
    if args.c3s or args.c3l:
        from fingerprints import _morgan, mol_from_smiles
        STRUCT_ROW = pd.read_parquet(f'{W}/train_ds.parquet', columns=['struct_row']).struct_row.values
        lib_rows_of = pd.Series(np.arange(len(STRUCT_ROW))).groupby(STRUCT_ROW).indices
    for (qid, cond), g in d.groupby(['qid', 'cond'], sort=False):
        variants = (['C2', 'C3'] + (['C3S'] if args.c3s else []) + (['C3L'] if args.c3l else [])) if cond == 'C2' else [cond]
        q = qs.loc[qid]
        for v in variants:
            if ONLY and v not in ONLY:
                continue
            gg = g[~g.label] if v in ('C3', 'C3S', 'C3L') else g
            extra = None
            pos_keys = {x.decode() for x in R['DB'].ik14[g.db_idx.values[g.label.values]]}
            if v in ('C3S', 'C3L'):
                tsr = int(STRUCT_ROW[np.asarray(q['rows'])[0]])
                if v == 'C3S':   # strict: similar structures are absent from the database too (Morgan bits needed for this filter only)
                    cb = np.stack([_morgan.GetFingerprintAsNumPy(mol_from_smiles(x)).astype(bool) if mol_from_smiles(x) is not None
                                   else np.zeros(4096, bool) for x in gg.smiles])
                    tb = np.unpackbits(np.load(f'{W}/train_struct_fp_packed.npy', mmap_mode='r')[tsr, :512]).astype(bool)
                    tan = (cb & tb).sum(1) / np.maximum((cb | tb).sum(1), 1)
                    pos_keys |= {x.decode() for x in R['DB'].ik14[gg.db_idx.values[tan >= 0.7]]}
                    gg = gg[tan < 0.7].copy()
                else:            # C3L: database relatives stay (only their library spectra are hidden)
                    gg = gg.copy()
                sim = similar_struct_rows(tsr)
                extra = np.concatenate([lib_rows_of[x] for x in sim if x in lib_rows_of]) if len(sim) else np.zeros(0, int)
                deferred = dict(gg=gg, removed=g[~g.index.isin(gg.index)])   # v12: features done in the worker (cpu_part)
            if v in ('C3S', 'C3L'):   # deferred: database rows, parents and dedup list come from the worker
                tasks.append((qid, cond, v, np.asarray(q['rows']), q['src_lib'], None, pos_keys, None, extra, None, None, deferred))
                continue
            if v == 'C3' and RANKA and len(gg):
                gg = rescore_without(gg, g[~g.index.isin(gg.index)], qid)
            gg = gg.sort_values('stageA', ascending=False)
            top = gg.head(args.topk).copy()   # C3S keeps its database rows too: evaluated like a real class-3 list (DB + generated)
            top['cond'] = v; top['is_gen'] = 0.0
            db_parts.append(top)
            par = gg.head(GP.N_PARENTS)
            parents = [(s, k + 1, sc, fid) for k, (s, sc, fid) in enumerate(zip(par.smiles, par.stageA, par.formula_id))]
            tasks.append((qid, cond, v, np.asarray(q['rows']), q['src_lib'], parents, pos_keys, None, extra,
                          gg.smiles.tolist() if GP.DEDUP else None, None, None))
    if args.limit:
        tasks = tasks[:args.limit]
    print('tasks', len(tasks), flush=True)
    gen_parts = []; diag = []; t0 = time.time()
    if GP.DB_EDIT and GP.DBPAR_SCORE == 'lgb':   # v13 learned parent ranker: fold models (CV generation) loaded before forking
        pcfg = GP.dbpar_preload(folds=True)
        assert int(pcfg['folds']) == 5 and int(pcfg.get('fold_seed', 0)) == 0, 'parent-ranker folds must be the pipeline struct_fold (5, seed 0)'
        em = file_md5(args.enc)
        assert em == pcfg.get('enc_md5'), (f'--enc {args.enc} ({em}) is not the encoder the parent ranker was trained with '
                                           f"({pcfg.get('enc')}, {pcfg.get('enc_md5')}): its ll features would be on another scale")
        print('database-edit parents: learned ranker', GP.DBPAR_MODEL, 'md5', GP.dbpar_model_md5(), '(fold models by struct_fold)', flush=True)
    DUMP = dict(w=None, schema=None, buf=[], rows=0, tasks=0, total=0)

    def dump_add(df):
        """Main process: buffer one task's candidate table; flushed to the --dump_parents parquet in row groups."""
        if df is None:
            return
        DUMP['buf'].append(df); DUMP['rows'] += len(df); DUMP['tasks'] += 1
        if DUMP['rows'] >= 300000:
            dump_flush()

    def dump_flush():
        if not DUMP['buf']:
            return
        import pyarrow as pa, pyarrow.parquet as pq
        t = pa.Table.from_pandas(pd.concat(DUMP['buf'], ignore_index=True), preserve_index=False)
        if DUMP['w'] is None:
            DUMP['schema'] = t.schema; DUMP['w'] = pq.ParquetWriter(args.dump_parents, t.schema)
        DUMP['w'].write_table(t.cast(DUMP['schema']))
        DUMP['total'] += t.num_rows; DUMP['buf'] = []; DUMP['rows'] = 0

    def select_one(res1):
        """Main process: encoder pre-selection + diagnostics for one stage-1 result -> stage-2 item (or None)."""
        qid, cond, v, spectra, truth_std, gen, gfps, r, top_db = res1[:9]
        dump_add(res1[9] if len(res1) > 9 else None)
        if top_db is not None:
            db_parts.append(top_db)
        sel, sfps = GP.encoder_select(gen, gfps, spectra, enc, mol, keep=0, r=r)
        if sel is None:
            diag.append((qid, v, 0, -1, -1, -1)); return None
        h0 = np.flatnonzero((sel.gen_ik14.values == truth_std) & (sel.gen_src.values != 1) & (sel.gen_src.values != 3))
        h1 = np.flatnonzero((sel.gen_ik14.values == truth_std) & (sel.gen_src.values == 1))
        h3 = np.flatnonzero((sel.gen_ik14.values == truth_std) & (sel.gen_src.values == 3))
        diag.append((qid, v, len(gen), int(h0[0]) if len(h0) else -1, int(h1[0]) if len(h1) else -1, int(h3[0]) if len(h3) else -1))
        if args.diag_only:
            return None
        src = sel.gen_src.values
        iso = (src != 1) & (src != 3)
        keep = np.flatnonzero((iso & (np.cumsum(iso) <= GP.KEEP)) | (src == 1) | (src == 3))
        sel, sfps = sel.iloc[keep].reset_index(drop=True), sfps[keep]
        return (sel, sfps, spectra, r, qid), v

    def need_elp(t):   # encoder log-probabilities: parent scoring 'll' / 'simll' / 'lgb', and every dumped task (ll features)
        return GP.DB_EDIT and (GP.DBPAR_SCORE in ('ll', 'simll', 'lgb') or t[2] in DUMP_V)

    def prep(t):   # main process (GPU): the task's DreaMS analogs and encoder log-probabilities
        if args.dreams:
            t = t[:7] + (FZ.dreams_analogs(query_spectra(t[3]), task_excl(t), 'cuda'),) + t[8:]
        if need_elp(t):
            t = t[:10] + (enc_logprobs(query_spectra(t[3])),) + t[11:]
        return t
    with get_context('fork').Pool(args.workers) as pool:
        if args.pipeline:
            import collections
            q1, q2 = collections.deque(), collections.deque(); nxt = 0; n_done = 0; last = time.time(); ahead = max(4 * args.workers, 16)
            while nxt < len(tasks) or q1 or q2:
                while nxt < len(tasks) and len(q1) < ahead:
                    q1.append(pool.apply_async(cpu_part, (prep(tasks[nxt]),))); tasks[nxt] = None; nxt += 1
                moved = False
                if q1 and q1[0].ready():
                    it = select_one(q1.popleft().get()); moved = True; n_done += 1
                    if it is not None:
                        q2.append((pool.apply_async(cpu_part2, (it[0],)), it[1]))
                while q2 and q2[0][0].ready():
                    a_, v_ = q2.popleft(); gf = a_.get(); gf['cond'] = v_; gen_parts.append(gf); moved = True
                if not moved:
                    time.sleep(0.005)
                if time.time() - last > 300:
                    torch.cuda.empty_cache(); last = time.time()
                    print(f'{n_done}/{len(tasks)} tasks, {time.time()-t0:.0f}s (pipeline)', flush=True)
            print(f'{n_done}/{len(tasks)} tasks, {time.time()-t0:.0f}s (pipeline)', flush=True)
        for c0 in (range(0, len(tasks), args.chunk) if not args.pipeline else []):
            chunk = tasks[c0:c0 + args.chunk]
            if args.dreams:   # DreaMS analogs need the GPU: computed here, handed to the workers with the task
                chunk = [t[:7] + (FZ.dreams_analogs(query_spectra(t[3]), task_excl(t), 'cuda'),) + t[8:] for t in chunk]
            # encoder fingerprint log-probabilities of the query (GPU) for database edit-parent ranking, handed to the workers as task[10]
            chunk = [t[:10] + (enc_logprobs(query_spectra(t[3])),) + t[11:] if need_elp(t) else t for t in chunk]
            res = pool.map(cpu_part, chunk, chunksize=1)
            tasks[c0:c0 + len(chunk)] = [None] * len(chunk); del chunk   # release the queued payloads as chunks finish
            items, meta = [], []
            for res1 in res:
                qid, cond, v, spectra, truth_std, gen, gfps, r, top_db = res1[:9]
                dump_add(res1[9] if len(res1) > 9 else None)
                if top_db is not None:
                    db_parts.append(top_db)
                sel, sfps = GP.encoder_select(gen, gfps, spectra, enc, mol, keep=0, r=r)
                if sel is None:
                    diag.append((qid, v, 0, -1, -1, -1)); continue
                # truth position within the pre-selected pool (isomers + 2-edit chains, best first) and among single edits
                h0 = np.flatnonzero((sel.gen_ik14.values == truth_std) & (sel.gen_src.values != 1) & (sel.gen_src.values != 3))
                h1 = np.flatnonzero((sel.gen_ik14.values == truth_std) & (sel.gen_src.values == 1))
                h3 = np.flatnonzero((sel.gen_ik14.values == truth_std) & (sel.gen_src.values == 3))
                diag.append((qid, v, len(gen), int(h0[0]) if len(h0) else -1, int(h1[0]) if len(h1) else -1, int(h3[0]) if len(h3) else -1))
                if args.diag_only:
                    continue
                src = sel.gen_src.values   # encoder_select(keep=0): pre-selected pool (isomers + 2-edit chains, best first), then edits
                iso = (src != 1) & (src != 3)   # analog edits (1) and database edits (3) were capped by encoder_select
                keep = np.flatnonzero((iso & (np.cumsum(iso) <= GP.KEEP)) | (src == 1) | (src == 3))
                sel, sfps = sel.iloc[keep].reset_index(drop=True), sfps[keep]
                items.append((sel, sfps, spectra, r, qid)); meta.append((v, truth_std))
            outs = pool.map(cpu_part2, items, chunksize=1) if items else []
            for gf, (v, truth_std) in zip(outs, meta):
                gf['cond'] = v
                gen_parts.append(gf)
            torch.cuda.empty_cache()
            print(f'{c0 + len(res)}/{len(tasks)} tasks, {time.time()-t0:.0f}s', flush=True)
    if args.dump_parents:   # v13: close the candidate dump; sidecar = everything the parent ranker's training config must carry
        dump_flush()
        if DUMP['w'] is not None:
            DUMP['w'].close()
        else:
            pd.DataFrame().to_parquet(args.dump_parents)
        json.dump(dict(feats=GP.DBPAR_FEATS, cand=dict(K=args.dump_k, K0=args.dump_k0, pool=args.dump_pool, ppm=10.0,
                                                        gen_version=int(GP._TFM.GEN_VERSION), c3_hidden=bool(GP.C3_HIDDEN)),
                       feat_code=GP.dbpar_feat_md5(), table_cv=tcv,
                       variants=sorted(DUMP_V), pool_only=bool(args.dump_pool_only), tasks=DUMP['tasks'], rows=DUMP['total'],
                       gen=GP.gen_config(), enc=args.enc, enc_md5=file_md5(args.enc), feats_tables=args.feats, oof=args.oof, queries=args.queries,
                       rankerA=args.rankerA, structdb=os.environ.get('CASMI_STRUCTDB', f'{W}/structdb'), dreams=bool(args.dreams),
                       fcfg=fcfg, sample=args.sample, only_variants=args.only_variants, limit=args.limit),
                  open(args.dump_parents.replace('.parquet', '.json'), 'w'), indent=1)
        print('parent dump:', DUMP['tasks'], 'tasks,', DUMP['total'], 'rows ->', args.dump_parents, flush=True)
    if args.diag_only:
        dg = pd.DataFrame(diag, columns=['qid', 'cond', 'n_gen', 'truth_rank_iso', 'truth_edit', 'truth_dbedit'])
        dg.to_parquet(args.out.replace('.parquet', '_diag.parquet'))
        from train_ranker_utils import _split_map
        qm = _split_map(); dg['split'] = dg.qid.map(qm)
        for (c, sp), g in dg[dg['cond'].isin(['C3', 'C3S', 'C3L'])].groupby(['cond', 'split']):
            uni = {k: round(float((((g.truth_rank_iso >= 0) & (g.truth_rank_iso < k)) | (g.truth_edit >= 0) | (g.truth_dbedit >= 0)).mean()), 3) for k in (60, 100, 150, 200, 300, 10**9)}
            print(c, sp, 'tasks', len(g), 'mean n_gen', round(g.n_gen.mean(), 1), 'edit cov', round(float((g.truth_edit >= 0).mean()), 3),
                  'db-edit cov', round(float((g.truth_dbedit >= 0).mean()), 3), 'union@keep', uni)
        return
    gen_df = pd.concat(gen_parts, ignore_index=True) if gen_parts else pd.DataFrame()
    db_df = pd.concat(db_parts, ignore_index=True)
    if RANKA and len(gen_df):   # generated rows of C3/C3S tasks: the same truth-removed window size as their database rows
        nc = db_df.groupby(['qid', 'cond']).n_cand.first()
        key = pd.MultiIndex.from_arrays([gen_df.qid.values, gen_df['cond'].values])
        adj = pd.Series(nc.reindex(key).values, index=gen_df.index)
        mm = gen_df['cond'].isin(['C3', 'C3S', 'C3L']) & adj.notna()
        gen_df.loc[mm, 'n_cand'] = adj[mm]
    out = pd.concat([db_df, gen_df], ignore_index=True, sort=False)
    out.to_parquet(args.out)
    cvd = dict(prec_noise=os.environ.get('CASMI_CV_PREC_NOISE', '1'), mirror_thr=MIRROR_THR, copy_excl=COPY_EXCL, c3_rescored=bool(RANKA),
               topk=args.topk)
    if GP.C3_HIDDEN:   # recorded only when on (default sidecar = src_v12's)
        cvd['c3_hidden'] = True
    write_fcfg(args.out, dict(fcfg, cv=cvd))
    json.dump(dict(GP.gen_config(), DREAMS='1' if args.dreams else '0', NPL='1' if R['DB'].npl is not None else '0'),
              open(args.out.replace('.parquet', '.gencfg.json'), 'w'))
    dg = pd.DataFrame(diag, columns=['qid', 'cond', 'n_gen', 'truth_rank_iso', 'truth_edit', 'truth_dbedit'])
    dg.to_parquet(args.out.replace('.parquet', '_diag.parquet'))
    for c, g in dg.groupby('cond'):
        cov = {k: round(float(((g.truth_rank_iso >= 0) & (g.truth_rank_iso < k)).mean()), 3) for k in (60, 100, 150, 200, 300, 10**9)}
        uni = {k: round(float((((g.truth_rank_iso >= 0) & (g.truth_rank_iso < k)) | (g.truth_edit >= 0) | (g.truth_dbedit >= 0)).mean()), 3) for k in (60, 100, 150, 200, 300, 10**9)}
        print(c, 'tasks', len(g), 'mean n_gen', round(g.n_gen.mean(), 1), 'pool coverage@keep', cov, 'edit coverage',
              round(float((g.truth_edit >= 0).mean()), 3), 'db-edit coverage', round(float((g.truth_dbedit >= 0).mean()), 3), 'union@keep', uni)
    if len(gen_df):
        gq = gen_df.groupby(['qid', 'cond'])
        lab = gen_df.label.values; src = gen_df.gen_src.values
        cov = pd.DataFrame({'any': lab, 'iso': lab & (src == 0), 'edit': lab & (src == 1), 'edit2': lab & (src == 2),
                            'qid': gen_df.qid.values, 'cond': gen_df['cond'].values}).groupby(['qid', 'cond']).any().reset_index()
        print('metric-label coverage of kept generated candidates by cond:')
        print(cov.groupby('cond')[['any', 'iso', 'edit', 'edit2']].mean().round(3).to_string())
    print('rows', len(out), 'gen rows', len(gen_df))


if __name__ == '__main__':
    main()
