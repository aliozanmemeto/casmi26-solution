"""Compute candidate features for validation / ranker-training queries (uses featurize.py, same code path as Kaggle inference).
Usage: python run_features.py --queries work/qH0.parquet --cond C2 --out work/feat_H_C2.parquet [--limit N]
Conditions: C1 = library keeps the truth's spectra from other libraries; C2 = all truth spectra removed from library."""
import sys, os, argparse, time, json
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd, torch
from multiprocessing import get_context
import featurize as FZ
from featurize import R
from pipeline import prep_peaks
from encoder_model import load_encoder

p = argparse.ArgumentParser()
p.add_argument('--queries', required=True)
p.add_argument('--cond', default='C2')
p.add_argument('--out', required=True)
p.add_argument('--enc', default='work/enc_v1/model.pt')
p.add_argument('--limit', type=int, default=0)
p.add_argument('--sample_seed', type=int, default=0, help='seed of the --limit sample (v9 window dumps: one seed per table, so the\n'
               'C2 and C1 dumps of the same query file draw different queries instead of 215 of 398 identical windows)')
p.add_argument('--shortlist', type=int, default=300)
p.add_argument('--workers', type=int, default=14)
p.add_argument('--chunk', type=int, default=112)
p.add_argument('--dump_windows', default='', help='only dump whole-window stage-1 features (training data for the learned stage 1)')
p.add_argument('--dreams', action='store_true', help='DreaMS analog features (dre_* and window w_dre_*)')
p.add_argument('--stage1', default='', help='learned stage-1 model dir (train_stage1.py): shortlist by its score instead of the formula')
args = p.parse_args()
W = 'work'

FZ.load_resources(W, os.environ.get('CASMI_STRUCTDB', f'{W}/structdb'))
DS = pd.read_parquet(f'{W}/train_ds.parquet', columns=['spec_idx', 'adduct_id', 'pos', 'ce_min', 'ce_max', 'ce_n', 'prec_mz', 'lib', 'instr_id'])
META_STD = pd.read_parquet(f'{W}/train_meta2.parquet', columns=['inchikey14']).inchikey14.values
DS_MET = pd.read_parquet(f'{W}/train_ds.parquet', columns=['ik14']).ik14.values   # metric identity of every library spectrum
BY_MET = pd.Series(np.arange(len(DS_MET))).groupby(DS_MET).indices
COPY_EXCL = os.environ.get('CASMI_COPY_EXCL', '1') == '1'   # identical re-deposited copies of a query spectrum (any annotation)
MIRROR_THR = float(os.environ.get('CASMI_C1_MIRROR_THR', '0'))   # off by default: removing only the truth's twins taught rankers that
# lib_max >= 0.97 means decoy (no in-distribution gain; audit critic #0)   # <= 0 disables the mirror exclusion
from train_ranker_utils import write_fcfg
# test-faithful library-reference counts (review 2026-10-25, confirmed leak): candidates with references left after the condition's
# exclusion carry the structure's FULL counts, as at inference (excl_rows=None); C2-like truths keep 0. CASMI_REFCOUNT_FULL=0 = v9.
REFCOUNT_FULL = os.environ.get('CASMI_REFCOUNT_FULL', '1') == '1'
FCFG = dict(FZ.feature_config(), cv=dict(prec_noise=os.environ.get('CASMI_CV_PREC_NOISE', '1'), mirror_thr=MIRROR_THR, copy_excl=COPY_EXCL,
                                          refcounts='full' if REFCOUNT_FULL else 'post_exclusion'))
# metric identity of the truths (window-dump labels): formula id in the structure DB and a representative SMILES per metric IK14
_rep = pd.read_parquet(f'{W}/train_struct_rep.parquet', columns=['ik14_metric', 'molecular_formula', 'normalized_smiles'])
from chem_utils import heavy_key
THK = {k: heavy_key(f) for k, f in zip(_rep.ik14_metric, _rep.molecular_formula)}   # truth heavy-atom composition
TSMI = dict(zip(_rep.ik14_metric, _rep.normalized_smiles))
_HK = {}   # formula id -> heavy-atom composition (per worker cache)
MZ = np.load(f'{W}/spec_mz.npy', mmap_mode='r'); IT = np.load(f'{W}/spec_int.npy', mmap_mode='r'); OFF = np.load(f'{W}/spec_off.npy', mmap_mode='r')
# realistic precursor errors for libraries that store theoretical m/z (prep_cv_prec_noise.py); CASMI_CV_PREC_NOISE=0 disables
PREC_NOISE = np.load(f'{W}/cv_prec_noise.npy') if os.environ.get('CASMI_CV_PREC_NOISE', '1') == '1' else np.zeros(len(DS))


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


def work1(q):
    truth_std = META_STD[DS.spec_idx.values[q['rows'][0]]]
    spectra = query_spectra(q['rows'])
    allt = np.union1d(R['LIB'].by_ik.get(truth_std, np.zeros(0, int)), BY_MET.get(q['qid'].rsplit('_', 1)[0], np.zeros(0, int)))
    excl = R['LIB'].by_ik.get(truth_std, np.zeros(0, int))
    if q['cond'] in ('C1', 'C2'):   # also every spectrum of a metric-identical copy (tautomer drawn differently); C1: of src_lib only
        excl = np.union1d(excl, BY_MET.get(q['qid'].rsplit('_', 1)[0], np.zeros(0, int)))
    if q['cond'] == 'C1':
        excl = excl[DS.lib.values[excl] == q['src_lib']]
    elif q['cond'] == 'C1s':   # same-library replicates stay in the library; only the query spectra are removed
        excl = np.zeros(0, int)
    excl = np.union1d(excl, np.asarray(q['rows']))
    if q['cond'] in ('C1', 'C1s') and MIRROR_THR > 0:   # re-deposited copies of the query measurement are not independent references
        excl = np.union1d(excl, R['LIB'].mirror_rows(np.setdiff1d(allt, excl), spectra, MIRROR_THR))
    if COPY_EXCL:   # every condition: identical copies of a query spectrum (any annotation) are not independent library entries
        excl = np.union1d(excl, R['LIB'].copy_rows(q['rows']))
    r = FZ.stage1(spectra, excl_rows=excl, truth_std=truth_std)
    if REFCOUNT_FULL and r is not None:
        full_counts(r)
    if args.dump_windows and r is not None and r['hi'] > r['lo']:
        r['label_met'] = metric_labels(r, q['qid'].rsplit('_', 1)[0])
    return r


def full_counts(r):
    """Library columns 2-4 (n_refs, n_libs, has enveda-180) of candidates with references left -> the structure's full values."""
    lib = r['lib']
    for j in np.flatnonzero(lib[:, 2] > 0):
        ik = R['DB'].ik14[r['lo'] + j]
        n, nl, e = R['LIB'].remaining(ik.decode() if isinstance(ik, bytes) else str(ik), exclude_rows=None)
        lib[j, 2] = n; lib[j, 3] = nl; lib[j, 4] = float(e)


def metric_labels(r, tm):
    """Metric-identity labels of the whole window (fix_labels does the same for the feature tables): a candidate is positive iff it
    has the truth's heavy atoms (protonation / charge ignored) and canon_ik14 equals the truth's metric IK14, so tautomer copies of the truth are positives. Skeleton keys
    (heavy-atom graph, shared by metric-identical structures) limit canonicalization to a few candidates."""
    from metric import canon_ik14
    from metric import skeleton
    lab = np.zeros(r['hi'] - r['lo'], bool)
    thk, ts = THK.get(tm), TSMI.get(tm)
    if ts is None or not thk:
        return lab
    tkey = skeleton(ts)
    fids = np.asarray(R['DB'].f['formula_id'][r['lo']:r['hi']])
    u, inv = np.unique(fids, return_inverse=True)
    for x in u:
        if x not in _HK:
            _HK[x] = heavy_key(R['DB'].formulas[x])
    same = np.array([_HK[x] == thk for x in u])[inv]   # same heavy atoms as the truth (protonation / charge ignored, as by the metric)
    for j in np.flatnonzero(same):
        s = r['smiles'][j]
        if skeleton(s) == tkey and canon_ik14(s) == tm:
            lab[j] = True
    return lab


def main():
    q = pd.read_parquet(args.queries)
    if args.limit and args.limit < len(q):
        q = q.sample(args.limit, random_state=args.sample_seed)
    q = q.to_dict('records')
    for r in q:
        r['cond'] = args.cond; r['rows'] = np.asarray(r['rows'])
    vocab = json.load(open(f'{W}/vocab.json'))
    enc, mol = load_encoder(args.enc, len(vocab['ADDUCT_LIST']), len(vocab['INSTR']))
    if args.dreams:
        FZ.enable_dreams(f'{W}/dreams_lib.npy', 'ext/weights/dreams/embedding_model.ckpt')
    if args.stage1:
        c1 = json.load(open(f'{args.stage1}/features.json')).get('fcfg')
        assert c1 == {k: v for k, v in FCFG.items() if k != 'cv'}, f'stage-1 model feature config {c1} != this run {FCFG}'
        FZ.load_stage1(args.stage1, cross_fit=True)
    frames = []; windows = []; t0 = time.time(); n_empty = 0
    with get_context('fork').Pool(args.workers) as pool:
        for c0 in range(0, len(q), args.chunk):
            chunk = q[c0:c0 + args.chunk]
            res = pool.map(work1, chunk, chunksize=1)
            if args.dump_windows:
                for r, qq in zip(res, chunk):
                    if r['hi'] > r['lo'] and r['ok'].any():
                        n0 = len(windows)
                        FZ.score_shortlist(r, enc, mol, qq['qid'], shortlist=args.shortlist, window_out=windows)
                        assert len(windows) == n0 + 1 and len(windows[-1]) == len(r['label_met'])
                        windows[-1]['label_std'] = windows[-1]['label'].values
                        windows[-1]['label'] = r['label_met']
                torch.cuda.empty_cache()
                print(f'{c0 + len(chunk)}/{len(q)} queries (window dump), {time.time()-t0:.0f}s', flush=True)
                continue
            sls = [FZ.score_shortlist(r, enc, mol, qq['qid'], shortlist=args.shortlist) for r, qq in zip(res, chunk)]
            keep = [i for i, sl in enumerate(sls) if sl is not None and len(sl)]
            frs = pool.map(FZ.stage2, [(sls[i].smiles.tolist(), res[i]['spectra']) for i in keep], chunksize=1)
            frames += [FZ.add_stage2(sls[i], fr) for i, fr in zip(keep, frs)]
            n_empty += len(sls) - len(keep)
            torch.cuda.empty_cache()
            print(f'{c0 + len(chunk)}/{len(q)} queries, {time.time()-t0:.0f}s', flush=True)
    if args.dump_windows:
        w = pd.concat(windows, ignore_index=True); w['cond'] = args.cond
        w.to_parquet(args.dump_windows)
        write_fcfg(args.dump_windows, FCFG)
        print('dumped', len(w), 'window rows of', w.qid.nunique(), 'queries; truth in window', round(w.groupby('qid').label.any().mean(), 4))
        return
    out = pd.concat(frames, ignore_index=True)
    out['cond'] = args.cond
    out.to_parquet(args.out)
    write_fcfg(args.out, FCFG)
    g = out.groupby('qid')
    print('empty queries', n_empty)
    print('queries', g.ngroups, 'truth in window', g.truth_in_window.first().mean(), 'truth in shortlist', g.label.any().mean())


if __name__ == '__main__':
    main()
