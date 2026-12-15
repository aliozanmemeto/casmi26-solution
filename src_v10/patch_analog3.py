"""Union analog pool (2026-10-26 idea): the hybrid analog list an2 re-scores only the binned search's top-1000 library spectra;
DreaMS embeddings find analogs whose peaks differ but whose chemistry is close. an3 = hybrid entropy (as an2: 0.01 Da, precursor-shift
aware, precursor region removed) over the UNION of the binned top-AN2_POOL and the DreaMS top-K library spectra (same exclusions and
polarity), best spectrum per structure, top-50 structures, propagated with database-drawing fingerprints. Side table keyed by
(qid, cond, db_idx) for cv_ranker --extra; check: an2 recomputed from the binned pool alone must reproduce the stored an2 columns.
DreaMS (GPU) runs in the main process for every group first; the CPU re-scoring runs in workers.
Usage: python patch_analog3.py --feats a.parquet,... --queries q1.parquet,... --out work/analog3_side.parquet [--workers 8] [--limit N]"""
import sys, os, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from multiprocessing import get_context

p = argparse.ArgumentParser()
p.add_argument('--feats', required=True)
p.add_argument('--queries', required=True)
p.add_argument('--out', required=True)
p.add_argument('--workers', type=int, default=8)
p.add_argument('--limit', type=int, default=0)
p.add_argument('--dre_k', type=int, default=200)
a = p.parse_args()
W = 'work'
import featurize as FZ
from featurize import R
from pipeline import prep_peaks
from specsim import hybrid_pool
from fingerprints import mol_from_smiles, _morgan

FZ.load_resources(W, os.environ.get('CASMI_STRUCTDB', f'{W}/structdb2'))
FZ.enable_dreams(f'{W}/dreams_lib.npy', 'ext/weights/dreams/embedding_model.ckpt')
assert FZ._dreams_ready('cuda')
DS = pd.read_parquet(f'{W}/train_ds.parquet', columns=['spec_idx', 'adduct_id', 'pos', 'prec_mz', 'lib'])
META_STD = pd.read_parquet(f'{W}/train_meta2.parquet', columns=['inchikey14']).inchikey14.values
DS_MET = pd.read_parquet(f'{W}/train_ds.parquet', columns=['ik14']).ik14.values
BY_MET = pd.Series(np.arange(len(DS_MET))).groupby(DS_MET).indices
MZ = np.load(f'{W}/spec_mz.npy', mmap_mode='r'); IT = np.load(f'{W}/spec_int.npy', mmap_mode='r'); OFF = np.load(f'{W}/spec_off.npy', mmap_mode='r')
PREC_NOISE = np.load(f'{W}/cv_prec_noise.npy') if os.environ.get('CASMI_CV_PREC_NOISE', '1') == '1' else np.zeros(len(DS))
A3_COLS = ['an3_max', 'an3_wmean', 'an3_top1', 'an3_sim1', 'an3_tmax10']


def query_spectra(rows):   # as run_features.query_spectra (fields the analog searches read)
    out = []
    for r in rows:
        i = DS.spec_idx.values[r]; s0, e0 = OFF[i], OFF[i + 1]
        prec = DS.prec_mz.values[r] * (1 + PREC_NOISE[r] * 1e-6)
        mz, it = prep_peaks(np.asarray(MZ[s0:e0]), np.asarray(IT[s0:e0]), prec)
        out.append(dict(mz=mz, it=it, prec=prec, pos=int(DS.pos.values[r])))
    return out


def excl_rows(qid, cond, rows, src_lib):   # as run_features.work1
    truth_std = META_STD[DS.spec_idx.values[rows[0]]]
    excl = R['LIB'].by_ik.get(truth_std, np.zeros(0, int))
    if cond in ('C1', 'C2'):
        excl = np.union1d(excl, BY_MET.get(qid.rsplit('_', 1)[0], np.zeros(0, int)))
    if cond == 'C1':
        excl = excl[DS.lib.values[excl] == src_lib]
    elif cond == 'C1s':
        excl = np.zeros(0, int)
    excl = np.union1d(excl, np.asarray(rows))
    return np.union1d(excl, R['LIB'].copy_rows(rows))


def dreams_rows(spectra, ex, k):
    """Library rows of the DreaMS top-k (max cosine over the query spectra, same polarity, exclusions removed): featurize.dreams_analogs
    returning library rows instead of structure rows."""
    from dreams_lite import preprocess
    X = np.stack([preprocess(s['mz'], s['it'], s['prec']) for s in spectra])
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        eq = F.normalize(R['DRE_M'](torch.from_numpy(X).to('cuda')).float(), dim=-1).half()
    with torch.no_grad():
        S = (eq @ R['DRE_E'].T).float()
        qpos = torch.tensor([bool(s['pos']) for s in spectra], device=S.device)
        S = S.masked_fill(R['DRE_POS'][None, :] != qpos[:, None], -1.0).max(0).values
        if len(ex):
            S[torch.from_numpy(np.asarray(ex)).to(S.device)] = -1
        sim, top = torch.topk(S, k)
    top = top.cpu().numpy(); sim = sim.cpu().numpy()
    return top[sim > 0]


def rescore(spectra, pool):
    qmz, qit, qoff, qprec, qpos = [], [], [0], [], []
    for s in spectra:
        m = np.asarray(s['mz']) <= s['prec'] - FZ.AN2_CUT
        qmz.append(np.asarray(s['mz'], np.float64)[m]); qit.append(np.asarray(s['it'], np.float64)[m])
        qoff.append(qoff[-1] + int(m.sum())); qprec.append(float(s['prec'])); qpos.append(bool(s['pos']))
    lmz, lit, loff, lprec, lpos = R['HYB']
    h = hybrid_pool(np.concatenate(qmz), np.concatenate(qit), np.asarray(qoff, np.int64), np.asarray(qprec, np.float64),
                    np.asarray(qpos, np.bool_), pool.astype(np.int64), lmz, lit, loff, lprec, lpos, FZ.AN2_TOL)
    rows, sims, seen = [], [], set()
    for j in np.lexsort((pool, -h)):
        st = int(R['STRUCT_ROW'][pool[j]])
        if st in seen:
            continue
        seen.add(st); rows.append(st); sims.append(h[j])
        if len(rows) == FZ.AN2_N:
            break
    return np.asarray(rows, np.int64), np.asarray(sims, np.float32)


DRE = {}


def work(task):
    key, rows, src_lib, smiles = task
    qid, cond = key
    spectra = query_spectra(rows)
    ex = excl_rows(qid, cond, rows, src_lib)
    S = FZ.binned_sim(spectra)
    for k, s in enumerate(spectra):
        S[k, R['LIB_POS'] != bool(s['pos'])] = 0
    S = S.max(0)
    if len(ex):
        S[ex] = 0
    pool = FZ._topk_det(S, FZ.AN2_POOL); pool = pool[S[pool] > 0]
    cfp = np.stack([_morgan.GetFingerprintAsNumPy(m).astype(bool) if (m := mol_from_smiles(x)) is not None else np.zeros(4096, bool)
                    for x in smiles])
    r2, s2 = rescore(spectra, pool) if len(pool) else (np.zeros(0, np.int64), np.zeros(0, np.float32))
    chk = FZ.an2_feats(cfp, r2, s2)
    upool = np.union1d(pool, DRE.get(key, np.zeros(0, np.int64)))
    r3, s3 = rescore(spectra, upool) if len(upool) else (np.zeros(0, np.int64), np.zeros(0, np.float32))
    return key, chk, FZ.an2_feats(cfp, r3, s3), len(upool) - len(pool)


def main():
    cols = ['qid', 'cond', 'db_idx', 'smiles'] + FZ.AN2_COLS
    d = pd.concat([pd.read_parquet(f, columns=cols) for f in a.feats.split(',')], ignore_index=True)
    qs = pd.concat([pd.read_parquet(f, columns=['qid', 'rows', 'src_lib']) for f in a.queries.split(',')]).drop_duplicates('qid').set_index('qid')
    groups = list(d.groupby(['qid', 'cond'], sort=True))
    if a.limit:
        groups = groups[:a.limit]
    tasks = [((q, c), np.asarray(qs.loc[q, 'rows']), qs.loc[q, 'src_lib'], g.smiles.tolist()) for (q, c), g in groups]
    t0 = time.time()
    for k, (key, rows, src_lib, _) in enumerate(tasks):   # GPU part in the main process, before forking
        DRE[key] = dreams_rows(query_spectra(rows), excl_rows(key[0], key[1], rows, src_lib), a.dre_k)
        if (k + 1) % 2000 == 0:
            print(f'DreaMS {k + 1}/{len(tasks)}, {time.time() - t0:.0f}s', flush=True)
    print('groups', len(tasks), f'DreaMS lists done {time.time() - t0:.0f}s', flush=True)
    out = {}; extra = []
    with get_context('fork').Pool(a.workers) as pool:
        for k, (key, chk, f3, nx) in enumerate(pool.imap(work, tasks, chunksize=4)):
            out[key] = (chk, f3); extra.append(nx)
            if (k + 1) % 2000 == 0:
                print(f'{k + 1}/{len(tasks)} groups, {time.time() - t0:.0f}s', flush=True)
    parts = []
    for (q, c), g in groups:
        chk, f3 = out[(q, c)]
        df = g[['qid', 'cond', 'db_idx'] + FZ.AN2_COLS].copy()
        for j, cn in enumerate(FZ.AN2_COLS):
            df['chk_' + cn] = chk[:, j]
        for j, cn in enumerate(A3_COLS):
            df[cn] = f3[:, j]
        parts.append(df)
    side = pd.concat(parts, ignore_index=True)
    for cn in FZ.AN2_COLS:
        dev = np.abs(side['chk_' + cn].values.astype(np.float64) - side[cn].values.astype(np.float64))
        print(f'recomputed vs stored {cn}: max |diff| {dev.max():.3g}, rows > 1e-5: {int((dev > 1e-5).sum())}', flush=True)
    print('DreaMS-only library spectra added to the pool per group: mean', round(float(np.mean(extra)), 1), flush=True)
    side[['qid', 'cond', 'db_idx'] + A3_COLS].to_parquet(a.out)
    print('wrote', a.out, len(side), f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
