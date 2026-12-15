"""Class-3 proxy coverage of analog editing: is the truth one substituent edit (transforms.py) away from a top spectral analog?
Truth spectra are excluded from the analog search (class-2 condition)."""
import sys, os, time; sys.path.insert(0, 'src')
import numpy as np, pandas as pd
from multiprocessing import get_context
import featurize as FZ
from featurize import R
from pipeline import prep_peaks, consensus_mass
from transforms import transform_products, transform_products2
DEPTH2 = os.environ.get('DEPTH2', '0') == '1'
from train_ranker_utils import _split_map
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
W = 'work'
FZ.load_resources(W, f'{W}/structdb')
DS = pd.read_parquet(f'{W}/train_ds.parquet', columns=['spec_idx', 'adduct_id', 'pos', 'prec_mz'])
META_STD = pd.read_parquet(f'{W}/train_meta2.parquet', columns=['inchikey14']).inchikey14.values
REP = pd.read_parquet(f'{W}/train_struct_rep.parquet', columns=['normalized_smiles']).normalized_smiles.values
MZ = np.load(f'{W}/spec_mz.npy', mmap_mode='r'); IT = np.load(f'{W}/spec_int.npy', mmap_mode='r'); OFF = np.load(f'{W}/spec_off.npy', mmap_mode='r')
N_PER = int(sys.argv[1]) if len(sys.argv) > 1 else 300
ANALOGS = os.environ.get('ANALOGS', 'binned')   # binned | dreams | union
DRE = {}


def dreams_analogs(qids_rows):
    """Top-50 DreaMS analogs (struct rows, deduplicated, best first) per query under the class-2 exclusion (GPU, main process)."""
    import torch
    from dreams_lite import load_dreams, preprocess
    E = torch.from_numpy(np.load(f'{W}/dreams_lib.npy')).cuda()
    POS = torch.from_numpy(DS.pos.values.astype(bool)).cuda()
    DM = load_dreams('ext/weights/dreams/embedding_model.ckpt', 'cuda')
    for qid, rows in qids_rows:
        rows = np.asarray(rows); X = []
        for r in rows:
            i = DS.spec_idx.values[r]; a, b = OFF[i], OFF[i + 1]; prec = DS.prec_mz.values[r]
            mz, it = prep_peaks(np.asarray(MZ[a:b]), np.asarray(IT[a:b]), prec); X.append(preprocess(mz, it, prec))
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            eq = torch.nn.functional.normalize(DM(torch.from_numpy(np.stack(X)).cuda()).float(), dim=-1).half()
        S = (eq @ E.T).float()
        qpos = torch.from_numpy(DS.pos.values[rows].astype(bool)).cuda()
        S = S.masked_fill(POS[None, :] != qpos[:, None], -1.0).max(0).values
        truth = META_STD[DS.spec_idx.values[rows[0]]]
        excl = np.union1d(R['LIB'].by_ik.get(truth, np.zeros(0, int)), rows)
        S[torch.from_numpy(excl).cuda()] = -1
        top = torch.topk(S, 50).indices.cpu().numpy()
        sr = R['STRUCT_ROW'][top]; _, first = np.unique(sr, return_index=True)
        DRE[qid] = sr[np.sort(first)]
    del E
    torch.cuda.empty_cache()


def ik(s):
    m = Chem.MolFromSmiles(s)
    return Chem.MolToInchiKey(m)[:14] if m is not None else None


def work(item):
    qid, rows = item
    spectra = []
    for r in rows:
        i = DS.spec_idx.values[r]; a, b = OFF[i], OFF[i + 1]
        prec = DS.prec_mz.values[r]
        mz, it = prep_peaks(np.asarray(MZ[a:b]), np.asarray(IT[a:b]), prec)
        spectra.append(dict(mz=mz, it=it, prec=prec, adduct=R['ADD'][DS.adduct_id.values[r]], pos=int(DS.pos.values[r])))
    truth = META_STD[DS.spec_idx.values[rows[0]]]
    excl = np.union1d(R['LIB'].by_ik.get(truth, np.zeros(0, int)), rows)
    M, _ = consensus_mass(spectra)
    if ANALOGS == 'dreams':
        arows = DRE[qid]
    else:
        arows, asim = FZ.analog_search(spectra, excl)
        _, first = np.unique(arows, return_index=True); arows = arows[np.sort(first)]
        if ANALOGS == 'union':   # interleave binned and DreaMS analogs (each deduplicated, best first)
            mix = [x for pair in zip(arows, DRE[qid]) for x in pair]
            _, first = np.unique(mix, return_index=True); arows = np.asarray(mix)[np.sort(first)]
    hit_at, n_prod, edit, hit2_at, n_prod2 = -1, 0, '', -1, 0
    for k, sr in enumerate(arows):
        prods = transform_products(REP[sr], M)
        n_prod += len(prods)
        if hit_at < 0:
            for s, e in prods:
                if ik(s) == truth:
                    hit_at, edit = k, e; break
    if DEPTH2:
        for k, sr in enumerate(arows[:20]):
            prods = transform_products2(REP[sr], M)
            n_prod2 += len(prods)
            if hit2_at < 0:
                for s, e in prods:
                    if ik(s) == truth:
                        hit2_at = k; break
    return qid, hit_at, n_prod, edit, len(arows), hit2_at, n_prod2


if __name__ == '__main__':
    qm = _split_map()
    q = pd.read_parquet(f'{W}/qH0.parquet'); q['split'] = q.qid.map(qm)
    q = pd.concat([g.head(N_PER) for _, g in q.groupby('split')])
    t0 = time.time()
    if ANALOGS != 'binned':
        dreams_analogs(list(zip(q.qid, q.rows)))
        print('dreams analogs', f'{time.time() - t0:.0f}s', flush=True)
    with get_context('fork').Pool(12) as p:
        res = p.map(work, list(zip(q.qid, q.rows)), chunksize=4)
    r = pd.DataFrame(res, columns=['qid', 'hit_at', 'n_prod', 'edit', 'n_analog', 'hit2_at', 'n_prod2']); r['split'] = r.qid.map(qm)
    r['cov2@20'] = r.hit2_at >= 0; r['cov1or2'] = (r.hit_at >= 0) | (r.hit2_at >= 0)
    for k in (1, 5, 10, 20, 50):
        r[f'cov@{k}'] = (r.hit_at >= 0) & (r.hit_at < k)
    print(f'{time.time()-t0:.0f}s')
    print(r.groupby('split')[[f'cov@{k}' for k in (1, 5, 10, 20, 50)] + ['n_prod', 'cov2@20', 'cov1or2', 'n_prod2']].mean().round(3).to_string())
    print(r[r.hit_at >= 0].edit.value_counts().head(20).to_string())
    r.to_parquet(f'{W}/exp_transform_cov.parquet')
