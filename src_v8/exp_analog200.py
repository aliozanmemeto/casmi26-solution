"""Experiment: wider analog propagation for database candidate rows (stage-A shortlists or stage-B tables). Per (qid, cond) task,
binned and DreaMS analogs with 200 neighbours under the same exclusions as gen_stageB_data.task_excl, and propagation features
on the full fingerprint (Morgan r2 4096 | AtomPair 2048 | MACCS 167) as well as Morgan only (200 analogs; sharper sim^6 weight).
Similarities are computed once per query and masked per condition; candidate fingerprints once per structure.
Output: parquet keyed by (qid, cond, db_idx) with AX_COLS.
Usage: python exp_analog200.py --sb table1.parquet[,table2...] --out work/ax200.parquet"""
import sys, os, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument('--sb', required=True, help='one or more tables (comma-separated) with qid, cond, db_idx, smiles')
p.add_argument('--out', required=True)
p.add_argument('--n_analog', type=int, default=200)
p.add_argument('--workers', type=int, default=4)
p.add_argument('--limit', type=int, default=0)
a = p.parse_args()
os.environ.setdefault('CASMI_STRUCTDB', 'work/structdb2')
sys.argv = [sys.argv[0], '--feats', '-', '--oof', '-', '--queries', '-', '--out', '/dev/null']   # gen_stageB_data parses its CLI at import
import featurize as FZ
from featurize import R
import gen_stageB_data as GB
from libindex import query_vectors
from pipeline import cand_fps

AX_COLS = ['ax_an_max_full', 'ax_an_max_m6', 'ax_an_wmean_full', 'ax_an_tmax50_full', 'ax_an_max_m200',
           'ax_dre_max_full', 'ax_dre_max_m6', 'ax_dre_wmean_full', 'ax_dre_tmax50_full', 'ax_dre_max_m200']


def tanimoto(A, B):
    inter = A @ B.T
    return inter / (A.sum(1, keepdim=True) + B.sum(1)[None, :] - inter + 1e-9)


def prop(cfp_full, afp_full, sim):
    """cfp_full/afp_full: float tensors [n, 6311]; sim: [k] analog similarity (best first)."""
    Tf = tanimoto(cfp_full, afp_full); Tm = tanimoto(cfp_full[:, :4096], afp_full[:, :4096])
    s3, s6 = sim ** 3, sim ** 6
    return torch.stack([(Tf * s3).max(1).values, (Tm * s6).max(1).values, (Tf * s3).sum(1) / (s3.sum() + 1e-9),
                        Tf[:, :50].max(1).values, (Tm * s3).max(1).values], 1)


def binned_S(spectra):
    vec = [(s['mz'], s['it'], s['prec']) for s in spectra]
    S = (query_vectors(vec, nl=False) @ R['MF'].T).toarray() + 0.5 * (query_vectors(vec, nl=True) @ R['MN'].T).toarray()
    for k, s in enumerate(spectra):
        S[k, R['LIB_POS'] != bool(s['pos'])] = 0
    return S.max(0)


def dreams_S(spectra, dev):
    from dreams_lite import preprocess
    X = np.stack([preprocess(s['mz'], s['it'], s['prec']) for s in spectra])
    with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16):
        eq = F.normalize(R['DRE_M'](torch.from_numpy(X).to(dev)).float(), dim=-1).half()
    with torch.no_grad():
        S = (eq @ R['DRE_E'].T).float()
        qpos = torch.tensor([bool(s['pos']) for s in spectra], device=S.device)
        return S.masked_fill(R['DRE_POS'][None, :] != qpos[:, None], -1.0).max(0).values


def topk_np(S, excl, k):
    S = S.copy()
    if len(excl):
        S[excl] = 0
    top = np.argpartition(-S, k)[:k]; top = top[np.argsort(-S[top])]
    return R['STRUCT_ROW'][top], S[top].astype(np.float32)


def topk_t(S, excl, k):
    S = S.clone()
    if len(excl):
        S[torch.from_numpy(np.asarray(excl)).to(S.device)] = -1
    sim, top = torch.topk(S, k)
    return R['STRUCT_ROW'][top.cpu().numpy()], sim.clamp_min(0).cpu().numpy().astype(np.float32)


def _fp_chunk(args):
    smiles, maccs = args
    return cand_fps(smiles, maccs)


def main():
    import pyarrow.parquet as pq
    parts = []
    for f in a.sb.split(','):
        cols = [c for c in ['qid', 'cond', 'db_idx', 'smiles', 'is_gen'] if c in pq.read_schema(f).names]
        parts.append(pd.read_parquet(f, columns=cols))
    sb = pd.concat(parts, ignore_index=True)
    if 'is_gen' in sb:
        sb = sb[sb.is_gen.fillna(0) != 1]
    sb = sb[sb['cond'].isin(['C1', 'C1s', 'C2'])].drop_duplicates(['qid', 'cond', 'db_idx']).reset_index(drop=True)
    qids = sb.qid.unique().tolist()
    if a.limit:
        qids = qids[:a.limit]; sb = sb[sb.qid.isin(set(qids))].reset_index(drop=True)
    t0 = time.time()
    # candidate fingerprints once per structure (database MACCS precomputed), in db_idx order
    u = sb.drop_duplicates('db_idx')[['db_idx', 'smiles']].sort_values('db_idx').reset_index(drop=True)
    mac = np.asarray(R['DB'].maccs[u.db_idx.values]) if R['DB'].maccs is not None else None
    CH = 20000
    jobs = [(u.smiles.values[i:i + CH].tolist(), None if mac is None else mac[i:i + CH]) for i in range(0, len(u), CH)]
    from multiprocessing import get_context
    with get_context('fork').Pool(a.workers) as pool:
        res = pool.map(_fp_chunk, jobs)
    FP = np.concatenate([r[0] for r in res]); OK = np.concatenate([r[1] for r in res])
    pos_of = pd.Series(np.arange(len(u)), index=u.db_idx.values)
    print(f'fingerprints for {len(u)} structures {time.time() - t0:.0f}s', flush=True)
    FZ.enable_dreams('work/dreams_lib.npy', 'ext/weights/dreams/embedding_model.ckpt')
    assert FZ._dreams_ready('cuda')
    q = pd.concat([pd.read_parquet(f, columns=['qid', 'rows', 'src_lib']) for f in ['work/queries_H.parquet', 'work/queries_R.parquet']]).drop_duplicates('qid').set_index('qid')
    TFP = np.load('work/train_struct_fp_packed.npy', mmap_mode='r')
    dev = 'cuda'
    shifts = torch.arange(7, -1, -1, device=dev, dtype=torch.uint8)

    def unpack(pk):
        t = torch.from_numpy(np.ascontiguousarray(pk)).to(dev)
        return ((t.unsqueeze(-1) >> shifts) & 1).reshape(len(pk), -1)[:, :6311].float()
    out = []
    g_by = sb.groupby(['qid', 'cond'], sort=False).indices
    conds_of = sb.groupby('qid', sort=False)['cond'].unique()
    for n, qid in enumerate(qids):
        rows = np.asarray(q.loc[qid, 'rows']); spectra = GB.query_spectra(rows)
        Sb = binned_S(spectra); Sd = dreams_S(spectra, dev)
        for cond in conds_of[qid]:
            excl = GB.task_excl((qid, cond, cond, rows, q.loc[qid, 'src_lib']))
            arows, asim = topk_np(Sb, excl, a.n_analog); drows, dsim = topk_t(Sd, excl, a.n_analog)
            idx = g_by[(qid, cond)]
            pi = pos_of.loc[sb.db_idx.values[idx]].values
            C = unpack(FP[pi])
            fa = prop(C, unpack(TFP[arows]), torch.from_numpy(asim).to(dev))
            fd = prop(C, unpack(TFP[drows]), torch.from_numpy(dsim).to(dev))
            f = torch.cat([fa, fd], 1).cpu().numpy(); f[~OK[pi]] = np.nan
            df = pd.DataFrame(f, columns=AX_COLS); df['qid'] = qid; df['cond'] = cond; df['db_idx'] = sb.db_idx.values[idx]
            out.append(df)
        if (n + 1) % 500 == 0:
            print(f'{n + 1}/{len(qids)} queries {time.time() - t0:.0f}s', flush=True)
    res = pd.concat(out, ignore_index=True)
    res.to_parquet(a.out)
    print('wrote', a.out, res.shape, f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
