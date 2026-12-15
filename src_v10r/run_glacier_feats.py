"""Add GLACIER features to an existing feature table (top-K candidates per query by a preliminary score).
Run in .venv_msp with PYTHONPATH=ext/dgl_stub:ext/ms-pred/src.
Usage: python run_glacier_feats.py --feats work/feat_H_C2.parquet --queries work/qH0.parquet --out work/gl_H_C2.parquet --topk 60"""
import sys, os, argparse, time, json
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from pipeline import prep_peaks
from glacier_feat import GlacierScorer, PROXY, ALL_ADDUCTS

p = argparse.ArgumentParser()
p.add_argument('--feats', required=True, help='comma-separated feature tables')
p.add_argument('--oof', default='', help='OOF stage-A scores (qid,cond,db_idx,stageA); if set, score_col=stageA')
p.add_argument('--queries', required=True, help='comma-separated query tables')
p.add_argument('--out', required=True)
p.add_argument('--score_col', default='s1')
p.add_argument('--topk', type=int, default=60)
p.add_argument('--ckpt', default='ext/weights/glacier_msg/best.ckpt')
p.add_argument('--workers', type=int, default=10)
p.add_argument('--chunk', type=int, default=200)
p.add_argument('--ce_mode', default='mean')
p.add_argument('--existing', default='', help='skip (qid,db_idx) pairs already scored in this file')
p.add_argument('--adduct_mode', default='proxy', choices=['proxy', 'all'])
args = p.parse_args()
W = 'work'
DS = pd.read_parquet(f'{W}/train_ds.parquet', columns=['spec_idx', 'adduct_id', 'pos', 'prec_mz'])
CE_ALL = pd.read_parquet('data/comp/train.parquet', columns=['collision_energy_ev']).collision_energy_ev.values
ADD = json.load(open(f'{W}/vocab.json'))['ADDUCT_LIST']
MZ = np.load(f'{W}/spec_mz.npy', mmap_mode='r'); IT = np.load(f'{W}/spec_int.npy', mmap_mode='r'); OFF = np.load(f'{W}/spec_off.npy', mmap_mode='r')


def query_spectra(rows):
    out = []
    for r in rows:
        i = DS.spec_idx.values[r]; a, b = OFF[i], OFF[i + 1]
        prec = DS.prec_mz.values[r]
        mz, it = prep_peaks(np.asarray(MZ[a:b]), np.asarray(IT[a:b]), prec)
        ce = CE_ALL[i]; ce = [float(x) for x in ce] if ce is not None and len(ce) else [30.0]
        if args.ce_mode == 'mean':
            ce = [float(np.round(np.mean(ce)))]
        out.append(dict(mz=mz, it=it, prec=prec, adduct=ADD[DS.adduct_id.values[r]], ce=ce))
    return out


if args.oof:
    feats = pd.concat([pd.read_parquet(f, columns=['qid', 'cond', 'db_idx', 'smiles']) for f in args.feats.split(',')], ignore_index=True)
    feats = feats.merge(pd.read_parquet(args.oof), on=['qid', 'cond', 'db_idx'], how='inner')
    args.score_col = 'stageA'
    feats = feats.sort_values(['qid', 'cond', 'stageA'], ascending=[True, True, False])
    top = feats.groupby(['qid', 'cond'], sort=False).head(args.topk)
    top = top.drop_duplicates(['qid', 'db_idx'])[['qid', 'db_idx', 'smiles']]
else:
    feats = pd.read_parquet(args.feats, columns=['qid', 'db_idx', 'smiles', args.score_col])
    feats = feats.sort_values(['qid', args.score_col], ascending=[True, False])
    top = feats.groupby('qid', sort=False).head(args.topk)
if args.existing:
    ex = pd.read_parquet(args.existing, columns=['qid', 'db_idx'])
    top = top.merge(ex.assign(_ex=1), on=['qid', 'db_idx'], how='left')
    top = top[top._ex.isna()].drop(columns='_ex')
qs = pd.concat([pd.read_parquet(f) for f in args.queries.split(',')]).drop_duplicates('qid').set_index('qid')
top_by_q = dict(tuple(top.groupby('qid', sort=False)))
print('queries', len(top_by_q), 'pairs', len(top), flush=True)
AMAP = ALL_ADDUCTS if args.adduct_mode == 'all' else PROXY
gs = GlacierScorer(args.ckpt, workers=args.workers, batch_size=64, proxy=AMAP)
qids = list(top_by_q)
outs = []; t0 = time.time()
part_dir = args.out + '.parts'; os.makedirs(part_dir, exist_ok=True)
for c0 in range(0, len(qids), args.chunk):
    chunk = qids[c0:c0 + args.chunk]
    part = f'{part_dir}/{c0:07d}.parquet'
    if os.path.exists(part):
        outs.append(pd.read_parquet(part)); continue
    chunk_outs = []
    ents, meta = [], []
    for q in chunk:
        sub = top_by_q[q]
        spectra = query_spectra(np.asarray(qs.loc[q, 'rows']))
        smi = sub.smiles.tolist()
        ents += gs.entries_for(q, spectra, smi)
        meta.append((q, sub.db_idx.values, spectra, len(smi)))
    pred = gs.predict(ents)
    for q, dbi, spectra, n in meta:
        f = GlacierScorer.features(q, spectra, n, pred, proxy=AMAP)
        df = pd.DataFrame({'qid': q, 'db_idx': dbi, 'gl_mean': f[:, 0], 'gl_max': f[:, 1], 'gl_n': f[:, 2], 'gl_exact': f[:, 3]})
        chunk_outs.append(df)
    pd.concat(chunk_outs, ignore_index=True).to_parquet(part)
    outs += chunk_outs
    print(f'{c0 + len(chunk)}/{len(qids)} queries, {len(ents)} preds, {time.time()-t0:.0f}s', flush=True)
out = pd.concat(outs, ignore_index=True)
out.to_parquet(args.out)
print('done', out.shape)
