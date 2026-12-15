"""GLACIER features for stage-B tables (DB + generated rows), keyed by (qid, smiles); conds of a query share predictions.
Run in .venv_msp with PYTHONPATH=ext/dgl_stub:ext/ms-pred/src."""
import sys, os, argparse, time, json
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from pipeline import prep_peaks
from glacier_feat import GlacierScorer, PROXY, ALL_ADDUCTS, GL_COLS, GLACIER_SCORING

p = argparse.ArgumentParser()
p.add_argument('--sb', required=True)
p.add_argument('--queries', required=True)
p.add_argument('--out', required=True)
p.add_argument('--ckpt', required=True)
p.add_argument('--adduct_mode', default='all', choices=['proxy', 'all'])
p.add_argument('--workers', type=int, default=8)
p.add_argument('--chunk', type=int, default=400)
p.add_argument('--existing', default='')
args = p.parse_args()
W = 'work'
DS = pd.read_parquet(f'{W}/train_ds.parquet', columns=['spec_idx', 'adduct_id', 'prec_mz'])
CE_ALL = pd.read_parquet('data/comp/train.parquet', columns=['collision_energy_ev']).collision_energy_ev.values
ADD = json.load(open(f'{W}/vocab.json'))['ADDUCT_LIST']
MZ = np.load(f'{W}/spec_mz.npy', mmap_mode='r'); IT = np.load(f'{W}/spec_int.npy', mmap_mode='r'); OFF = np.load(f'{W}/spec_off.npy', mmap_mode='r')


def query_spectra(rows):
    out = []
    for r in rows:
        i = DS.spec_idx.values[r]; a, b = OFF[i], OFF[i + 1]
        prec = DS.prec_mz.values[r]
        mz, it = prep_peaks(np.asarray(MZ[a:b]), np.asarray(IT[a:b]), prec)
        ce = CE_ALL[i]; ce = list(dict.fromkeys(float(np.round(x)) for x in ce)) if ce is not None and len(ce) else [30.0]   # every energy of a stepped spectrum
        out.append(dict(mz=mz, it=it, prec=prec, adduct=ADD[DS.adduct_id.values[r]], ce=ce))
    return out


sb = pd.read_parquet(args.sb, columns=['qid', 'smiles']).drop_duplicates()
if args.existing:
    ex = pd.concat([pd.read_parquet(f, columns=['qid', 'smiles']) for f in args.existing.split(',')]).drop_duplicates()   # comma-separated tables
    sb = sb.merge(ex.assign(_e=1), on=['qid', 'smiles'], how='left'); sb = sb[sb._e.isna()].drop(columns='_e')
qs = pd.concat([pd.read_parquet(f) for f in args.queries.split(',')]).drop_duplicates('qid').set_index('qid')
by_q = dict(tuple(sb.groupby('qid', sort=False)))
AMAP = ALL_ADDUCTS if args.adduct_mode == 'all' else PROXY
gs = GlacierScorer(args.ckpt, workers=args.workers, batch_size=64, proxy=AMAP)
qids = list(by_q); outs = []; t0 = time.time()
part_dir = args.out + '.parts'; os.makedirs(part_dir, exist_ok=True)
print('queries', len(qids), 'pairs', len(sb), flush=True)
for c0 in range(0, len(qids), args.chunk):
    part = f'{part_dir}/{c0:07d}.parquet'
    if os.path.exists(part):
        outs.append(pd.read_parquet(part)); continue
    ents, meta = [], []
    for q in qids[c0:c0 + args.chunk]:
        smi = by_q[q].smiles.tolist()
        spectra = query_spectra(np.asarray(qs.loc[q, 'rows']))
        ents += gs.entries_for(q, spectra, smi)
        meta.append((q, smi, spectra))
    pred = gs.predict(ents)
    rows = []
    for q, smi, spectra in meta:
        f = GlacierScorer.features(q, spectra, len(smi), pred, proxy=AMAP)
        rows.append(pd.DataFrame(dict({'qid': q, 'smiles': smi}, **{c: f[:, j] for j, c in enumerate(GL_COLS)})))
    df = pd.concat(rows, ignore_index=True); df.to_parquet(part); outs.append(df)
    print(f'{min(c0 + args.chunk, len(qids))}/{len(qids)} queries, {len(ents)} preds, {time.time()-t0:.0f}s', flush=True)
out = pd.concat(outs, ignore_index=True)
out.to_parquet(args.out)
import hashlib
json.dump({'ckpt': os.path.abspath(args.ckpt), 'ckpt_md5': hashlib.md5(open(args.ckpt, 'rb').read()).hexdigest(),
           'adduct_mode': args.adduct_mode, 'instrument': gs.instrument, 'scoring': GLACIER_SCORING},
          open(args.out + '.meta.json', 'w'), indent=1)   # provenance: train_stageB2 records it, kaggle_infer checks it
print('done', out.shape)
