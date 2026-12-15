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
p.add_argument('--shortlist', type=int, default=300)
p.add_argument('--workers', type=int, default=14)
p.add_argument('--chunk', type=int, default=112)
p.add_argument('--dump_windows', default='', help='only dump whole-window stage-1 features (training data for the learned stage 1)')
p.add_argument('--dreams', action='store_true', help='DreaMS analog features (dre_* and window w_dre_*)')
p.add_argument('--stage1', default='', help='learned stage-1 model dir (train_stage1.py): shortlist by its score instead of the formula')
args = p.parse_args()
W = 'work'

FZ.load_resources(W, os.environ.get('CASMI_STRUCTDB', f'{W}/structdb'))
DS = pd.read_parquet(f'{W}/train_ds.parquet', columns=['spec_idx', 'adduct_id', 'pos', 'ce_min', 'ce_max', 'ce_n', 'prec_mz', 'lib'])
META_STD = pd.read_parquet(f'{W}/train_meta2.parquet', columns=['inchikey14']).inchikey14.values
MZ = np.load(f'{W}/spec_mz.npy', mmap_mode='r'); IT = np.load(f'{W}/spec_int.npy', mmap_mode='r'); OFF = np.load(f'{W}/spec_off.npy', mmap_mode='r')


def query_spectra(rows):
    out = []
    for r in rows:
        i = DS.spec_idx.values[r]; a, b = OFF[i], OFF[i + 1]
        prec = DS.prec_mz.values[r]
        mz, it = prep_peaks(np.asarray(MZ[a:b]), np.asarray(IT[a:b]), prec)
        out.append(dict(mz=mz, it=it, prec=prec, adduct=R['ADD'][DS.adduct_id.values[r]], adduct_id=int(DS.adduct_id.values[r]),
                        pos=int(DS.pos.values[r]), instr_id=0, ce_min=float(np.nan_to_num(DS.ce_min.values[r], nan=-1)),
                        ce_max=float(np.nan_to_num(DS.ce_max.values[r], nan=-1)), ce_n=float(DS.ce_n.values[r])))
    return out


def work1(q):
    truth_std = META_STD[DS.spec_idx.values[q['rows'][0]]]
    excl = R['LIB'].by_ik.get(truth_std, np.zeros(0, int))
    if q['cond'] == 'C1':
        excl = excl[DS.lib.values[excl] == q['src_lib']]
    elif q['cond'] == 'C1s':   # same-library replicates stay in the library; only the query spectra are removed
        excl = np.zeros(0, int)
    excl = np.union1d(excl, np.asarray(q['rows']))
    return FZ.stage1(query_spectra(q['rows']), excl_rows=excl, truth_std=truth_std)


def main():
    q = pd.read_parquet(args.queries)
    if args.limit and args.limit < len(q):
        q = q.sample(args.limit, random_state=0)
    q = q.to_dict('records')
    for r in q:
        r['cond'] = args.cond; r['rows'] = np.asarray(r['rows'])
    vocab = json.load(open(f'{W}/vocab.json'))
    enc, mol = load_encoder(args.enc, len(vocab['ADDUCT_LIST']), len(vocab['INSTR']))
    if args.dreams:
        FZ.enable_dreams(f'{W}/dreams_lib.npy', 'ext/weights/dreams/embedding_model.ckpt')
    if args.stage1:
        FZ.load_stage1(args.stage1, cross_fit=True)
    frames = []; windows = []; t0 = time.time(); n_empty = 0
    with get_context('fork').Pool(args.workers) as pool:
        for c0 in range(0, len(q), args.chunk):
            chunk = q[c0:c0 + args.chunk]
            res = pool.map(work1, chunk, chunksize=1)
            if args.dump_windows:
                for r, qq in zip(res, chunk):
                    if r['hi'] > r['lo'] and r['ok'].any():
                        FZ.score_shortlist(r, enc, mol, qq['qid'], shortlist=args.shortlist, window_out=windows)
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
        print('dumped', len(w), 'window rows of', w.qid.nunique(), 'queries; truth in window', round(w.groupby('qid').label.any().mean(), 4))
        return
    out = pd.concat(frames, ignore_index=True)
    out['cond'] = args.cond
    out.to_parquet(args.out)
    g = out.groupby('qid')
    print('empty queries', n_empty)
    print('queries', g.ngroups, 'truth in window', g.truth_in_window.first().mean(), 'truth in shortlist', g.label.any().mean())


if __name__ == '__main__':
    main()
