"""DreaMS-analog features (dre_*) for stage-A feature tables, written as side tables work/dre_<table>.parquet
(qid, cond, db_idx, dre_*) so that running rounds keep their feature set; merge them in when building the next tables.
Per query: top-50 library spectra by DreaMS cosine (max over the query's spectra, same polarity, the table's exclusion rule:
C1 = truth spectra from the query's library, C2 = all truth spectra, C1s = none; the query spectra are always excluded).
Per candidate: Tanimoto (Morgan r2/4096) to the analog structures, propagated like the binned-analog features (featurize).
Usage: python add_dreams_feats.py work/feat2_H_C2.parquet:work/qH0.parquet [...]"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
from multiprocessing import get_context
from pipeline import prep_peaks, Library
from dreams_lite import load_dreams, preprocess
from featurize import dreams_feats, DRE_COLS
from fingerprints import _morgan, mol_from_smiles

W = 'work'
DS = pd.read_parquet(f'{W}/train_ds.parquet', columns=['spec_idx', 'pos', 'prec_mz', 'lib', 'struct_row'])
META_STD = pd.read_parquet(f'{W}/train_meta2.parquet', columns=['inchikey14']).inchikey14.values
MZ = np.load(f'{W}/spec_mz.npy', mmap_mode='r'); IT = np.load(f'{W}/spec_int.npy', mmap_mode='r'); OFF = np.load(f'{W}/spec_off.npy', mmap_mode='r')


def morgan_packed(smiles):
    m = mol_from_smiles(smiles)
    return np.packbits(_morgan.GetFingerprintAsNumPy(m)) if m is not None else np.zeros(512, np.uint8)


def main(pairs):
    lib = Library(W)
    FPM = np.unpackbits(np.load(f'{W}/train_struct_fp_packed.npy')[:, :512], axis=1).astype(bool)
    E = torch.from_numpy(np.load(f'{W}/dreams_lib.npy')).cuda()
    POS = torch.from_numpy(DS.pos.values.astype(bool)).cuda()
    DM = load_dreams('ext/weights/dreams/embedding_model.ckpt', 'cuda')
    tabs = [(t, q) for t, q in (p.split(':') for p in pairs)]
    # candidate fingerprints, once per database row
    cand = pd.concat([pd.read_parquet(t, columns=['db_idx', 'smiles']) for t, _ in tabs]).drop_duplicates('db_idx')
    t0 = time.time()
    with get_context('fork').Pool(int(os.environ.get('NW', '10'))) as p:
        fps = np.stack(p.map(morgan_packed, cand.smiles.tolist(), chunksize=2000))
    pos_of = pd.Series(np.arange(len(cand)), index=cand.db_idx.values)
    print('fingerprints', len(cand), f'{time.time() - t0:.0f}s', flush=True)
    emb_cache = {}
    for tpath, qpath in tabs:
        d = pd.read_parquet(tpath, columns=['qid', 'cond', 'db_idx'])
        qs = pd.read_parquet(qpath).set_index('qid')
        out = np.zeros((len(d), len(DRE_COLS)), np.float32)
        t1 = time.time()
        groups = d.groupby(['qid', 'cond'], sort=False).indices
        for gi, ((qid, cond), idx) in enumerate(groups.items()):
            q = qs.loc[qid]; rows = np.asarray(q['rows'])
            if qid not in emb_cache:
                X = []
                for r in rows:
                    i = DS.spec_idx.values[r]; a, b = OFF[i], OFF[i + 1]
                    mz, it = prep_peaks(np.asarray(MZ[a:b]), np.asarray(IT[a:b]), DS.prec_mz.values[r])
                    X.append(preprocess(mz, it, DS.prec_mz.values[r]))
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    emb_cache[qid] = torch.nn.functional.normalize(DM(torch.from_numpy(np.stack(X)).cuda()).float(), dim=-1).half()
            truth = META_STD[DS.spec_idx.values[rows[0]]]
            excl = lib.by_ik.get(truth, np.zeros(0, int))
            if cond == 'C1':
                excl = excl[DS.lib.values[excl] == q['src_lib']]
            elif cond == 'C1s':
                excl = np.zeros(0, int)
            excl = np.union1d(excl, rows)
            S = (emb_cache[qid] @ E.T).float()
            qpos = torch.from_numpy(DS.pos.values[rows].astype(bool)).cuda()
            S = S.masked_fill(POS[None, :] != qpos[:, None], -1.0).max(0).values
            S[torch.from_numpy(excl).cuda()] = -1
            sim, top = torch.topk(S, 50)
            top = top.cpu().numpy(); sim = sim.clamp_min(0).cpu().numpy()
            cfp = np.unpackbits(fps[pos_of[d.db_idx.values[idx]].values], axis=1).astype(bool)
            out[idx] = dreams_feats(cfp, FPM[DS.struct_row.values[top]], sim)
            if gi % 2000 == 0:
                print(tpath, gi, len(groups), f'{time.time() - t1:.0f}s', flush=True)
        for j, c in enumerate(DRE_COLS):
            d[c] = out[:, j]
        side = os.path.join(os.path.dirname(tpath), 'dre_' + os.path.basename(tpath))
        d.to_parquet(side)
        print('wrote', side, f'{time.time() - t1:.0f}s', flush=True)


if __name__ == '__main__':
    main(sys.argv[1:])
