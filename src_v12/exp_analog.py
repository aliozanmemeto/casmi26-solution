"""Analog-search test: for class-2 style queries (own structure removed), how similar are the top analog structures to the truth?"""
import sys; sys.path.insert(0, 'src')
import numpy as np, pandas as pd, scipy.sparse as sp, json, time
from libindex import query_vectors
ds = pd.read_parquet('work/train_ds.parquet', columns=['spec_idx', 'struct_row', 'adduct_id', 'lib', 'prec_mz', 'split', 'neutral_mass'])
Mf = sp.load_npz('work/lib_frag.npz').tocsr(); Mn = sp.load_npz('work/lib_nl.npz').tocsr()
fpk = np.load('work/train_struct_fp_packed.npy')
fp_morgan = np.unpackbits(fpk, axis=1)[:, :4096].astype(bool)
qh = pd.read_parquet('work/queries_H.parquet')
MZ = np.load('work/spec_mz.npy'); IT = np.load('work/spec_int.npy'); OFF = np.load('work/spec_off.npy')
srow_all = ds.struct_row.values; nm_all = ds.neutral_mass.values
# exclude all holdout structures from library (class-2 condition for every H query)
lib_ok = ~ds.split.str.startswith('H').values
def tani(a, B):
    inter = (B & a).sum(1); return inter / (a.sum() + B.sum(1) - inter + 1e-9)
for split in ['H_np', 'H_coc', 'H_e180']:
    q = qh[(qh.split == split) & (qh.draw == 0)].head(200)
    best_t = []; top1_t = []; t0 = time.time()
    for _, r in q.iterrows():
        rows = np.array(r.rows)
        specs = []
        for x in rows:
            i = ds.spec_idx.values[x]; a, b = OFF[i], OFF[i + 1]
            specs.append((MZ[a:b], IT[a:b], ds.prec_mz.values[x]))
        Qf = query_vectors(specs, nl=False); Qn = query_vectors(specs, nl=True)
        S = (Qf @ Mf.T).toarray() + 0.5 * (Qn @ Mn.T).toarray()   # [k, Nlib]
        S = S.max(0); S[~lib_ok] = 0
        top = np.argsort(-S)[:20]
        truth = srow_all[rows[0]]
        tt = tani(fp_morgan[truth], fp_morgan[srow_all[top]])
        best_t.append(tt.max()); top1_t.append(tt[0])
    best_t = np.array(best_t); top1_t = np.array(top1_t)
    print(f'{split}: top1-analog Tanimoto median {np.median(top1_t):.3f}, frac>0.7 {np.mean(top1_t>0.7):.3f}; best-of-20 median {np.median(best_t):.3f}, frac>0.7 {np.mean(best_t>0.7):.3f} ({time.time()-t0:.0f}s)')
