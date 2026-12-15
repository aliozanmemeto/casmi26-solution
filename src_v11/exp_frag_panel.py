"""Isomer-panel test of the fragmentation scorer: truth vs up to 63 same-formula PubChem isomers."""
import sys; sys.path.insert(0, 'src')
import numpy as np, pandas as pd, time, json
from fragtool import frag_features
from fingerprints import fp_from_smiles
vocab = json.load(open('work/vocab.json')); AL = vocab['ADDUCT_LIST']
ds = pd.read_parquet('work/train_ds.parquet', columns=['spec_idx', 'struct_row', 'adduct_id', 'lib'])
qh = pd.read_parquet('work/queries_H.parquet')
rep = pd.read_parquet('work/train_struct_rep.parquet')
hn = pd.read_parquet('work/hn_smiles.parquet')
hn_by_f = hn.groupby('formula').smiles.apply(list)
MZ = np.load('work/spec_mz.npy'); IT = np.load('work/spec_int.npy'); OFF = np.load('work/spec_off.npy')
fpk = np.load('work/train_struct_fp_packed.npy')

def spec(row, floor=0.01, topn=50):
    i = ds.spec_idx.values[row]; a, b = OFF[i], OFF[i + 1]
    mz, it = MZ[a:b], IT[a:b]; m = it >= floor; mz, it = mz[m], it[m]
    if len(mz) > topn:
        idx = np.sort(np.argsort(-it)[:topn]); mz, it = mz[idx], it[idx]
    return mz, it, AL[ds.adduct_id.values[row]]

rng = np.random.default_rng(0)
for split in ['H_np', 'H_e180', 'H_coc']:
    q = qh[(qh.split == split) & (qh.draw == 0)]
    q = q.sample(min(len(q), 150), random_state=0)
    ranks = {0: [], 1: [], 2: []}; t0 = time.time(); ncand = []
    for _, r in q.iterrows():
        srow = ds.struct_row.values[r.rows[0]]
        f = rep.molecular_formula.values[srow]; true_smi = rep.normalized_smiles.values[srow]
        iso = hn_by_f.get(f, [])
        tfp = fpk[srow]
        iso = [s for s in iso if not np.array_equal(np.packbits(fp_from_smiles(s)), tfp)][:63]
        if len(iso) < 5: continue
        cands = [true_smi] + iso; ncand.append(len(cands))
        spectra = [spec(x) for x in r.rows]
        F = frag_features(cands, spectra)
        for j in range(3):
            sc = F[:, j]
            ranks[j].append(1 + (sc > sc[0]).sum() + 0.5 * ((sc == sc[0]).sum() - 1))
    for j, nm in enumerate(['expl_1cut', 'expl_2cut', 'frac_peaks']):
        rk = np.array(ranks[j]); print(f'{split} {nm}: n={len(rk)} top1={np.mean(rk<=1):.3f} MRR={np.mean(1/rk):.3f} median_rank={np.median(rk):.1f} (cands~{np.mean(ncand):.0f}) {time.time()-t0:.0f}s')
