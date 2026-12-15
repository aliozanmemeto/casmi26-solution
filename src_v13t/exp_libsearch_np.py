"""Class-1 style experiment: query enveda-np-examples timsTOF spectra against all other train spectra."""
import sys; sys.path.insert(0, 'src')
import numpy as np, pandas as pd, time
from numba import njit
from specsim import cosine_greedy, entropy_sim
from chem_utils import ADDUCTS

meta = pd.read_parquet('work/train_meta2.parquet', columns=['ingest_lib', 'ik14_metric', 'adduct', 'ionization_mode', 'prec_mz', 'neutral_mass_obs', 'M_true', 'n_peaks_clean', 'collision_energy_orig'])
MZ = np.load('work/spec_mz.npy'); IT = np.load('work/spec_int.npy'); OFF = np.load('work/spec_off.npy')

def get_spec(i, floor=0.01, topn=150):
    a, b = OFF[i], OFF[i + 1]
    mz, it = MZ[a:b], IT[a:b]
    m = it >= floor
    mz, it = mz[m], it[m]
    if len(mz) > topn:
        idx = np.sort(np.argsort(-it)[:topn]); mz, it = mz[idx], it[idx]
    return mz, it

q = meta[meta.ingest_lib == 'enveda-np-examples']
lib = meta[(meta.ingest_lib != 'enveda-np-examples') & (meta.n_peaks_clean > 0)]
# structure masses for candidate lookup
smass = lib.groupby('ik14_metric').M_true.first()
sk = smass.index.values; sm = smass.values; o = np.argsort(sm); sk, sm = sk[o], sm[o]
lib_by_struct = lib.groupby('ik14_metric').indices  # positions into lib
lib_idx = lib.index.values  # spec_idx == row index
lib_mode = lib.ionization_mode.values; lib_add = lib.adduct.values

def run(floor, tol, sim, ppm=10, same_adduct=False):
    rr = []; top1 = 0; ncand = []; t0 = time.time()
    for ik, g in q.groupby('ik14_metric'):
        M = np.median(g.neutral_mass_obs.values)
        lo, hi = np.searchsorted(sm, M * (1 - ppm * 1e-6)), np.searchsorted(sm, M * (1 + ppm * 1e-6))
        cands = sk[lo:hi]; ncand.append(len(cands))
        qspecs = [(get_spec(i, floor), mode, add) for i, mode, add in zip(g.index.values, g.ionization_mode.values, g.adduct.values)]
        scores = {}
        for c in cands:
            best = 0.0
            for p in lib_by_struct[c]:
                ridx = lib_idx[p]; rmz, rit = get_spec(ridx, floor)
                if len(rmz) == 0: continue
                for (qmz, qit), mode, add in qspecs:
                    if mode != lib_mode[p] or len(qmz) == 0: continue
                    if same_adduct and add != lib_add[p]: continue
                    if sim == 'cos':
                        s, _ = cosine_greedy(qmz, np.sqrt(qit), rmz, np.sqrt(rit), tol)
                    else:
                        s = entropy_sim(qmz, qit, rmz, rit, tol)
                    if s > best: best = s
            scores[c] = best
        ranked = sorted(scores, key=lambda k: -scores[k])
        r = ranked.index(ik) + 1 if ik in ranked else 999
        rr.append(1.0 / r if r <= 25 else 0.0); top1 += r == 1
    print(f'floor={floor} tol={tol} sim={sim} same_adduct={same_adduct}: MRR={np.mean(rr):.4f} top1={top1}/{len(rr)} median_cands={np.median(ncand)} ({time.time()-t0:.0f}s)', flush=True)

for floor in [0.01, 0.002]:
    for sim in ['cos', 'ent']:
        run(floor, 0.01, sim)
run(0.01, 0.005, 'ent'); run(0.01, 0.02, 'ent'); run(0.01, 0.01, 'ent', same_adduct=True)
