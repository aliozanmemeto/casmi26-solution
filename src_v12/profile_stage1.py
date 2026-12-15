import sys, time, json; sys.path.insert(0, 'src')
import numpy as np, pandas as pd
import featurize as FZ
from featurize import R
from pipeline import prep_peaks, consensus_mass, cand_fps
from libindex import query_vectors
FZ.load_resources('work', 'work/structdb')
t = pd.read_parquet('data/comp/test.parquet')
vocab = json.load(open('work/vocab.json')); AID = {a: i for i, a in enumerate(vocab['ADDUCT_LIST'])}
tim = {'window+smiles': 0, 'fps': 0, 'lib': 0, 'analog': 0, 'frag': 0}
nq = 0; ncand = 0
for mid, g in list(t.groupby('molecule_id'))[:15]:
    specs = []
    for r in g.itertuples():
        mz, it = prep_peaks(np.asarray(r.ms2_mzs), np.asarray(r.ms2_normalized_intensities), r.precursor_mz)
        specs.append(dict(mz=mz, it=it, prec=r.precursor_mz, adduct=r.adduct, adduct_id=AID[r.adduct], pos=int(r.ionization_mode == 'positive'), instr_id=0, ce_min=20., ce_max=20., ce_n=1.))
    t0 = time.time(); M, _ = consensus_mass(specs); lo, hi = R['DB'].window(M, 10); smi = R['DB'].smiles(np.arange(lo, hi)); tim['window+smiles'] += time.time() - t0
    t0 = time.time(); fps, ok = cand_fps(smi); tim['fps'] += time.time() - t0
    t0 = time.time()
    for j in np.flatnonzero(R['DB'].f['in_tr'][lo:hi]):
        R['LIB'].match(R['DB'].ik14[lo + j].decode(), specs)
    tim['lib'] += time.time() - t0
    t0 = time.time()
    vec = [(s['mz'], s['it'], s['prec']) for s in specs]
    S = (query_vectors(vec) @ R['MF'].T).toarray() + 0.5 * (query_vectors(vec, nl=True) @ R['MN'].T).toarray()
    tim['analog'] += time.time() - t0
    t0 = time.time(); FZ.stage2((smi[:300], specs)); tim['frag'] += time.time() - t0
    nq += 1; ncand += hi - lo
print('queries', nq, 'mean candidates', ncand / nq)
print({k: round(v / nq, 3) for k, v in tim.items()}, 'sec/query (single process)')
