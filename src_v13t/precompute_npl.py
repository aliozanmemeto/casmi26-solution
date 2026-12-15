"""Precompute the NP-likeness score (Ertl et al. 2008; RDKit Contrib NP_Score, the same score COCONUT reports) for every
structure of a structdb directory -> f_npl.npy (float32, NaN if unparseable). Resumable: chunk files, then concatenation."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import Pool
from rdkit import Chem, RDConfig, RDLogger
RDLogger.DisableLog('rdApp.*')
sys.path.append(os.path.join(RDConfig.RDContribDir, 'NP_Score'))
import npscorer
D = sys.argv[1]
NW = int(sys.argv[2]) if len(sys.argv) > 2 else 4
CH = 500_000
off = np.load(f'{D}/smiles_off.npy', mmap_mode='r')
N = len(off) - 1
os.makedirs(f'{D}/npl_parts', exist_ok=True)
FS = None


def work(c0):
    global FS
    out_f = f'{D}/npl_parts/{c0:010d}.npy'
    if os.path.exists(out_f):
        return c0
    if FS is None:
        FS = npscorer.readNPModel()
    blob = np.memmap(f'{D}/smiles.bin', dtype=np.uint8, mode='r')
    c1 = min(N, c0 + CH)
    res = np.full(c1 - c0, np.nan, dtype=np.float32)
    for i in range(c0, c1):
        m = Chem.MolFromSmiles(bytes(blob[off[i]:off[i + 1]]).decode())
        if m is not None:
            try:
                res[i - c0] = npscorer.scoreMol(m, FS)
            except Exception:
                pass
    np.save(out_f + '.tmp.npy', res); os.replace(out_f + '.tmp.npy', out_f)
    return c0


if __name__ == '__main__':
    t0 = time.time()
    starts = list(range(0, N, CH))
    with Pool(NW) as p:
        for k, c0 in enumerate(p.imap_unordered(work, starts)):
            print(f'{k + 1}/{len(starts)} chunks, {time.time() - t0:.0f}s', flush=True)
    full = np.concatenate([np.load(f'{D}/npl_parts/{c0:010d}.npy') for c0 in starts])
    assert len(full) == N
    np.save(f'{D}/f_npl.npy', full)
    print('done', full.shape, 'nan frac', float(np.isnan(full).mean()))
