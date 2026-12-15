"""Precompute packed MACCS keys (167 bits -> 21 bytes) for every structure of a structdb directory -> f_maccs.npy.
MACCS is ~70% of candidate-fingerprint time at inference. Resumable: writes chunk files, then concatenates."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import Pool
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import MACCSkeys
RDLogger.DisableLog('rdApp.*')
D = sys.argv[1]
NW = int(sys.argv[2]) if len(sys.argv) > 2 else 4
CH = 500_000
off = np.load(f'{D}/smiles_off.npy', mmap_mode='r')
N = len(off) - 1
os.makedirs(f'{D}/maccs_parts', exist_ok=True)


def work(c0):
    out_f = f'{D}/maccs_parts/{c0:010d}.npy'
    if os.path.exists(out_f):
        return c0
    blob = np.memmap(f'{D}/smiles.bin', dtype=np.uint8, mode='r')
    c1 = min(N, c0 + CH)
    res = np.zeros((c1 - c0, 21), dtype=np.uint8)
    arr = np.zeros(167, dtype=np.uint8)
    for i in range(c0, c1):
        m = Chem.MolFromSmiles(bytes(blob[off[i]:off[i + 1]]).decode())
        if m is None:
            continue
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(m), arr)
        res[i - c0] = np.packbits(arr)
    np.save(out_f + '.tmp.npy', res); os.replace(out_f + '.tmp.npy', out_f)
    return c0


if __name__ == '__main__':
    t0 = time.time()
    starts = list(range(0, N, CH))
    with Pool(NW) as p:
        for k, c0 in enumerate(p.imap_unordered(work, starts)):
            print(f'{k + 1}/{len(starts)} chunks, {time.time() - t0:.0f}s', flush=True)
    full = np.concatenate([np.load(f'{D}/maccs_parts/{c0:010d}.npy') for c0 in starts])
    assert len(full) == N
    np.save(f'{D}/f_maccs.npy', full)
    print('done', full.shape)
