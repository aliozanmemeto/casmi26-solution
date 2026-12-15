"""DreaMS embeddings (L2-normalised, float16) for every library spectrum (train_ds rows) -> work/dreams_lib.npy.
Peaks go through the pipeline's prep_peaks first (as for queries), then dreams_lite.preprocess."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
from pipeline import prep_peaks
from dreams_lite import load_dreams, preprocess, D_MODEL

W = 'work'
OUT = sys.argv[1] if len(sys.argv) > 1 else f'{W}/dreams_lib.npy'
BS = 1024
ds = pd.read_parquet(f'{W}/train_ds.parquet', columns=['spec_idx', 'prec_mz'])
MZ = np.load(f'{W}/spec_mz.npy', mmap_mode='r'); IT = np.load(f'{W}/spec_int.npy', mmap_mode='r'); OFF = np.load(f'{W}/spec_off.npy', mmap_mode='r')
m = load_dreams('ext/weights/dreams/embedding_model.ckpt', 'cuda')
n = len(ds)
out = np.lib.format.open_memmap(OUT + '.tmp', mode='w+', dtype=np.float16, shape=(n, D_MODEL))
si, pm = ds.spec_idx.values, ds.prec_mz.values
t0 = time.time()
for c0 in range(0, n, BS):
    batch = []
    for r in range(c0, min(c0 + BS, n)):
        a, b = OFF[si[r]], OFF[si[r] + 1]
        mz, it = prep_peaks(np.asarray(MZ[a:b]), np.asarray(IT[a:b]), pm[r])
        batch.append(preprocess(mz, it, pm[r]))
    x = torch.from_numpy(np.stack(batch)).cuda()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        e = m(x).float()
    out[c0:c0 + len(batch)] = torch.nn.functional.normalize(e, dim=-1).cpu().numpy().astype(np.float16)
    if (c0 // BS) % 200 == 0:
        print(f'{c0 + len(batch)}/{n} {time.time() - t0:.0f}s', flush=True)
out.flush(); del out
os.replace(OUT + '.tmp', OUT)
print('done', n, f'{time.time() - t0:.0f}s')
