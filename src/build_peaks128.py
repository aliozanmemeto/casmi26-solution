"""Fixed-size peak arrays for model training: top-128 peaks (floor 0.2% rel. intensity), sorted by m/z."""
import numpy as np, pandas as pd, time
K = 128; FLOOR = 0.002
ds = pd.read_parquet('work/train_ds.parquet', columns=['spec_idx'])
MZ = np.load('work/spec_mz.npy'); IT = np.load('work/spec_int.npy'); OFF = np.load('work/spec_off.npy')
N = len(ds)
pmz = np.zeros((N, K), dtype=np.float64); pit = np.zeros((N, K), dtype=np.float16); npk = np.zeros(N, dtype=np.int16)
t0 = time.time()
for r, i in enumerate(ds.spec_idx.values):
    a, b = OFF[i], OFF[i + 1]
    mz, it = MZ[a:b], IT[a:b]
    m = it >= FLOOR
    mz, it = mz[m], it[m]
    if len(mz) > K:
        idx = np.sort(np.argpartition(-it, K - 1)[:K]); mz, it = mz[idx], it[idx]
    n = len(mz); pmz[r, :n] = mz; pit[r, :n] = it / it.max(); npk[r] = n
    if r % 500000 == 0: print(r, f'{time.time()-t0:.0f}s', flush=True)
np.save('work/p128_mz.npy', pmz); np.save('work/p128_int.npy', pit); np.save('work/p128_n.npy', npk)
print('done', N, 'mean peaks', npk.mean(), 'frac full', (npk == K).mean())
