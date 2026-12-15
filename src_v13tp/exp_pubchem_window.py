import sys; sys.path.insert(0, 'src')
import numpy as np, pandas as pd, polars as pl
pc = pl.read_parquet('work/pubchem_filtered.parquet', columns=['mono', 'formula'])
mono = pc['mono'].to_numpy(); form = pc['formula']
meta = pd.read_parquet('work/train_meta2.parquet', columns=['ingest_lib', 'ik14_metric', 'molecular_formula', 'neutral_mass_obs', 'M_true'])
q = meta[meta.ingest_lib == 'enveda-np-examples'].groupby('ik14_metric').agg(M=('neutral_mass_obs', 'median'), Mt=('M_true', 'first'), f=('molecular_formula', 'first'))
for ppm in [3, 5, 10]:
    n = []; nf = []; ntrue_form = []
    for M, f in zip(q.M, q.f):
        lo, hi = np.searchsorted(mono, M * (1 - ppm * 1e-6)), np.searchsorted(mono, M * (1 + ppm * 1e-6))
        n.append(hi - lo)
        fs = form[lo:hi]
        nf.append(fs.n_unique() if hi > lo else 0)
        ntrue_form.append((fs == f).sum() if hi > lo else 0)
    n = np.array(n); print(f'ppm={ppm}: candidates per query median={np.median(n):.0f} p90={np.percentile(n,90):.0f} max={n.max()}; formulas median={np.median(nf):.0f}; same-formula isomers median={np.median(ntrue_form):.0f}; true formula present={np.mean(np.array(ntrue_form)>0):.3f}')
