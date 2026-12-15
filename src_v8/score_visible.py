"""Score a submission on the visible test (exact copies of enveda-180 train rows) - sanity check only."""
import sys; sys.path.insert(0, 'src')
import pandas as pd, numpy as np
from metric import canon_ik14
t = pd.read_parquet('data/comp/test.parquet', columns=['molecule_id', 'precursor_mz', 'ms2_mzs'])
tr = pd.read_parquet('data/comp/train.parquet', columns=['precursor_mz', 'normalized_smiles', 'num_peaks', 'ingest_lib'], filters=[('ingest_lib', '==', 'enveda-180')])
t['n'] = t.ms2_mzs.map(len)
key = tr.groupby(['precursor_mz', 'num_peaks']).normalized_smiles.first()
t['smi'] = [key.get((p, n)) for p, n in zip(t.precursor_mz, t.n)]
truth = t.groupby('molecule_id').smi.agg(lambda s: s.dropna().iloc[0] if s.notna().any() else None)
for f in sys.argv[1:]:
    sub = pd.read_csv(f)
    assert sub.molecule_id.is_unique and sub.smiles.notna().all() and (sub.smiles.str.count(';') < 25).all()
    rr = []
    for mid, sm in zip(sub.molecule_id, sub.smiles):
        tk = canon_ik14(truth[mid]); r = 0
        for i, s in enumerate(sm.split(';'), 1):
            if canon_ik14(s) == tk:
                r = 1 / i; break
        rr.append(r)
    rr = np.array(rr); print(f, 'visible MRR', rr.mean().round(4), 'top1', (rr == 1).mean())
