"""Class-2 MRR by the truth's PubChem SID count from stage-B out-of-fold scores (train_stageB2 --scores_out)."""
import sys
import numpy as np, pandas as pd
for f in sys.argv[1:]:
    d = pd.read_parquet(f, columns=['qkey', 'cond', 'split', 'label', 'scoreB', 'n_sid'])
    d = d[(d['cond'] == 'C2') & d.split.isin(['H_coc', 'H_np', 'R_nl'])]
    rows = []
    for qk, g in d.groupby('qkey', sort=False):
        if not g.label.any():
            continue
        t = g[g.label].iloc[0]; k = 1 + int((g.scoreB.values > t.scoreB).sum())
        rows.append((t.n_sid, 1 / k if k <= 25 else 0.0))
    r = pd.DataFrame(rows, columns=['sid', 'rr'])
    lo = r[r.sid <= 20].rr.mean(); mid = r[(r.sid > 20) & (r.sid <= 100)].rr.mean(); hi = r[r.sid > 100].rr.mean()
    print(f'{f}: NP class-2 MRR | SID<=20 {lo:.4f} (n={int((r.sid <= 20).sum())}) | 21-100 {mid:.4f} | >100 {hi:.4f} | all {r.rr.mean():.4f}')
