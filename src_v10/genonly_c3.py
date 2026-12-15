"""Gen-only class-3 MRR in CV (the leaderboard gen_only probe's analogue): per C3/C3S/C3L query, the truth's reciprocal rank among
the GENERATED rows only (stage-B score order; 0 if absent or beyond 25). NP splits, lockbox excluded. class3R: C3 queries whose truth
has no library one-edit parent, reweighted to database-parent reach 0.50. Usage: genonly_c3.py name=scores.parquet ..."""
import sys, os, hashlib
os.chdir('/home/chi-pc/casmi')
import numpy as np, pandas as pd
rs = pd.read_parquet('work/class3_reach_struct.parquet').set_index('struct')
def lock(s):
    return int(hashlib.md5(f'lockbox:{s}'.encode()).hexdigest()[:8], 16) % 5 == 0
for spec in sys.argv[1:]:
    name, f = spec.split('=')
    d = pd.read_parquet(f, columns=['qkey', 'qid', 'cond', 'split', 'label', 'is_gen', 'scoreB'])
    d = d[d['cond'].isin(['C3', 'C3S', 'C3L']) & d.split.isin(['H_np', 'H_coc', 'R_nl'])]
    d['struct'] = d.qid.str.rsplit('_', n=1).str[0]
    d = d[~d.struct.map(lock)]
    g = d[d.is_gen.fillna(0) == 1].sort_values(['qkey', 'scoreB'], ascending=[True, False])
    g['rk'] = g.groupby('qkey').cumcount() + 1
    t = g[g.label].groupby('qkey').rk.min()
    q = d.drop_duplicates('qkey')[['qkey', 'cond', 'split', 'struct']].set_index('qkey')
    q['rr'] = (1.0 / t.reindex(q.index)).where(t.reindex(q.index) <= 25, 0.0).fillna(0.0)
    q['hit'] = t.reindex(q.index).notna()
    out = [name]
    for c in ['C3', 'C3S', 'C3L']:
        x = q[q['cond'] == c]
        if len(x):
            out.append(f'{c} n={len(x)} gen-only MRR {x.rr.mean():.4f} (truth generated {x.hit.mean():.3f})')
    x = q[(q['cond'] == 'C3') & q.struct.map(rs.lib1).eq(False).values]
    if len(x):
        db1 = x.struct.map(rs.db1).eq(True).values; sh = db1.mean()
        w = np.where(db1, 0.5 / max(sh, 1e-9), 0.5 / max(1 - sh, 1e-9))
        out.append(f'class3R n={len(x)} gen-only MRR {x.rr.mean():.4f} reweighted {np.average(x.rr, weights=w):.4f} (truth generated {np.average(x.hit, weights=w):.3f})')
    print(' | '.join(out), flush=True)
