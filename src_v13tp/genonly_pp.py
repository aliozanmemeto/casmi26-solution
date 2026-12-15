"""Gen-only class-3 MRR under a per-source hedge (2026-10-27; for the v11gen probe prediction). As src_v10/genonly_c3.py (truth's reciprocal
rank among the GENERATED rows of each C3 list, NP splits, lockbox excluded; class3R_w = C3 tasks without a library one-edit parent, db1
reweighted to 0.5; class3N = the same tasks reweighted to the novel-like (db1, iso1) cells of src_v13/class3n.py), but the generated rows
are first penalised by pen(gen_src) * within-list SD of scoreB over the whole list (as kaggle_infer does), which re-orders generated rows
of different sources. Usage: python genonly_pp.py name=scores.parquet:u,analog,c ..."""
import sys, os, hashlib
os.chdir('/home/chi-pc/casmi')
import numpy as np, pandas as pd
rs = pd.read_parquet('work/class3_reach_struct.parquet').set_index('struct')
cells = pd.read_parquet('work/class3n_cells.parquet').set_index('struct'); nov = pd.read_parquet('work/class3n_novel.parquet')
pn = pd.Series(np.where(nov.db1, 'T', 'F') + '|' + np.where(nov.iso1, 'T', 'F')).value_counts(normalize=True)
lock = lambda s: int(hashlib.md5(f'lockbox:{s}'.encode()).hexdigest()[:8], 16) % 5 == 0
for spec in sys.argv[1:]:
    name, rest = spec.split('=', 1); f, cfg = rest.split(':'); u, an, c = [float(x) for x in cfg.split(',')]
    d = pd.read_parquet(f, columns=['qkey', 'qid', 'cond', 'split', 'label', 'is_gen', 'gen_src', 'scoreB'])
    d = d[(d['cond'] == 'C3') & d.split.isin(['H_np', 'H_coc', 'R_nl'])].copy()
    d['struct'] = d.qid.str.rsplit('_', n=1).str[0]; d = d[~d.struct.map(lock)]
    d['sd'] = d.groupby('qkey').scoreB.transform('std').fillna(1.0)
    d.loc[d.sd <= 0, 'sd'] = 1.0
    gen = d.is_gen.fillna(0).values == 1; src = d.gen_src.fillna(-1).values.astype(int)
    pen = np.where(src == 1, an, c) * gen
    d['s'] = d.scoreB.values - pen * d.sd.values
    g = d[gen].sort_values(['qkey', 's'], ascending=[True, False]); g['rk'] = g.groupby('qkey').cumcount() + 1
    t = g[g.label].groupby('qkey').rk.min()
    q = d.drop_duplicates('qkey')[['qkey', 'struct']].set_index('qkey')
    q['rr'] = (1.0 / t.reindex(q.index)).where(t.reindex(q.index) <= 25, 0.0).fillna(0.0)
    q = q[q.struct.map(rs.lib1).eq(False).values]
    db1 = q.struct.map(rs.db1).eq(True).values; sh = db1.mean()
    wR = np.where(db1, 0.5 / sh, 0.5 / (1 - sh))
    ck = np.where(db1, 'T', 'F') + '|' + np.where(q.struct.map(cells.iso1).eq(True).values, 'T', 'F')
    known = q.struct.map(cells.iso1).notna().values; pc = pd.Series(ck[known]).value_counts(normalize=True)
    wN = np.where(known, [pn.get(x, 0.0) / pc.get(x, 1.0) for x in ck], 0.0)
    print(f'{name} [{cfg}]: class3R n={len(q)} gen-only MRR plain {q.rr.mean():.4f} | class3R_w {np.average(q.rr, weights=wR):.4f} | '
          f'class3N {np.average(q.rr, weights=wN):.4f}', flush=True)
