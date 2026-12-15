"""Paired comparison of generator settings from gen_stageB_data --diag_only outputs (*_diag.parquet; same task sample): per task the
truth is covered if it is among the first KEEP isomers / 2-edit chains, or among the kept analog edits, or among the kept database
edits (union, as in production). Reports coverage by condition for all NP tasks and the reach-matched subset (truth without a library
one-edit parent, reweighted to database-parent reach 0.50), with the paired difference vs the first setting and a bootstrap CI over
structures. Usage: python gen_bench_paired.py name=diag.parquet ... [--keep 100]"""
import sys, os, argparse
import numpy as np, pandas as pd
os.chdir('/home/chi-pc/casmi')
sys.path.insert(0, 'src_v10')   # (copied to src_v13 2026-10-27: + C3S)
p = argparse.ArgumentParser(); p.add_argument('specs', nargs='+'); p.add_argument('--keep', type=int, default=100)
a = p.parse_args()
from train_ranker_utils import _split_map
qm = _split_map()
rs = pd.read_parquet('work/class3_reach_struct.parquet').set_index('struct')
tabs = {}
for spec in a.specs:
    n, f = spec.split('=')
    d = pd.read_parquet(f)
    d['cov'] = ((d.truth_rank_iso >= 0) & (d.truth_rank_iso < a.keep)) | (d.truth_edit >= 0) | (d.truth_dbedit >= 0)
    d['dbe'] = d.truth_dbedit >= 0
    tabs[n] = d.set_index(['qid', 'cond'])
names = list(tabs); base = names[0]
idx = tabs[base].index
for n in names[1:]:
    idx = idx.intersection(tabs[n].index)
T = pd.DataFrame(index=idx)
for n in names:
    T[n] = tabs[n].loc[idx, 'cov'].values; T[n + '_dbe'] = tabs[n].loc[idx, 'dbe'].values
T = T.reset_index(); T['split'] = T.qid.map(qm); T['struct'] = T.qid.str.rsplit('_', n=1).str[0]
T = T[T.split.isin(['H_np', 'H_coc', 'R_nl'])]
rng = np.random.default_rng(0)
def boot(x, col_a, col_b, w=None):
    dd = (x[col_b].astype(float) - x[col_a].astype(float)).values
    ww = np.ones(len(x)) if w is None else w
    codes, uq = pd.factorize(x.struct); k = len(uq)
    S = np.bincount(codes, weights=dd * ww, minlength=k); C = np.bincount(codes, weights=ww, minlength=k)
    W = rng.multinomial(k, np.full(k, 1 / k), size=2000).astype(float); bs = (W @ S) / (W @ C)
    return float(np.average(dd, weights=ww)), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
for cond in ['C3', 'C3S', 'C3L']:   # C3S (strict) = the test-faithful class-3 generation metric (RESULTS 2026-10-27)
    x = T[T['cond'] == cond]
    if not len(x):
        continue
    lib1 = x.struct.map(rs.lib1).eq(True).values; db1 = x.struct.map(rs.db1).eq(True).values
    xr = x[~lib1]; dbr = db1[~lib1]; sh = dbr.mean() if len(xr) else 0.5
    wr = np.where(dbr, 0.5 / max(sh, 1e-9), 0.5 / max(1 - sh, 1e-9))
    print(f'== {cond}: NP tasks {len(x)} | no-library-parent {len(xr)} (DB-parent share {sh:.3f})')
    for n in names:
        line = f'  {n:16s} union@{a.keep} {x[n].mean():.4f}  db-edit {x[n + "_dbe"].mean():.4f} | reach-matched {np.average(xr[n], weights=wr):.4f}'
        if n != base:
            m, lo, hi = boot(x, base, n); mr, lor, hir = boot(xr, base, n, wr)
            line += f'  | diff all {m:+.4f} [{lo:+.4f}, {hi:+.4f}]  reach-matched {mr:+.4f} [{lor:+.4f}, {hir:+.4f}]'
        print(line)
