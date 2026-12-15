"""Blend out-of-fold score files of different rankers (same rows) within each query, for ensemble screening with compare_paired.
Methods: z (z-score of each model's scores within the query, weighted sum) | rank (within-query percentile rank, weighted sum) |
mean (weighted mean of the raw scores: what averaging boosters at inference does).
Inputs are stage-A OOF files (qid, cond, db_idx, stageA) or stage-B score files (qkey, smiles, scoreB, ...; --col scoreB).
Usage: python blend_oof.py --files a.parquet,b.parquet --weights 0.5,0.5 --out blend.parquet [--method z] [--col stageA]"""
import argparse
import numpy as np, pandas as pd

p = argparse.ArgumentParser()
p.add_argument('--files', required=True)
p.add_argument('--weights', required=True)
p.add_argument('--out', required=True)
p.add_argument('--method', default='z', choices=['z', 'rank', 'mean'])
p.add_argument('--col', default='stageA')
a = p.parse_args()
files = a.files.split(','); w = np.array([float(x) for x in a.weights.split(',')])
assert len(files) == len(w) and len(files) >= 2
key = ['qid', 'cond', 'db_idx'] if a.col == 'stageA' else ['qkey', 'smiles']
base = pd.read_parquet(files[0])
out = base.copy()
gk = (base.qid + '|' + base['cond'].astype(str)) if a.col == 'stageA' else base.qkey
tot = np.zeros(len(base))
for f, wi in zip(files, w):
    d = base[key].merge(pd.read_parquet(f, columns=key + [a.col]), on=key, how='left')
    assert len(d) == len(base) and d[a.col].notna().all(), f'{f}: rows differ from {files[0]}'
    v = d[a.col].astype(np.float64)
    g = v.groupby(gk.values)
    if a.method == 'z':
        x = (v - g.transform('mean')) / (g.transform('std').fillna(0) + 1e-9)
    elif a.method == 'rank':
        x = g.rank(pct=True)
    else:
        x = v / w.sum()
    tot += wi * x.values
out[a.col] = tot
out.to_parquet(a.out)
print('wrote', a.out, len(out), 'method', a.method, 'weights', w.tolist())
