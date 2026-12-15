"""Split query files by stage-A structure fold (train_ranker_utils.struct_fold, seed 0) for K-fold level-1 models: every query of
structure s goes to <out_prefix>_f<k>.parquet with k = struct_fold(s), so the fold-k encoder (never trained on fold-k structures)
featurizes it. Checks: the parts partition the input exactly.
Usage: python split_queries_by_fold.py work/qH0.parquet [--folds 5]"""
import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from train_ranker_utils import struct_fold
p = argparse.ArgumentParser(); p.add_argument('paths', nargs='+'); p.add_argument('--folds', type=int, default=5)
a = p.parse_args()
for path in a.paths:
    q = pd.read_parquet(path)
    st = q.qid.str.rsplit('_', n=1).str[0].values
    fk = struct_fold(st, a.folds, 0)
    n = 0
    for k in range(a.folds):
        part = q[fk == k]
        part.to_parquet(path.replace('.parquet', f'_f{k}.parquet'))
        n += len(part)
    assert n == len(q), (path, n, len(q))
    print(path, len(q), 'queries ->', [int((fk == k).sum()) for k in range(a.folds)])
