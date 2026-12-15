"""C3 proxy coverage: is the truth among regioisomers of the top-K same-formula non-truth candidates (by OOF stage A)?"""
import sys; sys.path.insert(0, 'src')
import numpy as np, pandas as pd
from multiprocessing import Pool
from regio import regioisomers, group_moves
GEN = group_moves if (len(sys.argv) > 2 and sys.argv[2] == "group") else regioisomers
MAXV = int(sys.argv[3]) if len(sys.argv) > 3 else 150
from rdkit import Chem


def ik(s):
    m = Chem.MolFromSmiles(s)
    return Chem.MolToInchiKey(m)[:14] if m is not None else None

K = int(sys.argv[1]) if len(sys.argv) > 1 else 5
d = pd.read_parquet('work/feat_H_C2.parquet', columns=['qid', 'db_idx', 'label', 'smiles', 'formula_id'])
o = pd.read_parquet('work/oofA_v1b.parquet'); o = o[o.cond == 'C2']
d = d.merge(o[['qid', 'db_idx', 'stageA']], on=['qid', 'db_idx'])
qs = pd.read_parquet('work/queries_H.parquet', columns=['qid', 'split']).set_index('qid').split
truth = d[d.label].groupby('qid').agg(smi=('smiles', 'first'), fid=('formula_id', 'first'))
G = dict(tuple(d.groupby('qid')))


def work(q):
    g = G[q]
    tk = ik(truth.smi[q])
    cands = g[(~g.label) & (g.formula_id == truth.fid[q])].sort_values('stageA', ascending=False).smiles.head(K).tolist()
    n = 0; hit = False
    for c in cands:
        for v in GEN(c, max_out=MAXV):
            n += 1
            if ik(v) == tk:
                hit = True
    return q, hit, n, len(cands)


if __name__ == '__main__':
    qids = [q for q in truth.index if qs.get(q, '') in ('H_np', 'H_coc')]
    with Pool(8) as p:
        res = p.map(work, qids, chunksize=8)
    r = pd.DataFrame(res, columns=['qid', 'hit', 'n_var', 'n_cand']); r['split'] = r.qid.map(qs)
    print(f'top-{K} same-formula candidates, generator {GEN.__name__}, max {MAXV}:')
    print(r.groupby('split').agg(n=('hit', 'size'), coverage=('hit', 'mean'), mean_variants=('n_var', 'mean'), mean_cands=('n_cand', 'mean')).round(3))
