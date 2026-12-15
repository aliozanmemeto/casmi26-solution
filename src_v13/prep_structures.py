"""Build the unique-structure table of train.parquet with metric-canonical IK14 (parallel)."""
import sys; sys.path.insert(0, 'src')
import pandas as pd, numpy as np
from multiprocessing import Pool
from metric import canon_ik14

def work(smi):
    return canon_ik14(smi)

if __name__ == '__main__':
    df = pd.read_parquet('work/train_meta.parquet', columns=['normalized_smiles', 'inchikey', 'inchikey14', 'molecular_formula', 'ingest_lib'])
    u = df.drop_duplicates('normalized_smiles')[['normalized_smiles', 'inchikey', 'inchikey14', 'molecular_formula']].reset_index(drop=True)
    print('unique smiles', len(u))
    with Pool(16) as p:
        res = p.map(work, u.normalized_smiles.tolist(), chunksize=500)
    u['ik14_metric'] = res
    print('unparseable:', u.ik14_metric.isna().sum())
    print('metric ik14 == given inchikey14:', (u.ik14_metric == u.inchikey14).mean())
    diff = u[u.ik14_metric != u.inchikey14]
    print('n differing:', len(diff)); print(diff.head(10).to_string())
    # how many given-ik14 map to >1 metric ik14 and vice versa
    g = u.groupby('inchikey14').ik14_metric.nunique()
    print('given ik14 -> >1 metric key:', (g > 1).sum())
    g2 = u.groupby('ik14_metric').inchikey14.nunique()
    print('metric key -> >1 given ik14 (tautomer merges):', (g2 > 1).sum())
    u.to_parquet('work/train_structures.parquet')
