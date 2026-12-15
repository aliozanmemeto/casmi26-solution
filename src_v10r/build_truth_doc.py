"""Documentation of every CV query structure (for obscure-truth evaluation): PubChem/COCONUT prior columns of its structdb2 row.
Lookup: label rows (db_idx) of the stage-A feature tables, else the structdb2 row flagged in_tr with the same IK14.
'obscure' = n_syn <= 5 and n_pmid <= 2: the documentation range of real class-2 molecules (COCONUT structures without public
spectra: median 2 synonyms, 0 PubMed articles, vs 22 / 4 for CV class-2 truths).
Writes work/truth_doc.parquet (struct = qid prefix). Usage: python build_truth_doc.py [feature tables ...]"""
import sys, os, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from structdb import StructDB
COLS = ['n_sid', 'n_pmid', 'n_syn', 'n_patent', 'n_cid', 'in_pc', 'in_coc', 'coc_annot', 'n_org', 'n_coll', 'np_likeness']
DB = StructDB('work/structdb2')
tabs = sys.argv[1:] or sorted(glob.glob('work/feat8_v8r_*.parquet'))
lab = pd.concat([pd.read_parquet(p, columns=['qid', 'db_idx', 'label']).query('label') for p in tabs], ignore_index=True)
lab['struct'] = lab.qid.str.rsplit('_', n=1).str[0]
row = lab.drop_duplicates('struct').set_index('struct').db_idx
qs = pd.concat([pd.read_parquet(f, columns=['qid', 'ik14']) for f in ['work/queries_H.parquet', 'work/queries_R.parquet']])
qs['struct'] = qs.qid.str.rsplit('_', n=1).str[0]
st = qs.drop_duplicates('struct')[['struct', 'ik14']].reset_index(drop=True)
st['row'] = st.struct.map(row)
miss = st.row.isna()
if miss.any():
    tr = np.flatnonzero(np.asarray(DB.f['in_tr']) > 0)
    ikm = {(k.decode() if isinstance(k, bytes) else str(k)): int(r) for r, k in zip(tr, np.asarray(DB.ik14[tr]))}
    st.loc[miss, 'row'] = st.loc[miss, 'ik14'].map(ikm)
print('query structures', len(st), '| from label rows', int((~miss).sum()), '| from in_tr IK14', int((miss & st.row.notna()).sum()),
      '| unresolved', int(st.row.isna().sum()))
st = st[st.row.notna()].copy(); r = st.row.astype(np.int64).values
for c in COLS:
    st[c] = np.asarray(DB.f[c][r]).astype(float)
st['obscure'] = (st.n_syn <= 5) & (st.n_pmid <= 2)
st.drop(columns=['row']).to_parquet('work/truth_doc.parquet', index=False)
print('obscure share', round(float(st.obscure.mean()), 3), '| written work/truth_doc.parquet')
