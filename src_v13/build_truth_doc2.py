"""Documentation of every CV query structure, v2 (2026-10-27 fix of build_truth_doc.py, error-anatomy workflow finding): a structure's
documentation is the MAXIMUM over ALL its metric-positive rows in the stage-A tables (every structdb2 row with the truth's metric identity:
duplicates, tautomer / charge drawings), not the first label row. v1 took one row per structure with drop_duplicates, so a famous compound
with an undocumented duplicate row (e.g. N-acetylglucosamine: 1,399 synonyms) was flagged 'obscure' (65 of 701 obscure C2 truths in
the v11 lists, incl. all 12 obscure H_np queries). Membership (in_pc / in_coc) = any positive row. Structures without a label row fall back
to the structdb2 row flagged in_tr with the same IK14 (as v1). 'obscure' = n_syn <= 5 and n_pmid <= 2 (unchanged definition).
Writes work/truth_doc.parquet (v1 kept as work/truth_doc_v1.parquet). Usage: python build_truth_doc2.py [feature tables ...]"""
import sys, os, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from structdb import StructDB
COLS = ['n_sid', 'n_pmid', 'n_syn', 'n_patent', 'n_cid', 'in_pc', 'in_coc', 'coc_annot', 'n_org', 'n_coll', 'np_likeness']
MAXC = ['n_sid', 'n_pmid', 'n_syn', 'n_patent', 'n_cid', 'in_pc', 'in_coc', 'coc_annot', 'n_org', 'n_coll']   # np_likeness: of the best-documented row
os.chdir('/home/chi-pc/casmi')
DB = StructDB('work/structdb2')
tabs = sys.argv[1:] or sorted(f for f in glob.glob('work/feat8_v10_*.parquet') if not f.endswith('_orig.parquet'))
lab = pd.concat([pd.read_parquet(p, columns=['qid', 'db_idx', 'label']).query('label') for p in tabs], ignore_index=True)
lab['struct'] = lab.qid.str.rsplit('_', n=1).str[0]
lab = lab.drop_duplicates(['struct', 'db_idx'])
r = lab.db_idx.values.astype(np.int64)
for c in COLS:
    lab[c] = np.asarray(DB.f[c][r]).astype(float)
lab['_doc'] = np.log1p(lab.n_syn) + np.log1p(lab.n_pmid) + np.log1p(lab.n_sid)
best = lab.sort_values('_doc', ascending=False).drop_duplicates('struct').set_index('struct')
agg = lab.groupby('struct')[MAXC].max()
agg['np_likeness'] = best.np_likeness.reindex(agg.index)
agg['n_pos_rows'] = lab.groupby('struct').size()
qs = pd.concat([pd.read_parquet(f, columns=['qid', 'ik14']) for f in ['work/queries_H.parquet', 'work/queries_R.parquet']])
qs['struct'] = qs.qid.str.rsplit('_', n=1).str[0]
st = qs.drop_duplicates('struct')[['struct', 'ik14']].reset_index(drop=True)
have = st.struct.isin(agg.index)
out = st[have].join(agg, on='struct')
miss = st[~have].copy()
if len(miss):
    tr = np.flatnonzero(np.asarray(DB.f['in_tr']) > 0)
    ikm = {(k.decode() if isinstance(k, bytes) else str(k)): int(rw) for rw, k in zip(tr, np.asarray(DB.ik14[tr]))}
    miss['row'] = miss.ik14.map(ikm)
    miss = miss[miss.row.notna()].copy(); rr = miss.row.astype(np.int64).values
    for c in COLS:
        miss[c] = np.asarray(DB.f[c][rr]).astype(float)
    miss['n_pos_rows'] = 0
    out = pd.concat([out, miss.drop(columns=['row'])], ignore_index=True)
out['obscure'] = (out.n_syn <= 5) & (out.n_pmid <= 2)
print('query structures', len(st), '| from positive rows', int(have.sum()), '| fallback in_tr IK14', len(miss), '| unresolved', len(st) - len(out))
old = pd.read_parquet('work/truth_doc.parquet').set_index('struct').obscure if os.path.exists('work/truth_doc.parquet') else None
if old is not None:
    o = out.set_index('struct').obscure; j = pd.concat([old.rename('v1'), o.rename('v2')], axis=1, join='inner')
    print('obscure share v1', round(float(old.mean()), 4), 'v2', round(float(o.mean()), 4), '| v1 obscure -> v2 documented',
          int((j.v1 & ~j.v2).sum()), '| v1 documented -> v2 obscure', int((~j.v1 & j.v2).sum()), '| common', len(j))
    if not os.path.exists('work/truth_doc_v1.parquet'):
        os.rename('work/truth_doc.parquet', 'work/truth_doc_v1.parquet')
out.to_parquet('work/truth_doc.parquet', index=False)
print('written work/truth_doc.parquet (v2)')
