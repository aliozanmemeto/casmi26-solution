"""Unified candidate structure DB (keyed by standard IK14), mass-sorted, stored as columnar numpy + SMILES blob."""
import sys; sys.path.insert(0, 'src')
import numpy as np, pandas as pd, polars as pl, time, os
from chem_utils import formula_mass
t0 = time.time()
import sys
PCIN = sys.argv[1] if len(sys.argv) > 1 else 'work/pubchem_ik14.parquet'
DOUT = sys.argv[2] if len(sys.argv) > 2 else 'work/structdb'
pc = pl.read_parquet(PCIN)
cols_pop = [c for c in ['n_sid', 'n_pmid', 'n_syn', 'n_patent'] if c in pc.columns]
# COCONUT
coc = pd.read_csv('data/external/coconut/coconut_csv-10-2026.csv', usecols=['canonical_smiles', 'standard_inchi_key', 'molecular_formula', 'np_likeness', 'annotation_level', 'organisms', 'collections'], low_memory=False)
coc['ik14'] = coc.standard_inchi_key.str[:14]
coc['n_org'] = coc.organisms.fillna('').map(lambda s: 0 if s == '' else s.count('|') + 1)
coc['n_coll'] = coc.collections.fillna('').map(lambda s: 0 if s == '' else s.count('|') + 1)
coc = coc.sort_values('annotation_level', ascending=False).drop_duplicates('ik14')
coc_pl = pl.from_pandas(coc[['ik14', 'canonical_smiles', 'molecular_formula', 'np_likeness', 'annotation_level', 'n_org', 'n_coll']]).rename(
    {'canonical_smiles': 'coc_smiles', 'molecular_formula': 'coc_formula', 'annotation_level': 'coc_annot'})
# train structures
meta = pd.read_parquet('work/train_meta2.parquet', columns=['inchikey14', 'normalized_smiles', 'molecular_formula', 'ik14_metric', 'ingest_lib'])
tr = meta.groupby('inchikey14').agg(tr_smiles=('normalized_smiles', 'first'), tr_formula=('molecular_formula', 'first'),
                                    tr_nspec=('ik14_metric', 'size'), tr_nlib=('ingest_lib', 'nunique'),
                                    tr_e180=('ingest_lib', lambda s: (s == 'enveda-180').any())).reset_index().rename(columns={'inchikey14': 'ik14'})
tr_pl = pl.from_pandas(tr)
db = (pc.with_columns(pl.lit(True).alias('in_pc'))
      .join(coc_pl, on='ik14', how='full', coalesce=True)
      .join(tr_pl, on='ik14', how='full', coalesce=True))
db = db.with_columns([
    pl.coalesce(['smiles', 'tr_smiles', 'coc_smiles']).alias('smiles'),
    pl.coalesce(['formula', 'tr_formula', 'coc_formula']).alias('formula'),
    pl.col('in_pc').fill_null(False), pl.col('coc_smiles').is_not_null().alias('in_coc'), pl.col('tr_smiles').is_not_null().alias('in_tr'),
]).drop(['tr_smiles', 'coc_smiles', 'tr_formula', 'coc_formula'])
# fill mono for non-PubChem rows from formula
need = db.filter(pl.col('mono').is_null())
fm = {f: formula_mass(f) for f in need["formula"].unique().to_list() if f}
fm = {k: v for k, v in fm.items() if v == v}
db = db.with_columns(pl.when(pl.col('mono').is_null()).then(pl.col('formula').replace_strict(fm, default=None)).otherwise(pl.col('mono')).alias('mono'))
db = db.filter(pl.col('mono').is_not_null() & (pl.col('mono') >= 140) & (pl.col('mono') <= 1300)).sort('mono')
for c in cols_pop + ['n_cid', 'tr_nspec', 'tr_nlib', 'n_org', 'n_coll', 'coc_annot']:
    db = db.with_columns(pl.col(c).fill_null(0))
db = db.with_columns([pl.col('np_likeness').fill_null(-99.0), pl.col('tr_e180').fill_null(False), pl.col('cid').fill_null(-1)])
print(db.height, 'in_pc', db['in_pc'].sum(), 'in_coc', db['in_coc'].sum(), 'in_tr', db['in_tr'].sum(),
      'coc_not_pc', db.filter(pl.col('in_coc') & ~pl.col('in_pc')).height, 'tr_not_pc', db.filter(pl.col('in_tr') & ~pl.col('in_pc')).height, f'{time.time()-t0:.0f}s', flush=True)
os.makedirs(DOUT, exist_ok=True)
D = DOUT
np.save(f'{D}/mono.npy', db['mono'].to_numpy())
np.save(f'{D}/ik14.npy', db['ik14'].cast(pl.Binary).to_numpy().astype('S14'))
import pyarrow as pa
arr = db['smiles'].to_arrow().cast(pa.large_string())
if isinstance(arr, pa.ChunkedArray):
    arr = arr.combine_chunks()
bufs = arr.buffers()
off = np.frombuffer(bufs[1], dtype=np.int64)[arr.offset:arr.offset + len(arr) + 1].copy()
data = np.frombuffer(bufs[2], dtype=np.uint8)
data = data[off[0]:off[-1]]; off = off - off[0]
data.tofile(f'{D}/smiles.bin')
np.save(f'{D}/smiles_off.npy', off)
del arr, bufs, data
feat = db.select(['cid', 'n_cid'] + cols_pop + ['in_pc', 'in_coc', 'in_tr', 'tr_nspec', 'tr_nlib', 'tr_e180', 'np_likeness', 'coc_annot', 'n_org', 'n_coll'])
feat.write_parquet(f'{D}/feat.parquet')
pl.DataFrame({'formula': db['formula']}).write_parquet(f'{D}/formula.parquet')
print('saved', f'{time.time()-t0:.0f}s')
