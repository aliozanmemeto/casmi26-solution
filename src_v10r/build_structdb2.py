"""Memory-light structure DB builder: PubChem table is already mass-sorted; COCONUT/train-only additions are merged by
argsort of the mass column and SMILES gathered via Arrow take (no string sort). Writes the same layout as build_structdb.py
plus finalized per-column npy files (compact dtypes) and formula ids.
Usage: python build_structdb2.py work/pubchem_ik14_2.parquet work/structdb2"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, polars as pl, pyarrow as pa, pyarrow.compute as pc_
from chem_utils import formula_mass

t0 = time.time()
PCIN, D = sys.argv[1], sys.argv[2]
os.makedirs(D, exist_ok=True)
pcf = pl.read_parquet(PCIN)
cols_pop = [c for c in ['n_sid', 'n_pmid', 'n_syn', 'n_patent'] if c in pcf.columns]
print('pubchem rows', pcf.height, f'{time.time()-t0:.0f}s', flush=True)

coc = pd.read_csv('data/external/coconut/coconut_csv-10-2026.csv', usecols=['canonical_smiles', 'standard_inchi_key', 'molecular_formula', 'np_likeness', 'annotation_level', 'organisms', 'collections'], low_memory=False)
coc['ik14'] = coc.standard_inchi_key.str[:14]
coc['n_org'] = coc.organisms.fillna('').map(lambda s: 0 if s == '' else s.count('|') + 1)
coc['n_coll'] = coc.collections.fillna('').map(lambda s: 0 if s == '' else s.count('|') + 1)
coc = coc.sort_values('annotation_level', ascending=False).drop_duplicates('ik14')
meta = pd.read_parquet('work/train_meta2.parquet', columns=['inchikey14', 'normalized_smiles', 'molecular_formula', 'ik14_metric', 'ingest_lib'])
tr = meta.groupby('inchikey14').agg(tr_smiles=('normalized_smiles', 'first'), tr_formula=('molecular_formula', 'first'),
                                    tr_nspec=('ik14_metric', 'size'), tr_nlib=('ingest_lib', 'nunique'),
                                    tr_e180=('ingest_lib', lambda s: (s == 'enveda-180').any())).reset_index().rename(columns={'inchikey14': 'ik14'})
del meta

# annotations keyed by ik14
ann = pl.from_pandas(coc[['ik14', 'canonical_smiles', 'molecular_formula', 'np_likeness', 'annotation_level', 'n_org', 'n_coll']]).rename(
    {'canonical_smiles': 'coc_smiles', 'molecular_formula': 'coc_formula', 'annotation_level': 'coc_annot'}).join(
    pl.from_pandas(tr), on='ik14', how='full', coalesce=True)
# PubChem part: attach annotations by key (no SMILES movement)
pk = pcf.select(['ik14']).with_row_index('pos').join(ann.drop(['coc_smiles', 'coc_formula', 'tr_smiles', 'tr_formula']), on='ik14', how='left').sort('pos')
# additions: structures not in PubChem
add = ann.join(pcf.select('ik14'), on='ik14', how='anti')
add = add.with_columns([pl.coalesce(['tr_smiles', 'coc_smiles']).alias('smiles'), pl.coalesce(['tr_formula', 'coc_formula']).alias('formula')])
fm = {f: formula_mass(f) for f in add['formula'].unique().to_list() if f}
add = add.with_columns(pl.col('formula').replace_strict({k: v for k, v in fm.items() if v == v}, default=None).alias('mono'))
add = add.filter(pl.col('mono').is_not_null() & (pl.col('mono') >= 140) & (pl.col('mono') <= 1300) & pl.col('smiles').is_not_null())
print('additions', add.height, f'{time.time()-t0:.0f}s', flush=True)

mono = np.concatenate([pcf['mono'].to_numpy(), add['mono'].to_numpy()])
order = np.argsort(mono, kind='stable')
N = len(order)
np.save(f'{D}/mono.npy', mono[order])
ik = np.concatenate([pcf['ik14'].cast(pl.Binary).to_numpy().astype('S14'), add['ik14'].cast(pl.Binary).to_numpy().astype('S14')])
np.save(f'{D}/ik14.npy', ik[order]); del ik
smi = pa.concat_arrays([pcf['smiles'].to_arrow().cast(pa.large_string()).combine_chunks() if isinstance(pcf['smiles'].to_arrow(), pa.ChunkedArray) else pcf['smiles'].to_arrow().cast(pa.large_string()),
                        add['smiles'].to_arrow().cast(pa.large_string())])
smi = pc_.take(smi, pa.array(order))
if isinstance(smi, pa.ChunkedArray):
    smi = smi.combine_chunks()
b = smi.buffers(); off = np.frombuffer(b[1], dtype=np.int64)[smi.offset:smi.offset + len(smi) + 1].copy()
data = np.frombuffer(b[2], dtype=np.uint8)[off[0]:off[-1]]; off = off - off[0]
data.tofile(f'{D}/smiles.bin'); np.save(f'{D}/smiles_off.npy', off)
del smi, b, data
print('smiles written', f'{time.time()-t0:.0f}s', flush=True)


def col(name, pc_vals, add_vals, dtype, fill=0):
    v = np.concatenate([np.nan_to_num(pc_vals.astype(np.float64), nan=fill), np.nan_to_num(add_vals.astype(np.float64), nan=fill)])
    if dtype == np.uint16:
        v = np.clip(v, 0, 65535)
    np.save(f'{D}/f_{name}.npy', v[order].astype(dtype))


z = lambda n: np.zeros(n)
npc, nad = pcf.height, add.height
for c in cols_pop + ['n_cid']:
    col(c, pcf[c].to_numpy(), z(nad), np.uint16)
col('in_pc', np.ones(npc), z(nad), np.bool_)
col('in_coc', pk['coc_annot'].is_not_null().to_numpy().astype(float), add['coc_smiles'].is_not_null().to_numpy().astype(float), np.bool_)
col('in_tr', pk['tr_nspec'].is_not_null().to_numpy().astype(float), add['tr_smiles'].is_not_null().to_numpy().astype(float), np.bool_)
for c in ['tr_nspec', 'tr_nlib', 'coc_annot', 'n_org', 'n_coll']:
    col(c, pk[c].fill_null(0).to_numpy(), add[c].fill_null(0).to_numpy(), np.uint16)
col('tr_e180', pk['tr_e180'].fill_null(False).to_numpy().astype(float), add['tr_e180'].fill_null(False).to_numpy().astype(float), np.bool_)
col('np_likeness', pk['np_likeness'].fill_null(-99.0).to_numpy(), add['np_likeness'].fill_null(-99.0).to_numpy(), np.float32, fill=-99.0)
forms = pl.concat([pcf.select('formula'), add.select('formula')])['formula']
voc = forms.unique().sort()
fid = pl.DataFrame({'formula': forms}).with_row_index('i').join(pl.DataFrame({'formula': voc, 'fid': np.arange(len(voc), dtype=np.int32)}), on='formula', how='left').sort('i')['fid'].to_numpy()
np.save(f'{D}/f_formula_id.npy', fid[order].astype(np.int32))
open(f'{D}/formula_vocab.txt', 'w').write('\n'.join(voc.to_list()))
print('done', N, 'rows', f'{time.time()-t0:.0f}s')
