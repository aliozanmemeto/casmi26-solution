"""PubChem step 1: join CID-Mass + CID-SMILES, filter to single-component neutral organics in mass range."""
import polars as pl, time
t0 = time.time()
P = 'data/external/pubchem'
mass = pl.read_csv(f'{P}/CID-Mass.gz', separator='\t', has_header=False, new_columns=['cid', 'formula', 'mono', 'exact'],
                   schema_overrides={'cid': pl.Int64, 'formula': pl.Utf8, 'mono': pl.Float64, 'exact': pl.Float64}, quote_char=None)
print('mass rows', mass.height, f'{time.time()-t0:.0f}s', flush=True)
ALLOWED = r'^(?:(?:C|H|N|O|P|S|F|Cl|Br|I)\d*)+$'
mass = mass.filter(pl.col('formula').str.contains(ALLOWED) & pl.col('formula').str.contains(r'C') &
                   (pl.col('mono') >= 140) & (pl.col('mono') <= 1300)).select(['cid', 'formula', 'mono'])
print('after formula/mass filter', mass.height, f'{time.time()-t0:.0f}s', flush=True)
smi = pl.read_csv(f'{P}/CID-SMILES.gz', separator='\t', has_header=False, new_columns=['cid', 'smiles'],
                  schema_overrides={'cid': pl.Int64, 'smiles': pl.Utf8}, quote_char=None)
print('smiles rows', smi.height, f'{time.time()-t0:.0f}s', flush=True)
# single component, no isotope labels; charge-separated groups (nitro, N-oxide) are kept: net neutrality is enforced by the formula filter
smi = smi.filter(~pl.col('smiles').str.contains(r'\.') & ~pl.col('smiles').str.contains(r'\[\d'))
print('smiles single-component, no isotopes', smi.height, flush=True)
df = mass.join(smi, on='cid', how='inner').sort('mono')
print('joined', df.height, f'{time.time()-t0:.0f}s', flush=True)
import sys
OUT = sys.argv[1] if len(sys.argv) > 1 else 'work/pubchem_filtered.parquet'
df.write_parquet(OUT, compression='zstd')
print(df.head(3)); print(df.select(pl.col('mono').quantile(0.5)))
