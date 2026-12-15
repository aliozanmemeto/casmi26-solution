"""PubChem step 1: join CID-Mass + CID-SMILES, filter to single-component neutral organics in mass range.

Copy of src/prep_pubchem_1.py (md5 28f291481a6baec84a405e700546b334) with the charge clause restored behind --drop-charged.
The clause was in the first version of the script (2026-10-23 03:39 CEST) and was patched out at 09:59 CEST the same day.
work/pubchem_filtered.parquet, and through it the hard-negative pool work/hn2_smiles.parquet, came from the first version.

  with --drop-charged     the table for prep_hardneg2 (work/pubchem_filtered.parquet; logged 105260499 SMILES, 101685000 joined)
  without it              the table for prep_pubchem_2 and structdb2 (work/pubchem_filtered2.parquet; logged 112493114, 106458962)

OUT is required and an existing file is never replaced, because the default of the original script overwrites the only copy
of the old table.

Run with .venv/bin/python -I (polars 2.0.0). Row order does not depend on the polars pool size. The file bytes do: polars cuts
the sorted frame into one chunk per pool thread and parquet row groups follow the chunks. The originals came from a 16-thread
pool, so --layout-chunks 16 gives the original bytes at any pool size.
"""
import argparse, os, time
import polars as pl

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('out', help='output parquet, relative to the root unless absolute; refused if it exists')
ap.add_argument('--drop-charged', action='store_true', help=r"restore the old clause ~contains(r'[+-]\]')")
ap.add_argument('--layout-chunks', type=int, default=0, help='re-cut the frame into this many chunks before writing (rows unchanged)')
ap.add_argument('--root', default=os.environ.get('CASMI_ROOT', os.getcwd()), help='project root (default: CASMI_ROOT, else the current directory)')
a = ap.parse_args()
OUT = os.path.join(a.root, a.out)
if os.path.exists(OUT):
    raise SystemExit(f'refusing to overwrite {OUT}')
print('polars', pl.__version__, 'pool', pl.thread_pool_size(), 'drop_charged', a.drop_charged, flush=True)

t0 = time.time()
P = f'{a.root}/data/external/pubchem'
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
if a.drop_charged:
    # the old clause: no charged bracket atoms at all, so charge-separated neutrals (nitro, N-oxide) go too
    smi = smi.filter(~pl.col('smiles').str.contains(r'\.') & ~pl.col('smiles').str.contains(r'\[\d') &
                     ~pl.col('smiles').str.contains(r'[+-]\]'))
    print('smiles single-component, no isotopes, no charges', smi.height, flush=True)
else:
    # single component, no isotope labels; charge-separated groups (nitro, N-oxide) are kept: net neutrality is enforced by the formula filter
    smi = smi.filter(~pl.col('smiles').str.contains(r'\.') & ~pl.col('smiles').str.contains(r'\[\d'))
    print('smiles single-component, no isotopes', smi.height, flush=True)
df = mass.join(smi, on='cid', how='inner').sort('mono')
print('joined', df.height, f'{time.time()-t0:.0f}s', flush=True)
if a.layout_chunks:
    size = -(-df.height // a.layout_chunks)
    df = df.rechunk()
    df = pl.concat([df.slice(i * size, size) for i in range(a.layout_chunks)], rechunk=False)
df.write_parquet(OUT, compression='zstd')
print(df.head(3)); print(df.select(pl.col('mono').quantile(0.5)))
