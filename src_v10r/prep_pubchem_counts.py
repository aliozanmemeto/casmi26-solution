"""Per-CID popularity counts from PubChem Extras (PMID, SID, Patent, Synonym), with salt->parent propagation."""
import polars as pl, time, os, sys
P = 'data/external/pubchem'
t0 = time.time()
which = sys.argv[1:] or ['pmid', 'sid', 'parent', 'syn', 'patent']

def cnt(fname, ncols, names, filt=None, out=None):
    lf = pl.scan_csv(f'{P}/{fname}', separator='\t', has_header=False, new_columns=names, quote_char=None,
                     schema_overrides={names[0]: pl.Int64})
    if filt is not None:
        lf = lf.filter(filt)
    df = lf.group_by(names[0]).agg(pl.len().alias(out)).collect(engine='streaming')
    print(fname, df.height, f'{time.time()-t0:.0f}s', flush=True)
    return df

if 'pmid' in which:
    d = cnt('CID-PMID.gz', 3, ['cid', 'pmid', 'type'], out='n_pmid'); d.write_parquet('work/pc_n_pmid.parquet')
if 'sid' in which:
    d = cnt('CID-SID.gz', 3, ['cid', 'sid', 'type'], out='n_sid'); d.write_parquet('work/pc_n_sid.parquet')
if 'syn' in which and os.path.exists(f'{P}/CID-Synonym-filtered.gz'):
    d = cnt('CID-Synonym-filtered.gz', 2, ['cid', 'syn'], out='n_syn'); d.write_parquet('work/pc_n_syn.parquet')
if 'patent' in which and os.path.exists(f'{P}/CID-Patent.gz'):
    d = cnt('CID-Patent.gz', 2, ['cid', 'pat'], out='n_patent'); d.write_parquet('work/pc_n_patent.parquet')
if 'parent' in which:
    par = pl.read_csv(f'{P}/CID-Parent.gz', separator='\t', has_header=False, new_columns=['cid', 'parent'], quote_char=None,
                      schema_overrides={'cid': pl.Int64, 'parent': pl.Int64})
    par.write_parquet('work/pc_parent.parquet'); print('parent rows', par.height)
