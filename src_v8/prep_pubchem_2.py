"""PubChem step 2 (memory-light): CID->IK14 for filtered CIDs, popularity aggregated per IK14
(salt/mixture CIDs propagated to parent), representative = lowest CID; mass-sorted output."""
import polars as pl, time, gc, os, sys
FILT = sys.argv[1] if len(sys.argv) > 1 else 'work/pubchem_filtered.parquet'
IKMAP = sys.argv[2] if len(sys.argv) > 2 else 'work/pc_ikmap.parquet'
OUTP = sys.argv[3] if len(sys.argv) > 3 else 'work/pubchem_ik14.parquet'
t0 = time.time()
P = 'data/external/pubchem'
if not os.path.exists(IKMAP):
    cids = pl.read_parquet(FILT, columns=['cid'])
    ik = (pl.scan_csv(f'{P}/CID-InChI-Key.gz', separator='\t', has_header=False, new_columns=['cid', 'inchi', 'ikey'], quote_char=None,
                      schema_overrides={'cid': pl.Int64, 'inchi': pl.Utf8, 'ikey': pl.Utf8})
          .select(['cid', pl.col('ikey').str.slice(0, 14).alias('ik14')])
          .join(cids.lazy(), on='cid', how='semi').collect(engine='streaming'))
    ik.write_parquet(IKMAP); print('ikmap', ik.height, f'{time.time()-t0:.0f}s', flush=True)
    del ik, cids; gc.collect()
ik = pl.read_parquet(IKMAP)
# popularity per CID -> parent
pop = pl.read_parquet('work/pc_n_sid.parquet').join(pl.read_parquet('work/pc_n_pmid.parquet'), on='cid', how='full', coalesce=True)
for extra in ['pc_n_syn.parquet', 'pc_n_patent.parquet']:
    if os.path.exists(f'work/{extra}'):
        pop = pop.join(pl.read_parquet(f'work/{extra}'), on='cid', how='full', coalesce=True)
pop = pop.fill_null(0)
cols = [c for c in pop.columns if c != 'cid']
par = pl.read_parquet('work/pc_parent.parquet')
pop = pop.join(par, on='cid', how='left').with_columns(pl.coalesce(['parent', 'cid']).alias('tgt')).drop(['cid', 'parent'])
pop = pop.group_by('tgt').agg([pl.col(c).sum() for c in cols]).rename({'tgt': 'cid'})
print('pop', pop.height, cols, f'{time.time()-t0:.0f}s', flush=True)
del par; gc.collect()
agg = (ik.join(pop, on='cid', how='left').fill_null(0)
       .group_by('ik14').agg([pl.col('cid').min().alias('cid'), pl.len().alias('n_cid')] + [pl.col(c).sum() for c in cols]))
print('agg', agg.height, f'{time.time()-t0:.0f}s', flush=True)
del ik, pop; gc.collect()
filt = pl.read_parquet(FILT)
out = agg.join(filt, on='cid', how='left').sort('mono')
print('missing smiles', out['smiles'].null_count())
out.write_parquet(OUTP, compression='zstd')
print('written', out.height, f'{time.time()-t0:.0f}s')
print(out.select([pl.col(c).mean().alias(c) for c in cols + ['n_cid']]))
