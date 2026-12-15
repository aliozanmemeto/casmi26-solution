"""PubChem substance records from spectral-library depositors, per IK14 (same salt->parent propagation and IK14 aggregation as
prep_pubchem_2.py). Source: PubChem Substance/Extras/SID-Map.gz (SID, source name, registry id, standardized CID).
Columns: sp_mona (MassBank of North America), sp_mbeu (MassBank Europe), sp_nist (NIST MS Data Center / NIST / WebBook),
sp_gmd (Golm GC-MS), sp_hmdb (HMDB), sp_wcmc (West Coast Metabolomics Center), sp_mwb (Metabolomics Workbench).
Writes work/pc_specsrc_ik14.parquet (ik14 + counts)."""
import polars as pl, time
t0 = time.time()
SRC = {
    'sp_mona': ['MassBank of North America (MoNA)', 'MassBank of North America - MoNA'],
    'sp_mbeu': ['MassBank Europe'],
    'sp_nist': ['NIST Mass Spectrometry Data Center', 'NIST', 'NIST Chemistry WebBook'],
    'sp_gmd': ['Golm Metabolome Database (GMD), Max Planck Institute of Molecular Plant Physiology'],
    'sp_hmdb': ['Human Metabolome Database (HMDB)', 'Human Metabolome Database'],
    'sp_wcmc': ['West Coast Metabolomics Center-UC Davis'],
    'sp_mwb': ['MetabolomicsWorkbench', 'Metabolomics Workbench'],
}
name2col = {n: c for c, ns in SRC.items() for n in ns}
lf = pl.scan_csv('data/external/pubchem_sidmap/SID-Map.gz', separator='\t', has_header=False, quote_char=None,
                 new_columns=['sid', 'src', 'reg', 'cid'], schema_overrides={'sid': pl.Int64, 'src': pl.Utf8, 'reg': pl.Utf8, 'cid': pl.Int64},
                 truncate_ragged_lines=True)
d = (lf.filter(pl.col('src').is_in(list(name2col)) & pl.col('cid').is_not_null())
     .with_columns(pl.col('src').replace_strict(name2col, default=None).alias('col'))
     .group_by(['cid', 'col']).agg(pl.len().alias('n')).collect(engine='streaming'))
print('spectral-source SID rows (cid, source) groups:', d.height, f'{time.time()-t0:.0f}s', flush=True)
w = d.pivot(on='col', index='cid', values='n').fill_null(0)
for c in SRC:
    if c not in w.columns:
        w = w.with_columns(pl.lit(0).alias(c))
cols = list(SRC)
par = pl.read_parquet('work/pc_parent.parquet')
w = w.join(par, on='cid', how='left').with_columns(pl.coalesce(['parent', 'cid']).alias('tgt')).drop(['cid', 'parent'])
w = w.group_by('tgt').agg([pl.col(c).sum() for c in cols]).rename({'tgt': 'cid'})
ik = pl.read_parquet('work/pc_ikmap2.parquet')
agg = ik.join(w, on='cid', how='inner').group_by('ik14').agg([pl.col(c).sum() for c in cols])
agg.write_parquet('work/pc_specsrc_ik14.parquet')
print('IK14 with any spectral-source record:', agg.height, f'{time.time()-t0:.0f}s')
print(agg.select([(pl.col(c) > 0).sum().alias(c) for c in cols]))
