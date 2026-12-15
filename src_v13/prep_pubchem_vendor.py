"""PubChem substance records from compound VENDORS, per IK14 (2026-10-28; research-workflow completeness item 3: a "physically available
sample" prior for class 2 — a molecule Enveda measured had to exist as a sample). Same SID-Map parsing, salt->parent propagation and
IK14 aggregation as src_v10/prep_pubchem_specsrc.py. Source: PubChem Substance/Extras/SID-Map.gz (SID, source name, registry id,
standardized CID) of 2026-10-25. Columns (number of SID records per group):
  v_np  natural-product / phytochemical suppliers and depositories (ChemFaces, BioCrick, Biopurify, Herbest, Shanghai Tauto, Chengdu Artis,
        RIKEN NPDepo, UIC CENAPT)
  v_bio bioactive-compound libraries with large NP sections (TargetMol, MedChemExpress, Selleck, AbMole, ApexBio, Cayman, BOC Sciences,
        InvivoChem, Biorbyt, Tocris, Axon Medchem)
  v_scr screening-library vendors (Specs, InterBioScreen, MolPort, Ambinter, Enamine, Vitas-M, ChemBridge, Life Chemicals, Otava, Mcule,
        Key Organics/BIONET, Aurora)
  v_rea reagent suppliers (Sigma-Aldrich, TCI, Acros, Alfa Aesar, Alfa Chemistry, Biosynth Carbosynth)
Writes work/pc_vendor_ik14.parquet (ik14 + counts)."""
import polars as pl, time
t0 = time.time()
SRC = {
    'v_np': ['ChemFaces', 'BioCrick', 'Biopurify Phytochemicals', 'Chengdu Biopurify Phytochemicals Ltd.', 'Herbest Bio-Tech',
             'Shanghai Tauto Biotech Co., Ltd', 'Chengdu Artis Biotech Co. Ltd.', 'RIKEN Natural Products Depository (RIKEN NPDepo)',
             'Center for Natural Product Technologies at UIC (CENAPT)'],
    'v_bio': ['TargetMol', 'TargetMol (Target Molecule Corp.)', 'MedChemexpress MCE', 'Selleckchem', 'Selleck Chemicals', 'A Selleckchem',
              'A SelleckChem', 'ASelleck Chemicals', 'AbMole Bioscience', 'ApexBio Technology', 'Cayman Chemical', 'Boc Sciences',
              'BOC Sciences', 'InvivoChem', 'Biorbyt', 'Tocris Bioscience', 'Axon Medchem'],
    'v_scr': ['Specs', 'INTERBIOSCREEN', 'Molport', 'MolPort', 'Ambinter', 'Enamine', 'Vitas-M Laboratory', 'ChemBridge', 'Life Chemicals',
              'OtavaChemicals', 'Mcule', 'Key Organics/BIONET', 'Aurora Fine Chemicals LLC'],
    'v_rea': ['Sigma-Aldrich', 'TCI (Tokyo Chemical Industry)', 'Acros Organics', 'Alfa Aesar', 'Alfa Chemistry', 'Biosynth Carbosynth'],
}
name2col = {n: c for c, ns in SRC.items() for n in ns}
lf = pl.scan_csv('data/external/pubchem_sidmap/SID-Map.gz', separator='\t', has_header=False, quote_char=None,
                 new_columns=['sid', 'src', 'reg', 'cid'], schema_overrides={'sid': pl.Int64, 'src': pl.Utf8, 'reg': pl.Utf8, 'cid': pl.Int64},
                 truncate_ragged_lines=True)
seen = (lf.filter(pl.col('src').is_in(list(name2col))).group_by('src').agg(pl.len().alias('n')).collect(engine='streaming'))
print('records per matched source name:'); print(seen.sort('n', descending=True)); print(f'{time.time()-t0:.0f}s', flush=True)
miss = sorted(set(name2col) - set(seen['src'].to_list()))
print('source names with no record (other spellings in SID-Map?):', miss, flush=True)
d = (lf.filter(pl.col('src').is_in(list(name2col)) & pl.col('cid').is_not_null())
     .with_columns(pl.col('src').replace_strict(name2col, default=None).alias('col'))
     .group_by(['cid', 'col']).agg(pl.len().alias('n')).collect(engine='streaming'))
print('vendor SID rows (cid, group) groups:', d.height, f'{time.time()-t0:.0f}s', flush=True)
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
agg.write_parquet('work/pc_vendor_ik14.parquet')
print('IK14 with any vendor record:', agg.height, f'{time.time()-t0:.0f}s')
print(agg.select([(pl.col(c) > 0).sum().alias(c) for c in cols]))
