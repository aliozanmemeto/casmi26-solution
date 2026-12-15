import pandas as pd, numpy as np
coc = pd.read_csv('data/external/coconut/coconut_csv-10-2026.csv', usecols=['identifier', 'canonical_smiles', 'standard_inchi_key', 'molecular_formula', 'exact_molecular_weight', 'np_likeness', 'organisms', 'collections', 'annotation_level'], low_memory=False)
coc['ik14'] = coc.standard_inchi_key.str[:14]
cset = set(coc.ik14)
print('coconut rows', len(coc), 'unique ik14', len(cset))
meta = pd.read_parquet('work/train_meta2.parquet', columns=['ingest_lib', 'inchikey14', 'ik14_metric'])
s = meta.drop_duplicates(['ingest_lib', 'inchikey14'])
s['in_coc'] = s.inchikey14.isin(cset)
print(s.groupby('ingest_lib').in_coc.agg(['mean', 'sum', 'size']))
allstruct = meta.drop_duplicates('inchikey14')
print('all train structs in coconut:', allstruct.inchikey14.isin(cset).mean(), allstruct.inchikey14.isin(cset).sum())
# structures only in enveda-180
libs = meta.groupby('inchikey14').ingest_lib.agg(lambda x: frozenset(x))
only_e180 = libs[libs.map(lambda x: x == frozenset({'enveda-180'}))]
print('structures only in enveda-180:', len(only_e180), ' of which in coconut:', only_e180.index.isin(cset).sum())
nonenv = libs[libs.map(lambda x: 'enveda-180' not in x)]
print('structures not in enveda-180:', len(nonenv), ' in coconut:', nonenv.index.isin(cset).sum())
