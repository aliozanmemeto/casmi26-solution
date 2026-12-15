"""Metric-identity labels for feature tables.
Candidates that share the truth's formula are canonicalized with the competition metric (canon_ik14) and labelled positive iff
they equal the truth's metric IK14 (the qid prefix); tautomer copies of the truth (different standard IK14) thereby become
positives, as the metric counts them. Class-2 queries (cond C2) whose truth has a tautomer copy in the library are dropped:
the standard-IK14 exclusion used when the table was built left that copy's spectra in the library.
Usage: python fix_labels.py work/feat2_H_C2.parquet [...]   (original kept as <name>_orig.parquet; re-runs are no-ops)"""
import sys, os, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from multiprocessing import Pool
from metric import canon_ik14

W = 'work'
FV = {f: i for i, f in enumerate(open(os.environ.get('CASMI_STRUCTDB', f'{W}/structdb') + '/formula_vocab.txt').read().split('\n'))}
rep = pd.read_parquet(f'{W}/train_struct_rep.parquet', columns=['ik14_metric', 'molecular_formula'])
TFID = {k: FV.get(f, -1) for k, f in zip(rep.ik14_metric, rep.molecular_formula)}
ds = pd.read_parquet(f'{W}/train_ds.parquet', columns=['spec_idx', 'ik14'])
std = pd.read_parquet(f'{W}/train_meta2.parquet', columns=['inchikey14']).inchikey14.values[ds.spec_idx.values]
n_std = pd.Series(std).groupby(ds.ik14.values).nunique()
LEAKY = set(n_std.index[n_std.values > 1])


def fix(path):
    d = pd.read_parquet(path)
    if 'label_std' in d:
        print(path, 'already fixed'); return
    tm = d.qid.str.rsplit('_', n=1).str[0]
    need = d.formula_id.values == tm.map(TFID).fillna(-2).values
    smi = pd.unique(d.smiles.values[need])
    with Pool(12) as p:
        key = dict(zip(smi, p.map(canon_ik14, smi, chunksize=64)))
    lm = np.zeros(len(d), bool)
    lm[need] = np.array([key[s] for s in d.smiles.values[need]], dtype=object) == tm.values[need]
    d['label_std'] = d.label.values
    d['label'] = lm
    q_std = d.groupby('qid').label_std.any(); q_m = d.groupby('qid').label.any()
    n_pos = d.groupby('qid').label.sum()
    print(path, 'queries', len(q_std), '| truth found std', round(q_std.mean(), 4), 'metric', round(q_m.mean(), 4),
          '| std-true but metric-false rows', int((d.label_std & ~d.label).sum()), '| queries with >1 positive', int((n_pos > 1).sum()))
    if 'cond' in d and (d['cond'] == 'C2').any():
        bad = d['cond'].eq('C2') & tm.isin(LEAKY)
        print('   dropping', d.qid[bad].nunique(), 'C2 queries whose truth has a library tautomer copy')
        d = d[~bad]
    shutil.copy(path, path.replace('.parquet', '_orig.parquet'))
    d.to_parquet(path)


if __name__ == '__main__':
    for f in sys.argv[1:]:
        fix(f)
