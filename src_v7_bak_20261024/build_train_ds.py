"""Build compact arrays for training spectrum encoders.
Per spectrum: struct row (into train_struct_rep), adduct id, polarity, instrument class, CE features,
precursor m/z (electron-corrected), lib id, split; peaks are referenced via spec_off/spec_mz/spec_int."""
import sys; sys.path.insert(0, 'src')
import numpy as np, pandas as pd, re
from chem_utils import ADDUCTS

ADDUCT_LIST = [a for a in ADDUCTS if not a.startswith('[2M')]
INSTR = ['timsTOF', 'orbitrap', 'qtof', 'trap', 'qqq', 'other']

def instr_class(s):
    if not isinstance(s, str):
        return 'other'
    t = s.lower()
    if 'tims' in t: return 'timsTOF'
    if any(k in t for k in ['orbitrap', 'qft', 'itft', 'q exactive', 'hcd', 'hybrid ft', 'fusion', 'lumos', 'exploris', 'astral']): return 'orbitrap'
    if 'tof' in t: return 'qtof'
    if 'trap' in t or 'lit' in t or re.search(r'\bit\b', t) or '-it' in t or 'qit' in t: return 'trap'
    if 'qq' in t: return 'qqq'
    return 'other'

meta = pd.read_parquet('work/train_meta2.parquet')
rep = pd.read_parquet('work/train_struct_rep.parquet')
splits = pd.read_parquet('work/splits.parquet')
ce = pd.read_parquet('data/comp/train.parquet', columns=['collision_energy_ev'])
row_of = pd.Series(np.arange(len(rep)), index=rep.ik14_metric)
meta['struct_row'] = meta.ik14_metric.map(row_of).astype(np.int64)
meta['split'] = meta.ik14_metric.map(splits.split).fillna('T')
meta['instr'] = meta.instrument_type.map(instr_class)
print(meta.groupby('ingest_lib').instr.value_counts().unstack(fill_value=0))
keep = meta.adduct.isin(ADDUCT_LIST) & (meta.n_peaks_clean >= 3) & meta.neutral_mass_obs.notna()
# drop spectra with grossly wrong precursor (label noise): |err|>20 ppm
keep &= meta.err_ppm_corr.abs() < 20
print('kept spectra', keep.sum(), 'of', len(meta))
d = meta[keep]
cev = ce.collision_energy_ev.values[d.index.values]
ce_min = np.array([np.nan if (x is None or len(x) == 0) else float(np.min(x)) for x in cev], dtype=np.float32)
ce_max = np.array([np.nan if (x is None or len(x) == 0) else float(np.max(x)) for x in cev], dtype=np.float32)
ce_n = np.array([0 if (x is None) else len(x) for x in cev], dtype=np.int8)
out = pd.DataFrame({
    'spec_idx': d.spec_idx.values.astype(np.int64), 'struct_row': d.struct_row.values,
    'adduct_id': d.adduct.map({a: i for i, a in enumerate(ADDUCT_LIST)}).values.astype(np.int8),
    'pos': (d.ionization_mode == 'positive').values, 'instr_id': d.instr.map({k: i for i, k in enumerate(INSTR)}).values.astype(np.int8),
    'ce_min': ce_min, 'ce_max': ce_max, 'ce_n': ce_n, 'prec_mz': d.prec_mz.values, 'neutral_mass': d.neutral_mass_obs.values,
    'lib': d.ingest_lib.values, 'split': d.split.values, 'ik14': d.ik14_metric.values})
out.to_parquet('work/train_ds.parquet')
print(out.split.value_counts()); print(out.instr_id.value_counts()); print(out.adduct_id.value_counts())
import json; json.dump({'ADDUCT_LIST': ADDUCT_LIST, 'INSTR': INSTR}, open('work/vocab.json', 'w'))
