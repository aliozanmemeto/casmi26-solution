"""Export isomer panels for holdout queries: query spectra (positive [M+H]+ only, or all) + candidates (truth + eval-only isomers)."""
import sys; sys.path.insert(0, 'src')
import numpy as np, pandas as pd, json, pickle
from fingerprints import fp_from_smiles
vocab = json.load(open('work/vocab.json')); AL = vocab['ADDUCT_LIST']
ds = pd.read_parquet('work/train_ds.parquet', columns=['spec_idx', 'struct_row', 'adduct_id', 'lib', 'prec_mz', 'ce_min', 'ce_max', 'ce_n'])
ce_all = pd.read_parquet('data/comp/train.parquet', columns=['collision_energy_ev']).collision_energy_ev.values
qh = pd.read_parquet('work/queries_H.parquet')
rep = pd.read_parquet('work/train_struct_rep.parquet')
hn = pd.read_parquet('work/hn2_smiles.parquet')
hn = hn[hn.is_eval]
hn_by_f = hn.groupby('formula').smiles.apply(list)
fpk = np.load('work/train_struct_fp_packed.npy')
MZ = np.load('work/spec_mz.npy'); IT = np.load('work/spec_int.npy'); OFF = np.load('work/spec_off.npy')
add_filter = sys.argv[1] if len(sys.argv) > 1 else 'MH'
panels = []
for split in ['H_e180', 'H_np', 'H_coc']:
    q = qh[(qh.split == split) & (qh.draw == 0)]
    n = 0
    for _, r in q.sample(frac=1, random_state=0).iterrows():
        rows = [x for x in r.rows if (AL[ds.adduct_id.values[x]] == '[M+H]+' or add_filter == 'all')]
        if not rows: continue
        srow = ds.struct_row.values[rows[0]]
        f = rep.molecular_formula.values[srow]; true_smi = rep.normalized_smiles.values[srow]
        iso = [s for s in hn_by_f.get(f, []) if fp_from_smiles(s) is not None and not np.array_equal(np.packbits(fp_from_smiles(s)), fpk[srow])][:63]
        if len(iso) < 10: continue
        specs = []
        for x in rows:
            i = ds.spec_idx.values[x]; a, b = OFF[i], OFF[i + 1]
            ce = ce_all[i]; ce = list(ce) if ce is not None and len(ce) else [30.0]
            specs.append(dict(mz=MZ[a:b].tolist(), it=IT[a:b].tolist(), adduct=AL[ds.adduct_id.values[x]], ce=ce, prec=float(ds.prec_mz.values[x])))
        panels.append(dict(split=split, qid=r.qid, cands=[true_smi] + iso, specs=specs))
        n += 1
        if n >= 120: break
pickle.dump(panels, open(f'work/panels_{add_filter}.pkl', 'wb'))
print(len(panels), pd.Series([p['split'] for p in panels]).value_counts().to_dict())
