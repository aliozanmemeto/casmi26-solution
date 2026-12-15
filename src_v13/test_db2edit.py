"""Two-step database edits, spectrum-free coverage benchmark (2026-10-26, v13 candidate). For CV truths that are reachable in two edits
but not one (class3_reach_two_edit_cv.parquet: db2 & ~db1), and a control sample of one-edit-reachable truths: database parents are
searched in the windows at M - (d1 + d2) for every signed edit pair (opposite-sign pairs of the same edit and |d1 + d2| < 0.5 Da
skipped), ranked by MACCS Tanimoto to the references (stage-A top-5 of the truth-removed list + top-10 hybrid analogs, as
genpool.db_edit_parents), the best PER_PAIR per window kept, re-scored by Morgan, top N parents; products = transforms.transform_products2
(two-edit chains landing on M). Reports: truth produced, products per task, seconds per task.
Usage: python test_db2edit.py [--n 40] [--npar 30] [--per_pair 10]"""
import sys, os, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.chdir('/home/chi-pc/casmi')
import numpy as np, pandas as pd
p = argparse.ArgumentParser()
p.add_argument('--n', type=int, default=40); p.add_argument('--npar', type=int, default=30); p.add_argument('--per_pair', type=int, default=10)
p.add_argument('--max_mid', type=int, default=30)
a = p.parse_args()
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog('rdApp.*')
from structdb import StructDB
import featurize as FZ
from featurize import R
R['DB'] = StructDB('work/structdb2')
import genpool as GP
import transforms as TF
from fingerprints import maccs_bits, _morgan, mol_from_smiles
from train_ranker_utils import _split_map
qm = _split_map()
PC = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)
reach = pd.read_parquet('work/class3_reach_two_edit_cv.parquet')
d = pd.concat([pd.read_parquet(f'work/feat8_v9p_{t}.parquet', columns=['qid', 'cond', 'db_idx', 'label', 'smiles']) for t in ['H_C2', 'R_c2']])
d = d[d.qid.map(qm).isin(['H_np', 'H_coc', 'R_nl'])]
d = d.merge(pd.read_parquet('work/oofA_v9p_an2.parquet'), on=['qid', 'cond', 'db_idx'])
lists = pd.read_parquet('work/analog2_lists_v9.parquet').set_index(['qid', 'cond'])
rep = GP.rep_smiles()
tl = d[d.label].drop_duplicates('qid')[['qid', 'db_idx', 'smiles']].merge(reach[['db_idx', 'db1', 'db2', 'lib1']], on='db_idx')
two = tl[tl.db2 & ~tl.db1]; one = tl[tl.db1 & ~tl.lib1]
rng = np.random.default_rng(0)
sample = pd.concat([two.iloc[rng.permutation(len(two))[:a.n]].assign(grp='two-edit only'),
                    one.iloc[rng.permutation(len(one))[:a.n // 2]].assign(grp='one-edit (control)')])
print('two-edit-only truths available', len(two), '| sample', (sample.grp == 'two-edit only').sum(), '+ control', (sample.grp != 'two-edit only').sum(), flush=True)
edits = [(n, s, s * dm) for n, dm in TF.DELTA.items() for s in (1, -1)] + [('H2', 1, TF.DELTA_H2), ('H2', -1, -TF.DELTA_H2)]
pairs = {}
for i in range(len(edits)):
    for j in range(i, len(edits)):
        (n1, s1, d1), (n2, s2, d2) = edits[i], edits[j]
        if n1 == n2 and s1 != s2:
            continue
        dm = d1 + d2
        if abs(dm) < 0.5:
            continue
        pairs.setdefault(round(dm, 4), (n1, s1, n2, s2))
print('distinct pair masses', len(pairs), flush=True)


def db2_parents(M, refs):
    DB = R['DB']
    rm = [m for m in (mol_from_smiles(x) for x in refs) if m is not None]
    rmac = np.stack([np.packbits(maccs_bits(m)) for m in rm]); nr = PC[rmac].sum(1)
    rmor = np.stack([_morgan.GetFingerprintAsNumPy(m).astype(bool) for m in rm])
    picked = {}
    for dm in pairs:
        lo, hi = DB.window(M - dm, 10.0)
        if hi <= lo:
            continue
        mac = np.asarray(DB.maccs[lo:hi])
        inter = PC[mac[:, None, :] & rmac[None, :, :]].sum(2); uni = PC[mac].sum(1)[:, None] + nr[None, :] - inter
        sim = (inter / np.maximum(uni, 1)).max(1)
        for t in np.argsort(-sim, kind='stable')[:a.per_pair]:
            j = lo + int(t)
            if sim[t] > picked.get(j, -1):
                picked[j] = float(sim[t])
    rows = np.array(sorted(picked), np.int64)
    out = []
    for j, smi in zip(rows, DB.smiles(rows)):
        m = mol_from_smiles(smi)
        if m is None:
            continue
        fp = _morgan.GetFingerprintAsNumPy(m).astype(bool)
        out.append((float(((fp[None, :] & rmor).sum(1) / np.maximum((fp[None, :] | rmor).sum(1), 1)).max()), smi))
    out.sort(key=lambda x: -x[0])
    return [s for _, s in out[:a.npar]], len(picked)


res = []
for qid, tsmi, grp in zip(sample.qid, sample.smiles, sample.grp):
    t0 = time.time()
    g = d[(d.qid == qid) & ~d.label].sort_values('stageA', ascending=False)
    refs = g.smiles.head(5).tolist()
    if (qid, 'C2') in lists.index:
        refs += [rep[sr] for sr in lists.loc[(qid, 'C2'), 'analog_struct_rows'][:10]]
    m = Chem.MolFromSmiles(tsmi); M = rdMolDescriptors.CalcExactMolWt(m); tk = Chem.MolToInchiKey(m)[:14]
    par, n_pick = db2_parents(M, refs)
    t1 = time.time()
    found = False; n_prod = 0
    for ps in par:
        prods = TF.transform_products2(ps, M, max_mid=a.max_mid)
        n_prod += len(prods)
        for v, e in prods:
            mv = Chem.MolFromSmiles(v)
            if mv is not None and Chem.MolToInchiKey(mv)[:14] == tk:
                found = True; break
        if found:
            break
    res.append(dict(grp=grp, found=found, n_prod=n_prod, n_pick=n_pick, s_par=t1 - t0, s_all=time.time() - t0))
    print(grp, 'found', found, 'parents scanned', n_pick, 'products', n_prod, f'{time.time() - t0:.1f}s', flush=True)
R_ = pd.DataFrame(res)
print(R_.groupby('grp').agg(n=('found', 'size'), produced=('found', 'mean'), products=('n_prod', 'median'), s_parents=('s_par', 'median'),
                            s_total=('s_all', 'median')).round(3).to_string())
