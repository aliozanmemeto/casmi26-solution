"""Class-3 reach benchmark (review plan #15, step 1; spectrum-free). Novel-like structures = COCONUT structures absent from PubChem and
from the training library (structdb2 flags), mass 150-1200 Da. For each, every single edit of the generator vocabulary
(transforms: substituent add/remove, +-H2, special edits) is applied; a neighbour that exists in the structure database is a possible
edit PARENT (the inverse edit maps it back onto the novel structure). Reach flags per structure:
  lib1   a neighbour is a training-library structure      (today's edit parents are library analogs)
  pc1    a neighbour is in PubChem                        (database parents, gen_src 3)
  db1    a neighbour is anywhere in structdb2 (PubChem, COCONUT, other sources), the structure itself excluded
  strict the same with the generator run forward from the neighbour reproducing the structure (canon IK14), reported for db1
Usage: python class3_reach.py --n 500 --out work/class3_reach.parquet [--workers 8]"""
import sys, os, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from multiprocessing import get_context

p = argparse.ArgumentParser()
p.add_argument('--n', type=int, default=500)
p.add_argument('--out', required=True)
p.add_argument('--workers', type=int, default=8)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--two_edit', action='store_true', help='also db2: a database structure two edits away (no one-edit neighbour needed)')
p.add_argument('--cv_truths', action='store_true', help='measure the CV class-2/3 truths (NP splits, C2 queries) instead of novel-like COCONUT structures')
a = p.parse_args()
from structdb import StructDB
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
import transforms as TF
RDLogger.DisableLog('rdApp.*')
DB = StructDB('work/structdb2')
PPM = 10.0


def ik14(smi):
    m = Chem.MolFromSmiles(smi)
    return Chem.MolToInchiKey(m)[:14] if m is not None else None


def neighbours(smi):
    """All single-edit products of smi (any mass): (product smiles, edit name)."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return []
    H = [x.GetTotalNumHs() for x in mol.GetAtoms()]
    out = []
    for name in TF.GROUPS:
        for sign in (1, -1):
            out += [(s, ('+' if sign > 0 else '-') + name) for s in TF._apply_edit(mol, name, sign, H)]
    for sign in (1, -1):
        out += [(s, ('+' if sign > 0 else '-') + 'H2') for s in TF._apply_edit(mol, 'H2', sign, H)]
    for name, (dm, fn) in TF.SPECIAL.items():
        for sign in (1, -1):
            seen = {Chem.MolToSmiles(mol)}; res = []
            try:
                fn(mol, sign, seen, res, H)
            except Exception:
                continue
            out += [(s, ('+' if sign > 0 else '-') + name) for s in res]
    return out


def lookup(smi):
    """structdb2 rows with this structure (same IK14 within the mass window): (in_tr, in_pc, in_coc) flags or None."""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    k = Chem.MolToInchiKey(m)[:14].encode()
    M = rdMolDescriptors.CalcExactMolWt(m)
    lo, hi = DB.window(M, PPM)
    if hi <= lo:
        return None
    ks = np.asarray(DB.ik14[lo:hi])
    hit = np.flatnonzero(ks == k)
    if not len(hit):
        return None
    j = lo + hit
    return (bool((np.asarray(DB.f['in_tr'][j]) > 0).any()), bool((np.asarray(DB.f['in_pc'][j]) > 0).any()),
            bool((np.asarray(DB.f['in_coc'][j]) > 0).any()), int(j[0]))


def work(item):
    idx, smi = item
    t0 = time.time()
    me = ik14(smi)
    Mx = rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(smi))
    rec = dict(db_idx=idx, smiles=smi, n_nb=0, lib1=False, pc1=False, coc1=False, db1=False, strict=False, edits_db='')
    nbs = neighbours(smi)
    rec['n_nb'] = len(nbs)
    seen = set(); hits = []
    for v, e in nbs:
        kv = ik14(v)
        if kv is None or kv == me or kv in seen:
            continue
        seen.add(kv)
        r = lookup(v)
        if r is None:
            continue
        rec['lib1'] |= r[0]; rec['pc1'] |= r[1]; rec['coc1'] |= r[2]; rec['db1'] = True
        hits.append((v, e))
    rec['edits_db'] = ';'.join(sorted({e for _, e in hits}))
    if a.two_edit:   # db2: some product of a second edit (applied to any first-edit product, database or not) is a database structure
        rec['db2'] = rec['db1']
        if not rec['db1']:
            seen2 = set(seen) | {me}
            for v, e in nbs:
                for v2, e2 in neighbours(v):
                    k2 = ik14(v2)
                    if k2 is None or k2 in seen2:
                        continue
                    seen2.add(k2)
                    if lookup(v2) is not None:
                        rec['db2'] = True; break
                if rec['db2']:
                    break
    for v, e in hits[:20]:   # forward check: the generator applied to the parent reproduces the novel structure
        if any(ik14(pr) == me for pr, _ in TF.transform_products(v, Mx)):
            rec['strict'] = True
            break
    rec['sec'] = time.time() - t0
    return rec


def cv_truth_items():
    """(db_idx of the truth's database row, smiles) for the structures of NP-split C2 queries (one per structure)."""
    d = pd.read_parquet('work/feat8_v9_H_C2.parquet', columns=['qid', 'db_idx', 'label', 'smiles'])
    d = pd.concat([d, pd.read_parquet('work/feat8_v9_R_c2.parquet', columns=['qid', 'db_idx', 'label', 'smiles'])])
    d = d[d.label]
    from train_ranker_utils import _split_map
    qm = _split_map(); d = d[d.qid.map(qm).isin(['H_np', 'H_coc', 'R_nl'])]
    d['struct'] = d.qid.str.rsplit('_', n=1).str[0]
    d = d.drop_duplicates('struct')
    rng = np.random.default_rng(a.seed)
    d = d.iloc[rng.permutation(len(d))[:a.n]]
    return list(zip(d.db_idx.astype(int).tolist(), d.smiles.tolist()))


def main():
    if a.cv_truths:
        items = cv_truth_items()
        print('CV truths (NP C2 structures)', len(items), flush=True)
        with get_context('fork').Pool(a.workers) as pl:
            recs = pl.map(work, items, chunksize=4)
        R = pd.DataFrame(recs); R.to_parquet(a.out)
        print(f'structures {len(R)} | reach: library parent {R.lib1.mean():.3f} | PubChem {R.pc1.mean():.3f} | COCONUT {R.coc1.mean():.3f} | '
              f'any database parent {R.db1.mean():.3f} | strict {R.strict.mean():.3f}')
        return
    f = DB.f
    in_coc = np.asarray(f['in_coc']) > 0
    cand = np.flatnonzero(in_coc)
    keep = (np.asarray(f['in_pc'][cand]) <= 0) & (np.asarray(f['in_tr'][cand]) <= 0)
    mono = np.asarray(DB.mono[cand])
    keep &= (mono >= 150) & (mono <= 1200)
    pool = cand[keep]
    print('COCONUT structures', len(cand), '| absent from PubChem and the library, 150-1200 Da:', len(pool), flush=True)
    rng = np.random.default_rng(a.seed)
    pick = np.sort(rng.choice(pool, min(a.n, len(pool)), replace=False))
    smiles = DB.smiles(pick)
    items = list(zip(pick.tolist(), smiles))
    with get_context('fork').Pool(a.workers) as pl:
        recs = pl.map(work, items, chunksize=4)
    R = pd.DataFrame(recs)
    R.to_parquet(a.out)
    print(f'structures {len(R)} | mean neighbours {R.n_nb.mean():.0f} | reach: library parent {R.lib1.mean():.3f} | PubChem parent '
          f'{R.pc1.mean():.3f} | COCONUT parent {R.coc1.mean():.3f} | any database parent {R.db1.mean():.3f} | strict (generator '
          f'reproduces) {R.strict.mean():.3f} | {R.sec.sum():.0f} CPU-s')


if __name__ == '__main__':
    main()
