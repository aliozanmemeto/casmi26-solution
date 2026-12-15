"""class3N — a second class-3 evaluation metric (2026-10-26, idea panel item 1). class3R_w reweights CV class-3 tasks without a library
parent (lib1 False) only by database-edit reach (db1, to 0.50). Novel-like natural products (COCONUT structures absent from PubChem and
the library; work/class3_reach_n1000.parquet, organic filter) also differ in regioisomer reach: iso1 = some regio.group_moves product of
the structure is in its same-mass structdb2 window (CV no-lib 0.54 vs novel-like 0.22 on 120 + 120). class3N reweights the CV class3R
tasks to the novel-like distribution over (db1, iso1) cells (cells merged until each has >= 50 CV tasks); never used as a training
weight. Library two-edit reach (lib2, the panel's third axis) is NOT included in this version (cost) - stated before any result.
Outputs: per-version gen-only class3N and class3R_w (as genonly_c3.py: truth's reciprocal rank among the generated rows, NP splits,
lockbox excluded) with structure-bootstrap CIs, and the v10hgen predictions P_N = 0.024 * N(v10) / N(v5), P_A = 0.024 * R(v10) / R(v5)
(0.024 = the v5gen leaderboard score).
Usage: python class3n.py [--workers 3] [--out work/class3n_cells.parquet]"""
import sys, os, time, argparse, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.chdir('/home/chi-pc/casmi')
import numpy as np, pandas as pd
from multiprocessing import get_context
p = argparse.ArgumentParser(); p.add_argument('--workers', type=int, default=3); p.add_argument('--out', default='work/class3n_cells.parquet')
p.add_argument('--novel_out', default='work/class3n_novel.parquet')
p.add_argument('scores', nargs='*', help='name=path stage-B score files to evaluate (default: v5 and v10); the cell tables are cached')
a = p.parse_args()


def ok(s):
    from rdkit import Chem
    m = Chem.MolFromSmiles(s)
    if m is None or len(Chem.GetMolFrags(m)) > 1:
        return False
    el = {x.GetSymbol() for x in m.GetAtoms()}
    return el <= {'C', 'H', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I'} and 'C' in el and all(x.GetFormalCharge() == 0 for x in m.GetAtoms()) and m.GetNumHeavyAtoms() >= 8


_DB = None


def iso1(smi):
    """True if a one-group-move regioisomer of smi (regio.group_moves, max 400) is in smi's same-mass structdb2 window (10 ppm)."""
    global _DB
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')
    from regio import group_moves
    if _DB is None:
        from structdb import StructDB
        _DB = StructDB('work/structdb2')
    try:
        m = Chem.MolFromSmiles(smi); me = Chem.MolToInchiKey(m)[:14]; M = rdMolDescriptors.CalcExactMolWt(m)
        lo, hi = _DB.window(M, 10.0)
        win = set(x.decode() if isinstance(x, (bytes, np.bytes_)) else str(x) for x in np.asarray(_DB.ik14[lo:hi]))
        ks = set()
        for pr in group_moves(smi, max_out=400):
            mp = Chem.MolFromSmiles(pr)
            if mp is not None:
                ks.add(Chem.MolToInchiKey(mp)[:14])
        ks.discard(me)
        return bool(ks & win)
    except Exception:
        return None


def ik14(s):
    from rdkit import Chem
    m = Chem.MolFromSmiles(s)
    return Chem.MolToInchiKey(m)[:14] if m is not None else None


if __name__ == '__main__':
    rs = pd.read_parquet('work/class3_reach_struct.parquet').set_index('struct')
    cvt = pd.read_parquet('work/class3_reach_cvtruths_all.parquet', columns=['db_idx', 'smiles'])
    cvt['struct'] = cvt.smiles.map(ik14)
    cvt = cvt.dropna(subset=['struct']).drop_duplicates('struct')
    cvt = cvt[cvt.struct.isin(rs.index[~rs.lib1])]
    nl = pd.read_parquet('work/class3_reach_n1000.parquet', columns=['smiles', 'lib1', 'db1'])
    nl = nl[nl.smiles.map(ok) & ~nl.lib1].reset_index(drop=True)
    print(f'CV no-lib structures {len(cvt)} | novel-like organic (no library parent) {len(nl)}', flush=True)
    t0 = time.time()
    if os.path.exists(a.out) and os.path.exists(a.novel_out):   # cached cells (iso1 is deterministic)
        cvt = cvt.merge(pd.read_parquet(a.out)[['struct', 'iso1']], on='struct', how='left')
        nl = nl.merge(pd.read_parquet(a.novel_out)[['smiles', 'iso1']], on='smiles', how='left')
        print('iso1 from the caches', a.out, a.novel_out, flush=True)
    else:
        with get_context('fork').Pool(a.workers) as pool:
            cvt['iso1'] = pool.map(iso1, cvt.smiles.tolist(), chunksize=8)
            nl['iso1'] = pool.map(iso1, nl.smiles.tolist(), chunksize=8)
        print(f'iso1 computed in {time.time() - t0:.0f}s; failures CV {int(cvt.iso1.isna().sum())}, novel-like {int(nl.iso1.isna().sum())}', flush=True)
    cvt = cvt.dropna(subset=['iso1']); nl = nl.dropna(subset=['iso1'])
    cvt['db1'] = cvt.struct.map(rs.db1).astype(bool); cvt['iso1'] = cvt.iso1.astype(bool); nl['iso1'] = nl.iso1.astype(bool)
    print('iso1 rate: CV no-lib', round(cvt.iso1.mean(), 3), '| novel-like', round(nl.iso1.mean(), 3), '| db1: CV', round(cvt.db1.mean(), 3),
          '| novel-like', round(nl.db1.mean(), 3), flush=True)
    cvt[['struct', 'db1', 'iso1']].to_parquet(a.out); nl[['smiles', 'db1', 'iso1']].to_parquet(a.novel_out)

    def lock(s):
        return int(hashlib.md5(f'lockbox:{s}'.encode()).hexdigest()[:8], 16) % 5 == 0

    cell_cv = cvt.set_index('struct')
    p_nl = nl.groupby(['db1', 'iso1']).size() / len(nl)
    rows = []; BOOT = {}
    specs = [x.split('=') for x in a.scores] or [('v5', 'work/cvB2_v5_scores.parquet'), ('v10', 'work/cvB2_v10_scores.parquet')]
    for name, f in specs:
        d = pd.read_parquet(f, columns=['qkey', 'qid', 'cond', 'split', 'label', 'is_gen', 'scoreB'])
        d = d[(d['cond'] == 'C3') & d.split.isin(['H_np', 'H_coc', 'R_nl'])]
        d['struct'] = d.qid.str.rsplit('_', n=1).str[0]
        d = d[~d.struct.map(lock) & d.struct.isin(cell_cv.index)]
        g = d[d.is_gen.fillna(0) == 1].sort_values(['qkey', 'scoreB'], ascending=[True, False])
        g['rk'] = g.groupby('qkey').cumcount() + 1
        t = g[g.label].groupby('qkey').rk.min()
        q = d.drop_duplicates('qkey')[['qkey', 'struct']].set_index('qkey')
        q['rr'] = (1.0 / t.reindex(q.index)).where(t.reindex(q.index) <= 25, 0.0).fillna(0.0)
        q['db1'] = q.struct.map(cell_cv.db1).values; q['iso1'] = q.struct.map(cell_cv.iso1).values
        # cells with >= 50 CV tasks; otherwise merge iso1 within the db1 level
        cnt = q.groupby(['db1', 'iso1']).size()
        if (cnt < 50).any():
            ck_q = q.db1.astype(str).values; ck_n = nl.db1.astype(str).values
        else:
            ck_q = (q.db1.astype(str) + '|' + q.iso1.astype(str)).values; ck_n = (nl.db1.astype(str) + '|' + nl.iso1.astype(str)).values
        pn = pd.Series(ck_n).value_counts(normalize=True); pc = pd.Series(ck_q).value_counts(normalize=True)
        wN = np.array([pn.get(k, 0.0) / pc[k] for k in ck_q])
        sh = q.db1.mean(); wR = np.where(q.db1.values, 0.5 / max(sh, 1e-9), 0.5 / max(1 - sh, 1e-9))   # class3R_w (genonly_c3.py)
        rr = q.rr.values; st = q.struct.values; us = np.unique(st); idx = {s_: np.flatnonzero(st == s_) for s_ in us}
        rng = np.random.default_rng(0); bN, bR = [], []
        for _ in range(1000):
            pick = np.concatenate([idx[s_] for s_ in rng.choice(us, len(us))])
            bN.append(np.average(rr[pick], weights=wN[pick])); bR.append(np.average(rr[pick], weights=wR[pick]))
        BOOT[name] = (np.array(bN), np.array(bR))
        rows.append(dict(version=name, n=len(q), cells=' '.join(f'{k}:{v}' for k, v in pd.Series(ck_q).value_counts().items()),
                         w_novel=' '.join(f'{k}:{v:.3f}' for k, v in pn.items()), class3N=float(np.average(rr, weights=wN)),
                         class3N_lo=np.quantile(bN, .025), class3N_hi=np.quantile(bN, .975), class3R_w=float(np.average(rr, weights=wR)),
                         class3R_lo=np.quantile(bR, .025), class3R_hi=np.quantile(bR, .975), plain=float(rr.mean())))
    T = pd.DataFrame(rows).set_index('version')
    print(T.round(4).to_string(), flush=True)
    if not ('v5' in T.index and 'v10' in T.index):
        sys.exit(0)
    PN = 0.024 * T.loc['v10', 'class3N'] / T.loc['v5', 'class3N']; PA = 0.024 * T.loc['v10', 'class3R_w'] / T.loc['v5', 'class3R_w']
    rN = 0.024 * BOOT['v10'][0] / BOOT['v5'][0]; rR = 0.024 * BOOT['v10'][1] / BOOT['v5'][1]   # independent bootstraps of the two versions
    print(f'v10hgen prediction: P_N = {PN:.4f} [{np.quantile(rN, .025):.4f}, {np.quantile(rN, .975):.4f}] (class3N) | P_A = {PA:.4f} '
          f'[{np.quantile(rR, .025):.4f}, {np.quantile(rR, .975):.4f}] (class3R_w) | |P_N - P_A| = {abs(PN - PA):.4f}', flush=True)
