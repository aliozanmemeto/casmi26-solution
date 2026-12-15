"""Where do database-edit parents get lost? (2026-10-26) For the test_nlparents tasks (CV class-2/3 truths of the NP splits, random
--n, same seed): true parents = structure-database neighbours of the truth (one inverse edit, class3_reach.neighbours) whose forward
generation (transforms.transform_products at the truth mass) reproduces the truth. Funnel per task, as genpool.db_edit_parents works:
 reach   a true parent exists in structdb2
 maccs   a true parent is among the MACCS top-40 of its window (similarity to the references)
 top80   it is among the 80 best parents by simll (z Morgan + z encoder ll)            [loose]
 strict  same after removing parents with Morgan Tanimoto >= 0.7 to the truth          [strict]
plus the true parent's MACCS rank in its window, window size, and neutral-loss support of its edit (for "+group" edits).
Usage: python diag_dbparents.py [--n 300]"""
import sys, os, time, argparse, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.chdir('/home/chi-pc/casmi')
os.environ.setdefault('GEN_VERSION', '2'); os.environ['GEN_DBEDIT'] = '1'
import numpy as np, pandas as pd, torch, torch.nn.functional as F
p = argparse.ArgumentParser(); p.add_argument('--n', type=int, default=300); p.add_argument('--out', default='work/diag_dbparents.parquet')
a = p.parse_args()
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog('rdApp.*')
from structdb import StructDB
import featurize as FZ
from featurize import R
R['DB'] = StructDB('work/structdb2')
DB = R['DB']
import genpool as GP
import transforms as TF
import encoder_model as EM
from pipeline import prep_peaks, cand_fps
from fingerprints import maccs_bits, _morgan, mol_from_smiles
from train_ranker_utils import _split_map
V = json.load(open('work/vocab.json')); EM.INSTR_POLICY = 'avg12'
enc, _ = EM.load_encoder('work/enc_v6c/model.pt', len(V['ADDUCT_LIST']), len(V['INSTR']), 'cuda')
DS = pd.read_parquet('work/train_ds.parquet', columns=['spec_idx', 'adduct_id', 'pos', 'ce_min', 'ce_max', 'ce_n', 'prec_mz', 'instr_id'])
MZ = np.load('work/spec_mz.npy', mmap_mode='r'); IT = np.load('work/spec_int.npy', mmap_mode='r'); OFF = np.load('work/spec_off.npy', mmap_mode='r')
PN = np.load('work/cv_prec_noise.npy')
qrows = {}
for f in ['work/queries_H.parquet', 'work/queries_R.parquet']:
    qq = pd.read_parquet(f, columns=['qid', 'rows']); qrows.update({k: np.asarray(v) for k, v in zip(qq.qid, qq.rows)})


def specs(rows):
    out = []
    for r in rows:
        i = DS.spec_idx.values[r]; prec = DS.prec_mz.values[r] * (1 + PN[r] * 1e-6)
        mz, it = prep_peaks(np.asarray(MZ[OFF[i]:OFF[i + 1]]), np.asarray(IT[OFF[i]:OFF[i + 1]]), prec)
        out.append(dict(mz=mz, it=it, prec=prec, adduct_id=int(DS.adduct_id.values[r]), pos=int(DS.pos.values[r]), instr_id=int(DS.instr_id.values[r]),
                        ce_min=float(np.nan_to_num(DS.ce_min.values[r], nan=-1)), ce_max=float(np.nan_to_num(DS.ce_max.values[r], nan=-1)), ce_n=float(DS.ce_n.values[r])))
    return out


def ik14(smi):
    m = Chem.MolFromSmiles(smi)
    return Chem.MolToInchiKey(m)[:14] if m is not None else None


def neighbours(smi):
    """All single-edit products of smi (any mass): (product smiles, edit name) — as class3_reach.neighbours."""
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


def db_row(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    k = Chem.MolToInchiKey(m)[:14].encode(); M = rdMolDescriptors.CalcExactMolWt(m)
    lo, hi = DB.window(M, 10.0)
    if hi <= lo:
        return None
    hit = np.flatnonzero(np.asarray(DB.ik14[lo:hi]) == k)
    return int(lo + hit[0]) if len(hit) else None


qm = _split_map()
d = pd.concat([pd.read_parquet(f'work/feat8_v9p_{t}.parquet', columns=['qid', 'cond', 'db_idx', 'label', 'smiles']) for t in ['H_C2', 'R_c2']])
d = d[d.qid.map(qm).isin(['H_np', 'H_coc', 'R_nl'])]
d = d.merge(pd.read_parquet('work/oofA_v9p_an2.parquet'), on=['qid', 'cond', 'db_idx'])
reach = pd.read_parquet('work/class3_reach_cvtruths_all.parquet')[['db_idx', 'lib1', 'db1', 'strict', 'edits_db']]
lists = pd.read_parquet('work/analog2_lists_v9.parquet').set_index(['qid', 'cond'])
rep = GP.rep_smiles()
tl = d[d.label].drop_duplicates('qid')[['qid', 'db_idx', 'smiles']].merge(reach, on='db_idx')
tl = tl.iloc[np.random.default_rng(0).permutation(len(tl))[:a.n]]
PC = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)
EDITS = [(n, s, s * dm) for n, dm in TF.DELTA.items() for s in (1, -1)] + [('H2', 1, TF.DELTA_H2), ('H2', -1, -TF.DELTA_H2)]
res = []; t0 = time.time()
for qid, tsmi, lib1 in zip(tl.qid, tl.smiles, tl.lib1):
    g = d[(d.qid == qid) & ~d.label].sort_values('stageA', ascending=False)
    refs = g.smiles.head(5).tolist()
    if (qid, 'C2') in lists.index:
        refs += [rep[sr] for sr in lists.loc[(qid, 'C2'), 'analog_struct_rows'][:10]]
    m = Chem.MolFromSmiles(tsmi); M = rdMolDescriptors.CalcExactMolWt(m); tk = Chem.MolToInchiKey(m)[:14]
    tfp = _morgan.GetFingerprintAsNumPy(m).astype(bool)
    # true parents: database neighbours whose forward generation reproduces the truth
    tp = {}
    seen = set()
    for v, e in neighbours(tsmi):
        kv = ik14(v)
        if kv is None or kv == tk or kv in seen:
            continue
        seen.add(kv)
        j = db_row(v)
        if j is None:
            continue
        if any(ik14(pr) == tk for pr, _ in TF.transform_products(v, M)):
            tp[j] = e
    rec = dict(qid=qid, lib1=bool(lib1), reach=len(tp) > 0, n_tp=len(tp))
    if tp:
        sp = specs(qrows[qid])
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            lg, _ = EM.encode_spectra(enc, sp, 'cuda')
        lp = F.logsigmoid(lg.float()).cpu().numpy(); ln = F.logsigmoid(-lg.float()).cpu().numpy()
        rm = [x for x in (mol_from_smiles(s) for s in refs) if x is not None]
        rmac = np.stack([np.packbits(maccs_bits(x)) for x in rm]); nr = PC[rmac].sum(1)
        rmor = np.stack([_morgan.GetFingerprintAsNumPy(x).astype(bool) for x in rm])
        picked = {}; best_rank = np.inf; best_win = 0; tp_sup = 0.0
        for name, sg, dm in EDITS:
            lo, hi = DB.window(M - dm, 10.0)
            if hi <= lo:
                continue
            mac = np.asarray(DB.maccs[lo:hi])
            inter = PC[mac[:, None, :] & rmac[None, :, :]].sum(2); uni = PC[mac].sum(1)[:, None] + nr[None, :] - inter
            sim = (inter / np.maximum(uni, 1)).max(1)
            order = np.argsort(-sim, kind='stable'); rank = np.empty(len(order), int); rank[order] = np.arange(len(order))
            for j in tp:
                if lo <= j < hi and rank[j - lo] < best_rank:
                    best_rank = int(rank[j - lo]); best_win = hi - lo
                    if sg > 0 and name != 'H2':
                        tp_sup = max(tp_sup, max((float(np.asarray(s['it'])[np.abs(np.asarray(s['mz']) - (s['prec'] - dm)) <= s['prec'] * 15e-6 + 0.002].max(initial=0.0)) for s in sp), default=0.0))
            for t in order[:40]:
                jj = lo + int(t)
                if sim[t] > picked.get(jj, -1.0):
                    picked[jj] = float(sim[t])
        rows = np.array(sorted(picked), np.int64)
        keep, mor, tt, istp = [], [], [], []
        for j, smi in zip(rows, DB.smiles(rows)):
            x = mol_from_smiles(smi)
            if x is None:
                continue
            fp = _morgan.GetFingerprintAsNumPy(x).astype(bool)
            keep.append(smi); mor.append(float(((fp[None, :] & rmor).sum(1) / np.maximum((fp[None, :] | rmor).sum(1), 1)).max()))
            tt.append(float((fp & tfp).sum() / max((fp | tfp).sum(), 1))); istp.append(int(j) in tp)
        mor = np.asarray(mor); tt = np.asarray(tt); istp = np.asarray(istp)
        fps, ok = cand_fps(keep)
        bits = np.unpackbits(fps, axis=1)[:, :lp.shape[1]].astype(np.float32)
        ll = np.where(ok, (bits @ lp.T + (1 - bits) @ ln.T).mean(1), -np.inf)

        def simll(idx):
            l_, m_ = ll[idx], mor[idx]; okk = np.isfinite(l_)
            zl = (l_ - l_[okk].mean()) / (l_[okk].std() + 1e-6)
            return zl + (m_ - m_.mean()) / (m_.std() + 1e-6)
        for ex, idx in [('loose', np.arange(len(keep))), ('strict', np.flatnonzero(tt < 0.7))]:
            sc = simll(idx); o = idx[np.argsort(-sc, kind='stable')]
            pos = np.flatnonzero(istp[o])
            rec[f'{ex}_tp_rank'] = int(pos[0]) if len(pos) else -1      # rank among picked parents (-1: not picked / excluded)
        rec.update(maccs=best_rank < 40, maccs_rank=best_rank if np.isfinite(best_rank) else 10**9, in_window=bool(np.isfinite(best_rank)), win=best_win, tp_support=tp_sup, tp_tan=float(tt[istp].max()) if istp.any() else np.nan,
                   n_picked=len(keep))
    res.append(rec)
    if len(res) % 25 == 0:
        print(len(res), 'tasks', f'{time.time() - t0:.0f}s', flush=True)
R_ = pd.DataFrame(res); R_.to_parquet(a.out)
r = R_[R_.reach]
print(f'tasks {len(R_)} | reach (a true parent in the database) {R_.reach.mean():.3f}')
print(f'of reachable: true parent in MACCS top-40 of its window {r.maccs.mean():.3f} | in top-80 (loose) {(r.loose_tp_rank.between(0, 79)).mean():.3f} | '
      f'in top-80 (strict) {(r.strict_tp_rank.between(0, 79)).mean():.3f}')
print('true parent in a searched edit window (TF.DELTA / H2; special edits are not searched):', round(float(r.in_window.mean()), 3))
print('true-parent MACCS rank in its window (quantiles 25/50/75/90%):', np.quantile(r.maccs_rank, [.25, .5, .75, .9]).round(0),
      '| window size median', int(r.win.median()))
print('true parent picked but rank >= 80 (loose):', int((r.loose_tp_rank >= 80).sum()), '| not picked (MACCS cut):', int((~r.maccs).sum()))
print('true-parent Tanimoto to truth (median):', round(float(r.tp_tan.median()), 3), '| >= 0.7 (excluded in strict):', round(float((r.tp_tan >= 0.7).mean()), 3))
print('MACCS-cut failures with neutral-loss support > 0.05 for the true edit:', int(((~r.maccs) & (r.tp_support > 0.05)).sum()), 'of', int((~r.maccs).sum()))
for k in [40, 100, 200, 400, 1000]:
    print(f'  per-window K={k}: true parent within MACCS top-K {(r.maccs_rank < k).mean():.3f}')
