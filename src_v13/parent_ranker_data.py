"""Learned database-edit parent ranker — training data (2026-10-26, v13 candidate). For CV class-2/3 truths of the NP splits (the
test_nlparents task population, permutation seed 0, rows [--offset, --offset + --n)): candidate parents = the per-window MACCS top-K
(--K) of every signed edit window at M - delta, references as genpool.db_edit_parents (stage-A top-5 of the truth-removed list + top-10
hybrid analogs); label = true parent (a structdb2 neighbour of the truth whose forward generation reproduces it).
Features: MACCS similarity (max over references), its rank in the window, window size, edit id / sign / delta, Morgan similarity to the
references (max, mean of the best 3, to the stage-A top-1, to the analog top-1), full encoder log-likelihood (raw, z and rank within the
task), encoder MACCS log-likelihood, neutral-loss support of the edit, structdb2 documentation / source flags, heavy atoms, production
simll (z Morgan + z ll over the per-window top-40) and the parent-truth Morgan Tanimoto (for the strict variant; not a feature).
Usage: python parent_ranker_data.py --n 400 --offset 0 --out work/pr_data_0.parquet"""
import sys, os, time, argparse, json, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.chdir('/home/chi-pc/casmi')
os.environ.setdefault('GEN_VERSION', '2'); os.environ['GEN_DBEDIT'] = '1'
import numpy as np, pandas as pd, torch, torch.nn.functional as F
p = argparse.ArgumentParser(); p.add_argument('--n', type=int, default=400); p.add_argument('--offset', type=int, default=0)
p.add_argument('--K', type=int, default=100); p.add_argument('--out', required=True)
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
DBF = {k: DB.f[k] for k in ['n_sid', 'n_pmid', 'in_pc', 'in_coc', 'in_tr', 'tr_nlib', 'np_likeness', 'coc_annot', 'n_org']}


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
    """All single-edit products of smi (any mass) — as class3_reach.neighbours."""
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


def z(x):
    ok = np.isfinite(x)
    return (x - x[ok].mean()) / (x[ok].std() + 1e-6) if ok.any() else np.zeros(len(x))


qm = _split_map()
d = pd.concat([pd.read_parquet(f'work/feat8_v9p_{t}.parquet', columns=['qid', 'cond', 'db_idx', 'label', 'smiles']) for t in ['H_C2', 'R_c2']])
d = d[d.qid.map(qm).isin(['H_np', 'H_coc', 'R_nl'])]
d = d.merge(pd.read_parquet('work/oofA_v9p_an2.parquet'), on=['qid', 'cond', 'db_idx'])
reach = pd.read_parquet('work/class3_reach_cvtruths_all.parquet')[['db_idx', 'lib1']]
lists = pd.read_parquet('work/analog2_lists_v9.parquet').set_index(['qid', 'cond'])
rep = GP.rep_smiles()
tl = d[d.label].drop_duplicates('qid')[['qid', 'db_idx', 'smiles']].merge(reach, on='db_idx')
tl = tl.iloc[np.random.default_rng(0).permutation(len(tl))[a.offset:a.offset + a.n]]
PC = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)
EDITS = [(n, s, s * dm) for n, dm in TF.DELTA.items() for s in (1, -1)] + [('H2', 1, TF.DELTA_H2), ('H2', -1, -TF.DELTA_H2)]
EDIT_ID = {n: i for i, n in enumerate(list(TF.DELTA) + ['H2'])}
out = []; t0 = time.time()
for ti, (qid, tsmi, lib1) in enumerate(zip(tl.qid, tl.smiles, tl.lib1)):
    g = d[(d.qid == qid) & ~d.label].sort_values('stageA', ascending=False)
    refsA = g.smiles.head(5).tolist()
    refsN = [rep[sr] for sr in lists.loc[(qid, 'C2'), 'analog_struct_rows'][:10]] if (qid, 'C2') in lists.index else []
    refs = refsA + refsN
    m = Chem.MolFromSmiles(tsmi); M = rdMolDescriptors.CalcExactMolWt(m); tk = Chem.MolToInchiKey(m)[:14]
    tfp = _morgan.GetFingerprintAsNumPy(m).astype(bool)
    tp = set(); seen = set()
    for v, e in neighbours(tsmi):
        kv = ik14(v)
        if kv is None or kv == tk or kv in seen:
            continue
        seen.add(kv)
        j = db_row(v)
        if j is not None and any(ik14(pr) == tk for pr, _ in TF.transform_products(v, M)):
            tp.add(j)
    sp = specs(qrows[qid])
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        lg, _ = EM.encode_spectra(enc, sp, 'cuda')
    lp = F.logsigmoid(lg.float()).cpu().numpy(); ln = F.logsigmoid(-lg.float()).cpu().numpy()
    mlp = lp[:, -167:].mean(0); mln = ln[:, -167:].mean(0)
    rm = [x for x in (mol_from_smiles(s) for s in refs) if x is not None]
    rmac = np.stack([np.packbits(maccs_bits(x)) for x in rm]); nr = PC[rmac].sum(1)
    rmor = np.stack([_morgan.GetFingerprintAsNumPy(x).astype(bool) for x in rm])
    nA = sum(1 for s in refsA if mol_from_smiles(s) is not None)
    cand = {}
    for name, sg, dm in EDITS:
        lo, hi = DB.window(M - dm, 10.0)
        if hi <= lo:
            continue
        mac = np.asarray(DB.maccs[lo:hi])
        inter = PC[mac[:, None, :] & rmac[None, :, :]].sum(2); uni = PC[mac].sum(1)[:, None] + nr[None, :] - inter
        sim = (inter / np.maximum(uni, 1)).max(1)
        order = np.argsort(-sim, kind='stable')
        sup = 0.0
        if sg > 0 and name != 'H2':
            sup = max((float(np.asarray(s['it'])[np.abs(np.asarray(s['mz']) - (s['prec'] - dm)) <= s['prec'] * 15e-6 + 0.002].max(initial=0.0)) for s in sp), default=0.0)
        bits = np.unpackbits(mac[order[:a.K]], axis=1)[:, :167].astype(np.float32)
        mll = bits @ mlp + (1 - bits) @ mln
        for r_, t in enumerate(order[:a.K]):
            j = lo + int(t)
            if j in cand:
                continue
            cand[j] = dict(maccs_sim=float(sim[t]), maccs_rk=r_, log_win=float(np.log(hi - lo)), edit_id=EDIT_ID[name], edit_sign=sg, edit_dm=float(dm),
                           nl_sup=sup, mll=float(mll[r_]))
    rows = np.array(sorted(cand), np.int64)
    smis = DB.smiles(rows)
    recs, keep_j, keep_s = [], [], []
    for j, smi in zip(rows, smis):
        x = mol_from_smiles(smi)
        if x is None:
            continue
        fp = _morgan.GetFingerprintAsNumPy(x).astype(bool)
        tan = (fp[None, :] & rmor).sum(1) / np.maximum((fp[None, :] | rmor).sum(1), 1)
        c = cand[int(j)]
        c.update(mor_max=float(tan.max()), mor_mean3=float(np.sort(tan)[-3:].mean()), mor_A1=float(tan[0]) if nA else np.nan,
                 mor_an1=float(tan[nA]) if len(tan) > nA else np.nan, n_heavy=x.GetNumHeavyAtoms(),
                 t_tan=float((fp & tfp).sum() / max((fp | tfp).sum(), 1)), label=int(j) in tp, db_row=int(j))
        for k, arr in DBF.items():
            c[k] = float(arr[int(j)])
        recs.append(c); keep_j.append(int(j)); keep_s.append(smi)
    fps, ok = cand_fps(keep_s, maccs_packed=np.asarray(DB.maccs[np.asarray(keep_j, np.int64)]))
    bb = np.unpackbits(fps, axis=1)[:, :lp.shape[1]].astype(np.float32)
    ll = np.where(ok, (bb @ lp.T + (1 - bb) @ ln.T).mean(1), -np.inf)
    T = pd.DataFrame(recs); T['ll'] = ll; T['ll_z'] = z(ll); T['ll_rk'] = T.ll.rank(ascending=False) / len(T)
    p40 = T.maccs_rk.values < 40   # production simll: z over the per-window top-40
    T['simll'] = np.nan
    T.loc[p40, 'simll'] = z(T.ll.values[p40]) + z(T.mor_max.values[p40])
    T['simll_rk'] = T.simll.rank(ascending=False)
    T['mor_z'] = z(T.mor_max.values); T['mll_z'] = z(T.mll.values)
    for k in ['n_sid', 'n_pmid', 'tr_nlib', 'n_org']:
        T[k] = np.log1p(T[k].clip(lower=0))
    T['qid'] = qid; T['lib1'] = bool(lib1); T['n_tp'] = len(tp)
    T['fold'] = int(hashlib.md5(tk.encode()).hexdigest()[:8], 16) % 5
    out.append(T)
    if (ti + 1) % 25 == 0:
        print(ti + 1, 'tasks', f'{time.time() - t0:.0f}s', flush=True)
D = pd.concat(out, ignore_index=True); D.to_parquet(a.out)
print('rows', len(D), '| tasks', D.qid.nunique(), '| with a true parent among candidates', D.groupby('qid').label.any().mean().round(3), flush=True)
