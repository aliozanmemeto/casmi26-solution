"""Test-networking simulation (2026-10-26). A CV split is processed as one "test set" (one query per structure, draw 0): each structure
gets a class by the probe shares (C1 0.168 / C2 0.36 / C3S 0.47; --reps random assignments), and its list is the stage-B list of that
condition (generated rows hedged by --pen within-list SD, as in production). Neighbours = other structures of the set by encoder
embedding cosine (avg12, mean over the query's spectra). Consistency feature of candidate x of query q:
f(x) = max over the top-K neighbours n with cos(q, n) >= tau of Tanimoto(x, top1(n)), top1(n) = n's top candidate in its own list.
Re-rank: z(hedged score) + lam * f. Reports MRR deltas per assigned class and the class-share-weighted total (paired bootstrap over
structures, averaged over the assignments), plus the obscure-truth class-2 subset.
Usage: python netsim.py --split H_np [--scores work/cvB2_v10_scores.parquet] [--pen 1.0] [--reps 20]"""
import sys, os, time, argparse, json, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.chdir('/home/chi-pc/casmi')
import numpy as np, pandas as pd, torch
p = argparse.ArgumentParser(); p.add_argument('--split', default='H_np'); p.add_argument('--scores', default='work/cvB2_v10_scores.parquet')
p.add_argument('--pen', type=float, default=1.0); p.add_argument('--reps', type=int, default=20); p.add_argument('--K', type=int, default=5)
p.add_argument('--topn', type=int, default=200); p.add_argument('--lams', default='0.25,0.5,1,2'); p.add_argument('--taus', default='0.5,0.6,0.7,0.8')
a = p.parse_args()
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
import encoder_model as EM
from pipeline import prep_peaks
from fingerprints import _morgan, mol_from_smiles
SHARES = {'C1': 0.168, 'C2': 0.36, 'C3S': 0.47}
H = pd.read_parquet('work/queries_H.parquet'); H = H[(H.split == a.split) & (H.draw == 0)]
S = pd.read_parquet(a.scores, columns=['qid', 'cond', 'label', 'scoreB', 'is_gen', 'smiles'],
                    filters=[('qid', 'in', H.qid.tolist()), ('cond', 'in', list(SHARES))])
S['is_gen'] = S.is_gen.fillna(0).values == 1
S['sd'] = S.groupby(['qid', 'cond']).scoreB.transform('std').fillna(1.0).clip(lower=1e-6)
S['s'] = S.scoreB - a.pen * S.sd * S.is_gen
S = S.sort_values(['qid', 'cond', 's'], ascending=[True, True, False])
S = S.groupby(['qid', 'cond'], sort=False).head(a.topn)
have = S.groupby('qid').cond.nunique(); qids = sorted(have[have == len(SHARES)].index)
H = H.set_index('qid').loc[qids].reset_index(); n = len(H)
print(f'{a.split}: {n} structures with all of {list(SHARES)} lists | scores {a.scores} | hedge {a.pen} SD', flush=True)
doc = pd.read_parquet('work/truth_doc.parquet', columns=['struct', 'obscure']).set_index('struct').obscure
obscure = np.array([bool(doc.get(q.rsplit('_', 1)[0], False)) for q in qids])
# encoder embeddings (cached)
zf = f'work/netsim_z_{a.split}.npy'
if os.path.exists(zf) and np.load(zf).shape[0] == n:
    Z = np.load(zf)
else:
    V = json.load(open('work/vocab.json')); EM.INSTR_POLICY = 'avg12'
    enc, _ = EM.load_encoder('work/enc_v6c/model.pt', len(V['ADDUCT_LIST']), len(V['INSTR']), 'cuda')
    DS = pd.read_parquet('work/train_ds.parquet', columns=['spec_idx', 'adduct_id', 'pos', 'ce_min', 'ce_max', 'ce_n', 'prec_mz', 'instr_id'])
    MZ = np.load('work/spec_mz.npy', mmap_mode='r'); IT = np.load('work/spec_int.npy', mmap_mode='r'); OFF = np.load('work/spec_off.npy', mmap_mode='r')
    PN = np.load('work/cv_prec_noise.npy'); Z = []
    for rows in H.rows:
        sp = []
        for r in np.asarray(rows):
            i = DS.spec_idx.values[r]; prec = DS.prec_mz.values[r] * (1 + PN[r] * 1e-6)
            mz, it = prep_peaks(np.asarray(MZ[OFF[i]:OFF[i + 1]]), np.asarray(IT[OFF[i]:OFF[i + 1]]), prec)
            sp.append(dict(mz=mz, it=it, prec=prec, adduct_id=int(DS.adduct_id.values[r]), pos=int(DS.pos.values[r]), instr_id=int(DS.instr_id.values[r]),
                           ce_min=float(np.nan_to_num(DS.ce_min.values[r], nan=-1)), ce_max=float(np.nan_to_num(DS.ce_max.values[r], nan=-1)), ce_n=float(DS.ce_n.values[r])))
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            _, z = EM.encode_spectra(enc, sp, 'cuda')
        z = z.float().mean(0); Z.append((z / z.norm()).cpu().numpy())
    Z = np.stack(Z); np.save(zf, Z)
C = Z @ Z.T; np.fill_diagonal(C, -1)
# fingerprints of all list candidates
smi_all = S.smiles.unique(); fp_idx = {s: i for i, s in enumerate(smi_all)}
NBITS = len(_morgan.GetFingerprintAsNumPy(mol_from_smiles('C')))
FP = np.zeros((len(smi_all), NBITS), bool)
for s, i in fp_idx.items():
    m = mol_from_smiles(s)
    if m is not None:
        FP[i] = _morgan.GetFingerprintAsNumPy(m).astype(bool)
FPf = FP.astype(np.float32); CNT = FP.sum(1).astype(np.float32)
L = {}
for (q, c), g in S.groupby(['qid', 'cond'], sort=False):
    L[(q, c)] = (np.array([fp_idx[s] for s in g.smiles]), g.label.values, g.s.values)
truth_fp = {}
for q in qids:   # neighbour-truth Tanimoto for diagnostics (truth smiles from any list)
    t = S[(S.qid == q) & S.label]
    truth_fp[q] = fp_idx[t.smiles.iloc[0]] if len(t) else -1
ti = np.array([truth_fp[q] for q in qids])
okt = ti >= 0
TT = np.zeros((n, n))
if okt.all():
    inter = FPf[ti] @ FPf[ti].T; TT = inter / np.maximum(CNT[ti][:, None] + CNT[ti][None, :] - inter, 1); np.fill_diagonal(TT, 0)
    iu = np.triu_indices(n, 1); y = TT[iu] >= 0.7
    print('pairs with truth Tanimoto >= 0.7:', int(y.sum()), '| embedding cosine quantiles (10/50/90%) for them:',
          np.round(np.quantile(C[iu][y], [.1, .5, .9]), 3) if y.any() else '-', '| others:', np.round(np.quantile(C[iu][~y], [.5, .9, .99, .999]), 3))
    print('structures with a T>=0.7 neighbour:', round(float((TT.max(1) >= 0.7).mean()), 3))


def rr(s, lab):
    if not lab.any():
        return 0.0
    r = 1 + int((s > s[lab].max()).sum())
    return 1.0 / r if r <= 25 else 0.0


lams = [float(x) for x in a.lams.split(',')]; taus = [float(x) for x in a.taus.split(',')]
rng = np.random.default_rng(0); conds = list(SHARES); pr = np.array([SHARES[c] for c in conds]); pr = pr / pr.sum()
NB = np.argsort(-C, 1)[:, :a.K]
base = np.zeros((a.reps, n)); new = {(l, t): np.zeros((a.reps, n)) for l in lams for t in taus}; cls = np.zeros((a.reps, n), int)
t0 = time.time()
for rep in range(a.reps):
    asg = rng.choice(len(conds), size=n, p=pr); cls[rep] = asg
    top1 = np.array([L[(q, conds[asg[i]])][0][np.argmax(L[(q, conds[asg[i]])][2])] for i, q in enumerate(qids)])
    for i, q in enumerate(qids):
        ci, lab, s = L[(q, conds[asg[i]])]
        z = (s - s.mean()) / (s.std() + 1e-6); base[rep, i] = rr(z, lab)
        nb = NB[i]; tf = top1[nb]
        inter = FPf[ci] @ FPf[tf].T; tan = inter / np.maximum(CNT[ci][:, None] + CNT[tf][None, :] - inter, 1)   # [cand, K]
        for t in taus:
            msk = C[i, nb] >= t
            f = tan[:, msk].max(1) if msk.any() else np.zeros(len(ci))
            for l in lams:
                new[(l, t)][rep, i] = rr(z + l * f, lab)
print(f'simulation {time.time() - t0:.0f}s', flush=True)
names = {0: 'class1 (C1)', 1: 'class2 (C2)', 2: 'class3 (C3S)'}


def boot(dmat, w):
    """dmat [reps, n] per-structure deltas, w [reps, n] weights -> mean over reps of the weighted mean; bootstrap over structures."""
    est = (dmat * w).sum(1) / np.maximum(w.sum(1), 1e-9)
    bs = []
    r2 = np.random.default_rng(1)
    for _ in range(1000):
        idx = r2.integers(0, n, n); bs.append(((dmat[:, idx] * w[:, idx]).sum(1) / np.maximum(w[:, idx].sum(1), 1e-9)).mean())
    return est.mean(), np.quantile(bs, .025), np.quantile(bs, .975)


print('base MRR by assigned class:', {names[k]: round(float(base[cls == k].mean()), 4) for k in range(3)})
for t in taus:
    for l in lams:
        d = new[(l, t)] - base; parts = []
        tot = 0.0
        for k in range(3):
            m_, lo, hi = boot(d, (cls == k).astype(float)); parts.append(f'{names[k]} {m_:+.4f} [{lo:+.4f}, {hi:+.4f}]'); tot += SHARES[conds[k]] * m_
        m2, lo2, hi2 = boot(d, ((cls == 1) & obscure[None, :]).astype(float))
        wt = np.array([SHARES[c] for c in conds])[cls] / np.bincount(cls.ravel(), minlength=3)[cls] * cls.size
        mt, lot, hit = boot(d, wt)
        print(f'tau {t:g} lam {l:g}: ' + ' | '.join(parts) + f' | class2 obscure {m2:+.4f} [{lo2:+.4f}, {hi2:+.4f}] | share-weighted {tot:+.4f} '
              f'(boot {mt:+.4f} [{lot:+.4f}, {hit:+.4f}])', flush=True)
