"""Test-networking potential (2026-10-26). The hidden test is ~400 Enveda NP molecules; within enveda-np-examples (same pipeline)
29% of structures have a within-set neighbour at Morgan Tanimoto >= 0.7. Simulation on H_np (250 structures, timsTOF), one query per
structure (draw k), like the test. Measures:
 (1) structural neighbour rate within the set (truth-truth Morgan Tanimoto);
 (2) neighbour detection from spectra only: hybrid entropy similarity (unshifted or precursor-difference-shifted peak matches; max
     over same-polarity spectrum pairs) and encoder embedding cosine (avg12) -> AUC for Tanimoto >= 0.7 pairs, precision of the top
     spectral neighbour;
 (3) consistency re-rank on the class-2 lists (v10ng stage-B, condition C2, truth-removed library): f(x) = max over the top-K spectral
     neighbours n of s(q, n) * Tanimoto(x, top1(n)), top1(n) = n's own C2 (or C1) top candidate; MRR of z(scoreB) + lam * f, paired bootstrap over structures;
 (4) class-3 generation: truth among transforms.transform_products(top1(n), M_q) for the top-3 spectral neighbours (oracle: n's truth).
Usage: python net_potential.py [--draw 0] [--K 5]"""
import sys, os, time, argparse, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.chdir('/home/chi-pc/casmi')
import numpy as np, pandas as pd, torch
p = argparse.ArgumentParser(); p.add_argument('--draw', type=int, default=0); p.add_argument('--K', type=int, default=5)
p.add_argument('--scores', default='work/cvB2_v10ng_scores.parquet')
a = p.parse_args()
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog('rdApp.*')
import encoder_model as EM
import transforms as TF
from pipeline import prep_peaks
from fingerprints import _morgan, mol_from_smiles
from specsim import hybrid_entropy
V = json.load(open('work/vocab.json')); EM.INSTR_POLICY = 'avg12'
enc, _ = EM.load_encoder('work/enc_v6c/model.pt', len(V['ADDUCT_LIST']), len(V['INSTR']), 'cuda')
DS = pd.read_parquet('work/train_ds.parquet', columns=['spec_idx', 'adduct_id', 'pos', 'ce_min', 'ce_max', 'ce_n', 'prec_mz', 'instr_id'])
MZ = np.load('work/spec_mz.npy', mmap_mode='r'); IT = np.load('work/spec_int.npy', mmap_mode='r'); OFF = np.load('work/spec_off.npy', mmap_mode='r')
PN = np.load('work/cv_prec_noise.npy')
H = pd.read_parquet('work/queries_H.parquet'); H = H[(H.split == 'H_np') & (H.draw == a.draw)].reset_index(drop=True)
S = pd.read_parquet(a.scores, columns=['qid', 'cond', 'label', 'scoreB', 'smiles'], filters=[('qid', 'in', H.qid.tolist())])
truth = S[S.label].drop_duplicates('qid').set_index('qid').smiles
H = H[H.qid.isin(truth.index)].reset_index(drop=True); n = len(H)
print(f'H_np draw {a.draw}: {n} structures with a truth row', flush=True)


def specs(rows):
    out = []
    for r in rows:
        i = DS.spec_idx.values[r]; prec = DS.prec_mz.values[r] * (1 + PN[r] * 1e-6)
        mz, it = prep_peaks(np.asarray(MZ[OFF[i]:OFF[i + 1]]), np.asarray(IT[OFF[i]:OFF[i + 1]]), prec)
        out.append(dict(mz=mz, it=it, prec=prec, adduct_id=int(DS.adduct_id.values[r]), pos=int(DS.pos.values[r]), instr_id=int(DS.instr_id.values[r]),
                        ce_min=float(np.nan_to_num(DS.ce_min.values[r], nan=-1)), ce_max=float(np.nan_to_num(DS.ce_max.values[r], nan=-1)), ce_n=float(DS.ce_n.values[r])))
    return out


SP = [specs(np.asarray(r)) for r in H.rows]
Z = []
with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
    for sp in SP:
        _, z = EM.encode_spectra(enc, sp, 'cuda'); z = z.float().mean(0); Z.append((z / z.norm()).cpu().numpy())
Z = np.stack(Z); SZ = Z @ Z.T
t0 = time.time(); SH = np.zeros((n, n))
for i in range(n):
    for j in range(i + 1, n):
        best = 0.0
        for s1 in SP[i]:
            for s2 in SP[j]:
                if s1['pos'] != s2['pos'] or len(s1['mz']) == 0 or len(s2['mz']) == 0:
                    continue
                best = max(best, hybrid_entropy(s1['mz'].astype(np.float64), s1['it'], s2['mz'].astype(np.float64), s2['it'], 0.01, s1['prec'] - s2['prec']))
        SH[i, j] = SH[j, i] = best
print(f'hybrid similarity matrix {time.time() - t0:.0f}s', flush=True)
FP = [_morgan.GetFingerprintAsNumPy(mol_from_smiles(truth[q])).astype(bool) for q in H.qid]
FP = np.stack(FP); inter = FP.astype(np.float32) @ FP.T.astype(np.float32); cnt = FP.sum(1)
T = inter / np.maximum(cnt[:, None] + cnt[None, :] - inter, 1); np.fill_diagonal(T, 0)
np.fill_diagonal(SH, -1); np.fill_diagonal(SZ, -1)
print('(1) neighbour rate: max Tanimoto >= 0.5 / 0.7 / 0.85:', [round(float((T.max(1) >= t).mean()), 3) for t in (0.5, 0.7, 0.85)])


def auc(score, y):
    o = np.argsort(score); r = np.empty(len(o)); r[o] = np.arange(1, len(o) + 1); npos = y.sum()
    return (r[y].sum() - npos * (npos + 1) / 2) / max(npos * (len(y) - npos), 1)


iu = np.triu_indices(n, 1); y = T[iu] >= 0.7
for nm, M_ in [('hybrid', SH), ('encoder z', SZ), ('sum of ranks', None)]:
    if M_ is None:
        M_ = (np.argsort(np.argsort(SH, 1), 1) + np.argsort(np.argsort(SZ, 1), 1)).astype(float); M_ = M_ + M_.T
    top = M_.argmax(1)
    print(f'(2) {nm:>12}: pair AUC (T>=0.7) {auc(M_[iu], y):.3f} | top spectral neighbour Tanimoto >= 0.7: {(T[np.arange(n), top] >= 0.7).mean():.3f} '
          f'(queries with any such neighbour: {(T.max(1) >= 0.7).mean():.3f}) | mean Tanimoto of top neighbour {T[np.arange(n), top].mean():.3f}')
# lists
L = {}
for cond in ['C1', 'C2']:
    for q, g in S[S.cond == cond].groupby('qid'):
        g = g.sort_values('scoreB', ascending=False)
        L[(q, cond)] = g
qi = {q: i for i, q in enumerate(H.qid)}
top1 = {c: {q: (L[(q, c)].smiles.iloc[0], float(L[(q, c)].scoreB.iloc[0] - L[(q, c)].scoreB.iloc[min(1, len(L[(q, c)]) - 1)])) for q in H.qid if (q, c) in L}
        for c in ['C1', 'C2']}
for c in ['C1', 'C2']:
    ok = [L[(q, c)].label.iloc[0] for q in H.qid if (q, c) in L]
    print(f'top-1 accuracy of the {c} lists: {np.mean(ok):.3f} (n={len(ok)})')
NS = (np.argsort(np.argsort(SH, 1), 1) + np.argsort(np.argsort(SZ, 1), 1)).astype(float)   # rank-sum neighbour score


def fp_of(smis):
    out = []
    for s in smis:
        m = mol_from_smiles(s); out.append(_morgan.GetFingerprintAsNumPy(m).astype(bool) if m is not None else np.zeros(len(_morgan.GetFingerprintAsNumPy(mol_from_smiles('C'))), bool))
    return np.stack(out)


def rr(scores, labels):
    o = np.argsort(-scores, kind='stable'); pos = np.flatnonzero(labels[o])
    return 1.0 / (pos[0] + 1) if len(pos) and pos[0] < 25 else 0.0


for nb_cond in ['C2', 'C1']:
    rows = []
    for q in H.qid:
        if (q, 'C2') not in L:
            continue
        i = qi[q]; g = L[(q, 'C2')].head(100); lab = g.label.values
        nbs = [j for j in np.argsort(-NS[i])[:a.K]]
        refs = [(top1[nb_cond].get(H.qid[j], (None,))[0], SH[i, j]) for j in nbs]
        refs = [(s, w) for s, w in refs if s is not None]
        if not refs:
            continue
        fx = fp_of(g.smiles); fr = fp_of([s for s, _ in refs]); w = np.array([max(w_, 0) for _, w_ in refs])
        it_ = fx.astype(np.float32) @ fr.T.astype(np.float32); un = fx.sum(1)[:, None] + fr.sum(1)[None, :] - it_
        f = (it_ / np.maximum(un, 1) * w[None, :]).max(1)
        zb = (g.scoreB.values - g.scoreB.values.mean()) / (g.scoreB.values.std() + 1e-6)   # z-scored stage-B score
        rec = dict(q=q, has_nb=T[i].max() >= 0.7, base=rr(zb, lab))
        for lam in (0.5, 1, 2, 4):
            rec[f'lam{lam:g}'] = rr(zb + lam * f, lab)
        rows.append(rec)
    R_ = pd.DataFrame(rows); rng = np.random.default_rng(0)
    print(f'(3) consistency re-rank on C2 lists, neighbour top-1 from their {nb_cond} lists (n={len(R_)}; with a T>=0.7 neighbour {int(R_.has_nb.sum())}):')
    for c in [k for k in R_.columns if k.startswith('lam')]:
        dd = (R_[c] - R_.base).values; bs = np.array([dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(2000)])
        print(f'   {c}: MRR {R_.base.mean():.3f} -> {R_[c].mean():.3f} diff {dd.mean():+.4f} CI [{np.quantile(bs, .025):+.4f}, {np.quantile(bs, .975):+.4f}] | '
              f'with neighbour {R_[R_.has_nb][c].mean() - R_[R_.has_nb].base.mean():+.4f} | without {R_[~R_.has_nb][c].mean() - R_[~R_.has_nb].base.mean():+.4f}')
# (4) generation from neighbours' top-1 (C2 lists) and oracle (neighbour truths)
hit_t, hit_o, nb_z = [], [], []
t0 = time.time()
for q in H.qid:
    i = qi[q]; m = Chem.MolFromSmiles(truth[q]); M = rdMolDescriptors.CalcExactMolWt(m); tk = Chem.MolToInchiKey(m)[:14]
    nbs = [H.qid[j] for j in np.argsort(-NS[i])[:3]]
    def prod_hit(smis):
        for s in smis:
            for v, e in TF.transform_products(s, M):
                mv = Chem.MolFromSmiles(v)
                if mv is not None and Chem.MolToInchiKey(mv)[:14] == tk:
                    return True
        return False
    hit_t.append(prod_hit([top1['C2'][x][0] for x in nbs if x in top1['C2']])); hit_o.append(prod_hit([truth[x] for x in nbs]))
    nb_z.append(float(SZ[i].max()))
print(f'(4) truth produced by one edit from the top-3 spectral neighbours: their C2 top-1 {np.mean(hit_t):.3f} | their truths (oracle) {np.mean(hit_o):.3f} '
      f'({time.time() - t0:.0f}s)')
pd.DataFrame(dict(qid=H.qid, hit_top1=hit_t, hit_oracle=hit_o, nb_z=nb_z, nb_T=T.max(1))).to_parquet(f'work/net_potential_d{a.draw}' + ('_nodoc' if 'nodoc' in a.scores else '') + '.parquet')
