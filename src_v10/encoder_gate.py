"""Encoder gate for enc_v6c (clean hard negatives) vs enc_v5 under the deployed avg12 policy: paired single-channel reciprocal rank of
the truth by ll (fingerprint log-likelihood, mean over spectra) and z (contrastive similarity) among the v9 database-only stage-B lists
(top-40), C1 and C2 queries; NP splits (lockbox excluded) plus an e180 guard; truths split by exposure to enc_v5's training negatives.
Bootstrap CIs resample structures. Usage: python encoder_gate_ens.py OUT.parquet ENC_SPEC...   (ENC_SPEC = name=path or
name=path1+path2+...: an ensemble whose fingerprint logits are averaged and whose contrastive similarity is the mean of the members'
cosines)"""
import sys, os, json, hashlib
sys.path.insert(0, '/home/chi-pc/casmi/src_v10'); os.chdir('/home/chi-pc/casmi')
import numpy as np, pandas as pd, torch, torch.nn.functional as F
import encoder_model as EM
from pipeline import prep_peaks, cand_fps
from train_ranker_utils import training_hygiene
OUT = sys.argv[1]
SPECS = [x.split('=') for x in sys.argv[2:]]
V = json.load(open('work/vocab.json'))
ENCS = {n: [EM.load_encoder(pp, len(V['ADDUCT_LIST']), len(V['INSTR']), 'cuda') for pp in p.split('+')] for n, p in SPECS}
EM.INSTR_POLICY = 'avg12'
PN = np.load('work/cv_prec_noise.npy')
DS = pd.read_parquet('work/train_ds.parquet', columns=['spec_idx', 'adduct_id', 'pos', 'ce_min', 'ce_max', 'ce_n', 'prec_mz', 'instr_id'])
MZ = np.load('work/spec_mz.npy', mmap_mode='r'); IT = np.load('work/spec_int.npy', mmap_mode='r'); OFF = np.load('work/spec_off.npy', mmap_mode='r')
q = pd.concat([pd.read_parquet(f, columns=['qid', 'rows']) for f in ['work/queries_H.parquet', 'work/queries_R.parquet']]).drop_duplicates('qid').set_index('qid')
d = pd.read_parquet('work/cvB2_v9ng_scores.parquet', columns=['qkey', 'qid', 'cond', 'split', 'label', 'smiles', 'in_pc', 'in_coc', 'in_tr', 'db_idx'])
d = d[d['cond'].isin(['C1', 'C2'])]
d = training_hygiene(d, drop_orphans=True, drop_c1_dups=True, log=lambda *x: None)
d['struct'] = d.qid.str.rsplit('_', n=1).str[0]
d = d[~d.struct.map(lambda x: int(hashlib.md5(f'lockbox:{x}'.encode()).hexdigest()[:8], 16) % 5 == 0)]
# exposure of each truth to enc_v5's training negatives (hn2 training half, no exclusion)
hn = pd.read_parquet('work/hn2_smiles.parquet', columns=['is_eval'])
trh = np.unique(np.load('work/hn2_ik14_hash.npy')[~hn.is_eval.values])
def h64(s):
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), 'little', signed=True) if s else 0
from structdb import StructDB
DB = StructDB('work/structdb2')
LIMIT = int(os.environ.get('GATE_LIMIT', '0'))
GFOLD = int(os.environ.get('GATE_FOLD', '-1'))   # >=0: only structures in stage-A fold k (k-fold encoder k never trained on them)
if GFOLD >= 0:
    from train_ranker_utils import struct_fold
    _us = d.struct.unique(); _fm = dict(zip(_us, struct_fold(_us, 5, 0)))
    d = d[d.struct.map(_fm) == GFOLD]
    print('gate restricted to fold', GFOLD, 'structures:', d.struct.nunique(), flush=True)
if LIMIT:
    keep = set(pd.Series(d.qkey.unique()).sample(LIMIT, random_state=0)); d = d[d.qkey.isin(keep)]
shifts = torch.arange(7, -1, -1, device='cuda', dtype=torch.uint8)
rows = []
for qk, g in d.groupby('qkey', sort=False):
    if not g.label.any():
        continue
    sp = []
    for r in np.asarray(q.loc[g.qid.iloc[0], 'rows']):
        i = DS.spec_idx.values[r]; a, b = OFF[i], OFF[i + 1]; prec = DS.prec_mz.values[r] * (1 + PN[r] * 1e-6)
        mz, it = prep_peaks(np.asarray(MZ[a:b]), np.asarray(IT[a:b]), prec)
        sp.append(dict(mz=mz, it=it, prec=prec, adduct_id=int(DS.adduct_id.values[r]), pos=int(DS.pos.values[r]), instr_id=int(DS.instr_id.values[r]),
                       ce_min=float(np.nan_to_num(DS.ce_min.values[r], nan=-1)), ce_max=float(np.nan_to_num(DS.ce_max.values[r], nan=-1)), ce_n=float(DS.ce_n.values[r])))
    fps, ok = cand_fps(g.smiles.tolist())
    bits = ((torch.from_numpy(fps).to('cuda').unsqueeze(-1) >> shifts) & 1).reshape(len(fps), -1)[:, :EM.N_FP].float()
    lab = g.label.values
    tik = DB.ik14[int(g.db_idx.values[np.flatnonzero(lab)[0]])]
    rec = dict(qkey=qk, struct=g.struct.iloc[0], split=g.split.iloc[0], cond=g['cond'].iloc[0],
               exposed=bool(np.isin(h64(tik.decode() if isinstance(tik, bytes) else str(tik)), trh)))
    for ename, members in ENCS.items():
        lgs, czs = [], []
        for enc, mol in members:
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                lg, z = EM.encode_spectra(enc, sp, 'cuda')
            with torch.no_grad():
                lgs.append(lg.float()); czs.append((mol(bits) @ z.float().T).mean(1).cpu().numpy())
        with torch.no_grad():
            lg = torch.stack(lgs).mean(0)
            lp = F.logsigmoid(lg); ln = F.logsigmoid(-lg)
            ll = (bits @ lp.T + (1 - bits) @ ln.T).mean(1).cpu().numpy(); cz = np.mean(czs, 0)
        comb = (ll - ll.mean()) / (ll.std() + 1e-9) + (cz - cz.mean()) / (cz.std() + 1e-9)
        for nm, v in (('ll', ll), ('z', cz), ('c', comb)):
            tv = v[lab].max(); rk = 1 + int((v > tv).sum())
            rec[f'{ename}_{nm}'] = 1.0 / rk if rk <= 25 else 0.0
    rows.append(rec)
R = pd.DataFrame(rows); R.to_parquet(OUT)
rng = np.random.default_rng(0)


def ci(df, a, b):
    dd = (df[b] - df[a]).values; codes, uniq = pd.factorize(df.struct); k = len(uniq)
    S = np.bincount(codes, weights=dd, minlength=k); C = np.bincount(codes, minlength=k).astype(float)
    W = rng.multinomial(k, np.full(k, 1 / k), size=3000).astype(float); bs = (W @ S) / (W @ C)
    return f'{dd.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]'


names = [n for n, _ in SPECS]; base = names[0]
npm = R.split.isin(['H_np', 'H_coc', 'R_nl'])
for grp, sel in [('NP C2', npm & (R['cond'] == 'C2')), ('NP C2 exposed (to v5 negatives)', npm & (R['cond'] == 'C2') & R.exposed),
                 ('NP C2 unexposed', npm & (R['cond'] == 'C2') & ~R.exposed), ('NP C1', npm & (R['cond'] == 'C1')),
                 ('H_np C2', (R.split == 'H_np') & (R['cond'] == 'C2')), ('e180 C2 (guard)', R.split.isin(['H_e180', 'R_e180']) & (R['cond'] == 'C2')),
                 ('H-only NP C2 (H_np+H_coc; clean for encoders trained on R)', R.split.isin(['H_np', 'H_coc']) & (R['cond'] == 'C2')),
                 ('H-only NP C1', R.split.isin(['H_np', 'H_coc']) & (R['cond'] == 'C1')),
                 ('H_e180 C2 (clean guard)', (R.split == 'H_e180') & (R['cond'] == 'C2'))]:
    x = R[sel]
    if not len(x):
        continue
    print(f'== {grp}: n={len(x)}')
    for nm in ['ll', 'z', 'c']:
        print(f'   {nm}: ' + ' | '.join(f'{e} {x[f"{e}_{nm}"].mean():.4f}' for e in names))
        for e in names[1:]:
            print(f'      {e} - {base}: {ci(x, f"{base}_{nm}", f"{e}_{nm}")}')
