"""DreaMS fingerprint head (2026-10-26 architecture test): an MLP from the approved DreaMS embedding (1024-d, L2-normalised; stored for
every library spectrum in work/dreams_lib.npy, row-aligned with train_ds) to the 6,311 target fingerprint bits of the candidate-database
drawing (same targets as our spectrum encoder). Trained on T-split spectra only (CV-clean), sampling weight 1/sqrt(spectra of the
structure). Gate: on the v9 database-only stage-B lists (C1/C2, NP splits + e180 guard, lockbox excluded) the truth's reciprocal rank by
the head's fingerprint log-likelihood (mean over the query's spectra) vs enc_v6c's ll / z / combined channel, and the combination
enc_v6c combined + head ll (z-scored within the list). Bootstrap CIs over structures.
Usage: python dreams_fp_head.py --out work/dfp_v1 [--epochs 12] [--gate_limit 3000]"""
import sys, os, argparse, json, hashlib, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument('--out', default='work/dfp_v1')
p.add_argument('--epochs', type=int, default=12)
p.add_argument('--spe', type=int, default=1_000_000)
p.add_argument('--bs', type=int, default=4096)
p.add_argument('--lr', type=float, default=1e-3)
p.add_argument('--hidden', type=int, default=2048)
p.add_argument('--dropout', type=float, default=0.1)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--gate_limit', type=int, default=3000)
a = p.parse_args()
os.chdir('/home/chi-pc/casmi'); os.makedirs(a.out, exist_ok=True)
torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = 'cuda'
N_FP = 4096 + 2048 + 167
ds = pd.read_parquet('work/train_ds.parquet', columns=['split', 'struct_row'])
E = np.load('work/dreams_lib.npy', mmap_mode='r')
assert len(E) == len(ds), (E.shape, len(ds))
FP = torch.from_numpy(np.load('work/train_struct_fp_db_packed.npy')).to(dev)
SH = torch.arange(7, -1, -1, device=dev, dtype=torch.uint8)


def bits_of(srows):
    x = FP[srows]
    return ((x.unsqueeze(-1) >> SH) & 1).reshape(x.shape[0], -1)[:, :N_FP].float()


tr = np.flatnonzero((ds.split == 'T').values)
_sr = ds.struct_row.iloc[tr]
cnt = _sr.map(_sr.value_counts()).values
w = 1.0 / np.sqrt(np.maximum(cnt, 1)); CDF = np.cumsum(w / w.sum()); CDF[-1] = 1.0
Etr = torch.from_numpy(np.asarray(E[tr])).to(dev)          # T spectra embeddings on the GPU (fp16)
Str = torch.from_numpy(ds.struct_row.values[tr].astype(np.int64)).to(dev)
print('train spectra', len(tr), 'structures', ds.struct_row.iloc[tr].nunique(), flush=True)


class Head(nn.Module):
    def __init__(self, h, dr):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1024, h), nn.GELU(), nn.LayerNorm(h), nn.Dropout(dr),
                                 nn.Linear(h, h), nn.GELU(), nn.LayerNorm(h), nn.Dropout(dr), nn.Linear(h, N_FP))

    def forward(self, x):
        return self.net(x)


model = Head(a.hidden, a.dropout).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
steps = a.epochs * (a.spe // a.bs)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
rng = np.random.default_rng(a.seed); t0 = time.time(); k = 0
for ep in range(a.epochs):
    model.train(); tot = 0.0
    for _ in range(a.spe // a.bs):
        idx = torch.from_numpy(np.minimum(np.searchsorted(CDF, rng.random(a.bs)), len(tr) - 1)).to(dev)
        x = Etr[idx].float(); y = bits_of(Str[idx])
        with torch.autocast('cuda', dtype=torch.bfloat16):
            lg = model(x)
        loss = F.binary_cross_entropy_with_logits(lg.float(), y)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tot += float(loss); k += 1
    print(f'epoch {ep} loss {tot / (a.spe // a.bs):.5f} {time.time() - t0:.0f}s', flush=True)
torch.save(model.state_dict(), f'{a.out}/head.pt')
json.dump(vars(a), open(f'{a.out}/args.json', 'w'))
del Etr

# ---- gate on the v9 database-only lists (as src_v10/encoder_gate.py) ----
import encoder_model as EM
from pipeline import prep_peaks, cand_fps
from train_ranker_utils import training_hygiene
V = json.load(open('work/vocab.json'))
enc, mol = EM.load_encoder('work/enc_v6c/model.pt', len(V['ADDUCT_LIST']), len(V['INSTR']), dev)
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
if a.gate_limit:
    keep = set(pd.Series(d.qkey.unique()).sample(a.gate_limit, random_state=0)); d = d[d.qkey.isin(keep)]
model.eval(); rows_out = []
for qk, g in d.groupby('qkey', sort=False):
    if not g.label.any():
        continue
    rr_ = np.asarray(q.loc[g.qid.iloc[0], 'rows'])
    sp = []
    for r in rr_:
        i = DS.spec_idx.values[r]; s0, e0 = OFF[i], OFF[i + 1]; prec = DS.prec_mz.values[r] * (1 + PN[r] * 1e-6)
        mz, it = prep_peaks(np.asarray(MZ[s0:e0]), np.asarray(IT[s0:e0]), prec)
        sp.append(dict(mz=mz, it=it, prec=prec, adduct_id=int(DS.adduct_id.values[r]), pos=int(DS.pos.values[r]), instr_id=int(DS.instr_id.values[r]),
                       ce_min=float(np.nan_to_num(DS.ce_min.values[r], nan=-1)), ce_max=float(np.nan_to_num(DS.ce_max.values[r], nan=-1)), ce_n=float(DS.ce_n.values[r])))
    fps, ok = cand_fps(g.smiles.tolist())
    bits = ((torch.from_numpy(fps).to(dev).unsqueeze(-1) >> SH) & 1).reshape(len(fps), -1)[:, :N_FP].float()
    lab = g.label.values
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        lg, z = EM.encode_spectra(enc, sp, dev)
        hl = model(torch.from_numpy(np.asarray(E[rr_])).to(dev).float())
    with torch.no_grad():
        lp = F.logsigmoid(lg.float()); ln = F.logsigmoid(-lg.float())
        ll = (bits @ lp.T + (1 - bits) @ ln.T).mean(1).cpu().numpy(); cz = (mol(bits) @ z.float().T).mean(1).cpu().numpy()
        hp = F.logsigmoid(hl.float()); hn = F.logsigmoid(-hl.float())
        hll = (bits @ hp.T + (1 - bits) @ hn.T).mean(1).cpu().numpy()
    zs = lambda v: (v - v.mean()) / (v.std() + 1e-9)
    chans = {'v6c_ll': ll, 'v6c_z': cz, 'v6c_c': zs(ll) + zs(cz), 'dfp_ll': hll, 'v6c_c+dfp': zs(ll) + zs(cz) + zs(hll),
             'v6c_c+0.5dfp': zs(ll) + zs(cz) + 0.5 * zs(hll)}
    rec = dict(qkey=qk, struct=g.struct.iloc[0], split=g.split.iloc[0], cond=g['cond'].iloc[0])
    for nm, v in chans.items():
        tv = v[lab].max(); rk = 1 + int((v > tv).sum()); rec[nm] = 1.0 / rk if rk <= 25 else 0.0
    rows_out.append(rec)
R = pd.DataFrame(rows_out); R.to_parquet(f'{a.out}/gate.parquet')
brng = np.random.default_rng(0)


def ci(df, x, y):
    dd = (df[y] - df[x]).values; codes, uq = pd.factorize(df.struct); kk = len(uq)
    S = np.bincount(codes, weights=dd, minlength=kk); C = np.bincount(codes, minlength=kk).astype(float)
    W = brng.multinomial(kk, np.full(kk, 1 / kk), size=2000).astype(float); bs = (W @ S) / (W @ C)
    return f'{dd.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]'


npm = R.split.isin(['H_np', 'H_coc', 'R_nl'])
for grp, sel in [('NP C2', npm & (R['cond'] == 'C2')), ('NP C1', npm & (R['cond'] == 'C1')), ('H_np C2', (R.split == 'H_np') & (R['cond'] == 'C2')),
                 ('e180 C2 (guard)', R.split.isin(['H_e180', 'R_e180']) & (R['cond'] == 'C2'))]:
    x = R[sel]
    if not len(x):
        continue
    print(f'== {grp}: n={len(x)} | ' + ' | '.join(f'{c} {x[c].mean():.4f}' for c in ['v6c_ll', 'v6c_z', 'v6c_c', 'dfp_ll', 'v6c_c+dfp', 'v6c_c+0.5dfp']))
    print(f'   dfp_ll - v6c_ll: {ci(x, "v6c_ll", "dfp_ll")} | v6c_c+dfp - v6c_c: {ci(x, "v6c_c", "v6c_c+dfp")} | '
          f'v6c_c+0.5dfp - v6c_c: {ci(x, "v6c_c", "v6c_c+0.5dfp")}', flush=True)
