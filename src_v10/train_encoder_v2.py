"""Spectrum encoder v1: peaks -> (fingerprint logits, contrastive embedding), with a fingerprint-MLP molecule encoder.
Trained on train_ds rows whose split is in --train_splits; evaluated on holdout isomer panels under the deployed instrument policy
(avg12) and the true token, with exposed (truth is a training hard negative) and unexposed truths reported apart; a checkpoint per epoch."""
import argparse, json, math, os, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument('--out', default='work/enc_v1')
p.add_argument('--train_splits', default='T')
p.add_argument('--kfold', type=int, default=-1, help='>=0: out-of-fold encoder k for stacking - train on --train_splits plus every\n'
               'R/H structure outside stage-A fold k (train_ranker_utils.struct_fold, seed 0, --kfolds folds); the holdout panels\n'
               'are restricted to fold-k structures (never trained)')
p.add_argument('--kfolds', type=int, default=5)
p.add_argument('--epochs', type=int, default=12)
p.add_argument('--spe', type=int, default=1_000_000, help='spectra sampled per epoch')
p.add_argument('--bs', type=int, default=512)
p.add_argument('--lr', type=float, default=3e-4)
p.add_argument('--d', type=int, default=512)
p.add_argument('--layers', type=int, default=8)
p.add_argument('--heads', type=int, default=8)
p.add_argument('--hn', type=int, default=16)
p.add_argument('--tau', type=float, default=0.05)
p.add_argument('--w_con', type=float, default=1.0)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--eval_cap', type=int, default=3000)
p.add_argument('--np_weight', type=float, default=2.0)
p.add_argument('--eval_ckpt', default='')
p.add_argument('--nonenv_weight', type=float, default=1.5)
p.add_argument('--hn_mask_ik', action='store_true', help='mask hard negatives sharing the anchor InChIKey first block (standard or metric):\n'
               'a PubChem drawing of the anchor itself is not a negative (needs work/hn2_ik14_hash.npy, rep_*ik14_hash.npy)')
p.add_argument('--target_fps', default='work/train_struct_fp_packed.npy', help='packed target fingerprints aligned with\n'
               'train_struct_rep; work/train_struct_fp_db_packed.npy = the candidate database drawing (prep_db_target_fps.py)')
p.add_argument('--hn_exclude', default='', help='comma-separated .npy files of int64 IK14 hashes (prep_hn_ik14.h64): hard-negative rows\n'
               'with these keys are dropped from the training half (clean negatives: no CV truth / COCONUT structure is ever trained\n'
               'as a negative; review 2026-10-25 exposure bias)')
p.add_argument('--instr_dropout', type=float, default=0.0, help='probability of replacing the instrument token by an extra\n'
               "'unknown' token during training (removes the instrument -> library-chemistry shortcut)")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
torch.manual_seed(args.seed); np.random.seed(args.seed)
dev = 'cuda'
W = 'work'

# ---------------- data ----------------
ds = pd.read_parquet(f'{W}/train_ds.parquet')
PMZ = np.load(f'{W}/p128_mz.npy', mmap_mode='r'); PIT = np.load(f'{W}/p128_int.npy', mmap_mode='r'); PN = np.load(f'{W}/p128_n.npy')
PMZ = np.ascontiguousarray(PMZ); PIT = np.ascontiguousarray(PIT)
vocab = json.load(open(f'{W}/vocab.json'))
N_ADD, N_INS = len(vocab['ADDUCT_LIST']), len(vocab['INSTR'])
UNK_INS = N_INS   # index of the extra 'unknown instrument' token (only when --instr_dropout > 0)
if args.instr_dropout > 0:
    N_INS = N_INS + 1
fp_packed = torch.from_numpy(np.load(args.target_fps)).to(dev)   # targets (and identical-fingerprint negative masking)
N_FP = 4096 + 2048 + 167
rep = pd.read_parquet(f'{W}/train_struct_rep.parquet')
hn_df = pd.read_parquet(f'{W}/hn2_smiles.parquet', columns=['formula', 'is_eval'])
hn_all = np.load(f'{W}/hn2_fp_packed.npy')
if args.hn_mask_ik:
    hn_hash_all = np.load(f'{W}/hn2_ik14_hash.npy'); assert len(hn_hash_all) == len(hn_df)
    rep_h = torch.from_numpy(np.load(f'{W}/rep_ik14_hash.npy')).to(dev)
    rep_mh = torch.from_numpy(np.load(f'{W}/rep_mik14_hash.npy')).to(dev)


def formula_ranges(hf):
    chg = np.flatnonzero(np.r_[True, hf[1:] != hf[:-1]])
    fs = dict(zip(hf[chg], chg)); fe = dict(zip(hf[chg], np.r_[chg[1:], len(hf)]))
    st = np.array([fs.get(f, -1) for f in rep.molecular_formula.values], dtype=np.int64)
    en = np.array([fe.get(f, -1) for f in rep.molecular_formula.values], dtype=np.int64)
    return st, en


tr_part = ~hn_df.is_eval.values
if args.hn_exclude:
    _hx = np.unique(np.concatenate([np.load(f) for f in args.hn_exclude.split(',')]))
    _drop = tr_part & np.isin(np.load(f'{W}/hn2_ik14_hash.npy'), _hx)
    print(f'hard negatives: {int(_drop.sum())} of {int(tr_part.sum())} training rows dropped (--hn_exclude)', flush=True)
    tr_part = tr_part & ~_drop
# monitor: a panel truth is 'exposed' when its standard or metric IK14 is a training negative (review 2026-10-25: the contrastive head
# learns to push training negatives away, and CV truths are ~2.3x more exposed than test class-2 truths)
_hn_h = np.load(f'{W}/hn2_ik14_hash.npy'); assert len(_hn_h) == len(hn_df)
_trh = np.unique(_hn_h[tr_part])
EXPOSED = np.isin(np.load(f'{W}/rep_ik14_hash.npy'), _trh) | np.isin(np.load(f'{W}/rep_mik14_hash.npy'), _trh)   # per struct_row
del _hn_h, _trh
hn_packed = torch.from_numpy(hn_all[tr_part]).to(dev)                 # training negatives only
hn_hash = torch.from_numpy(hn_hash_all[tr_part]).to(dev) if args.hn_mask_ik else None
s_hn_start, s_hn_end = formula_ranges(hn_df.formula.values[tr_part])
ev_part = hn_df.is_eval.values   # the eval half stays fixed (rows dropped by --hn_exclude do not move into the panels)
ev_packed = torch.from_numpy(hn_all[ev_part]).to(dev)               # never-trained isomers for eval panels
ev_hash = torch.from_numpy(hn_hash_all[ev_part]).to(dev) if args.hn_mask_ik else None
e_hn_start, e_hn_end = formula_ranges(hn_df.formula.values[ev_part])
del hn_all
SHIFTS = torch.arange(7, -1, -1, device=dev, dtype=torch.uint8)


def unpack(x):
    return ((x.unsqueeze(-1) >> SHIFTS) & 1).reshape(x.shape[0], -1)[:, :N_FP]


tr_mask = ds.split.isin(args.train_splits.split(',')).values
FOLD_OK = np.ones(len(ds), bool)   # rows whose structure may appear in the holdout panels
if args.kfold >= 0:   # out-of-fold encoder: + the R/H structures (qid prefix = metric IK14) outside stage-A fold k
    import hashlib
    def struct_fold(structs, folds=5, fold_seed=0):   # identical to train_ranker_utils.struct_fold (this script imports nothing from src)
        return np.array([int(hashlib.md5(f'{fold_seed}:{x}'.encode()).hexdigest()[:8], 16) % folds for x in structs], dtype=np.int64)
    _rh = ~ds.split.isin(args.train_splits.split(',')).values
    _uk = pd.unique(ds.ik14.values[_rh])
    _fk = ds.ik14.map(dict(zip(_uk, struct_fold(_uk, args.kfolds, 0)))).values
    tr_mask = tr_mask | (_rh & (_fk != args.kfold))
    FOLD_OK = _rh & (_fk == args.kfold)
    print(f'k-fold encoder {args.kfold}/{args.kfolds}: + {int((_rh & (_fk != args.kfold)).sum())} R/H spectra; panels on fold-{args.kfold} '
          f'structures only', flush=True)
tr_idx = np.flatnonzero(tr_mask)
# sampling weight ~ 1/sqrt(#spectra of structure) to limit domination by heavily replicated compounds
cnt = ds.struct_row.map(ds.struct_row[tr_mask].value_counts()).values
w = np.where(tr_mask, 1.0 / np.sqrt(np.maximum(cnt, 1)), 0.0)[tr_idx]
in_coc_struct = pd.read_parquet(f'{W}/splits.parquet').in_coc
is_np = ds.ik14.map(in_coc_struct).fillna(False).values[tr_idx]
w = w * np.where(is_np, args.np_weight, 1.0) * np.where(ds.lib.values[tr_idx] != 'enveda-180', args.nonenv_weight, 1.0)
w = w / w.sum()
print('train spectra', len(tr_idx), 'structures', ds.struct_row[tr_mask].nunique(), flush=True)

COLS = dict(adduct=ds.adduct_id.values.astype(np.int64), pos=ds.pos.values.astype(np.int64), instr=ds.instr_id.values.astype(np.int64),
            ce_min=np.nan_to_num(ds.ce_min.values, nan=-1.0).astype(np.float32), ce_max=np.nan_to_num(ds.ce_max.values, nan=-1.0).astype(np.float32),
            ce_n=ds.ce_n.values.astype(np.float32), prec=ds.prec_mz.values.astype(np.float64), srow=ds.struct_row.values.astype(np.int64))


def make_batch(rows, train=True):
    n = PN[rows]
    L = int(n.max())
    mz = PMZ[rows, :L].copy(); it = PIT[rows, :L].astype(np.float32)
    mask = np.arange(L)[None, :] < n[:, None]
    if train:
        # augment: random peak dropout (keep base peak), m/z jitter (+-3 ppm), intensity jitter
        drop = (np.random.rand(*mask.shape) < np.random.uniform(0, 0.25, size=(len(rows), 1))) & (it < 0.999)
        mask = mask & ~drop
        mz = mz * (1 + np.random.normal(0, 1.5e-6, size=mz.shape))
        it = it * np.exp(np.random.normal(0, 0.15, size=it.shape)).astype(np.float32)
    b = {k: torch.from_numpy(v[rows]) for k, v in COLS.items()}
    if train and args.instr_dropout > 0:
        b['instr'] = torch.where(torch.rand(len(rows)) < args.instr_dropout, torch.full_like(b['instr'], UNK_INS), b['instr'])
    b['mz'] = torch.from_numpy(mz); b['it'] = torch.from_numpy(it); b['mask'] = torch.from_numpy(mask)
    return {k: v.to(dev, non_blocking=True) for k, v in b.items()}


# ---------------- model ----------------
NF = 64
LAM = torch.tensor(np.power(10.0, np.linspace(-3.0, 3.2, NF)), dtype=torch.float64, device=dev)


def sinus(x):  # x float64 [...] -> [..., 2*NF] float32, phase computed in float64
    ph = torch.remainder(x.unsqueeze(-1) / LAM, 1.0) * (2 * math.pi)
    return torch.cat([torch.sin(ph), torch.cos(ph)], -1).float()


class SpecEncoder(nn.Module):
    def __init__(self, d, L, H):
        super().__init__()
        self.peak_in = nn.Sequential(nn.Linear(4 * NF + 4, d), nn.GELU(), nn.Linear(d, d))
        self.add_emb = nn.Embedding(N_ADD, d); self.ins_emb = nn.Embedding(N_INS, d); self.pol_emb = nn.Embedding(2, d)
        self.cls_in = nn.Sequential(nn.Linear(2 * NF + 4, d), nn.GELU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, H, 4 * d, dropout=0.1, activation='gelu', batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, L, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.fp_head = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, N_FP))
        self.z_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 512))

    def forward(self, b):
        mz, it, mask, prec = b['mz'], b['it'], b['mask'], b['prec']
        nl = prec.unsqueeze(1) - mz
        itf = torch.stack([it, it.clamp_min(0).sqrt(), torch.log(it.clamp_min(1e-4)), (nl.abs() < 0.02).float()], -1)
        x = self.peak_in(torch.cat([sinus(mz), sinus(nl), itf], -1))
        ce = torch.stack([b['ce_min'] / 100, b['ce_max'] / 100, b['ce_n'] / 4, (b['ce_min'] < 0).float()], -1)
        c = self.cls_in(torch.cat([sinus(prec), ce], -1)) + self.add_emb(b['adduct']) + self.ins_emb(b['instr']) + self.pol_emb(b['pos'])
        x = torch.cat([c.unsqueeze(1), x], 1)
        pad = torch.cat([torch.zeros_like(mask[:, :1]), ~mask], 1)
        h = self.norm(self.tf(x, src_key_padding_mask=pad))[:, 0]
        return self.fp_head(h), F.normalize(self.z_head(h).float(), dim=-1)


class MolEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_FP, 1024), nn.GELU(), nn.Dropout(0.1), nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, 512))

    def forward(self, fp):
        return F.normalize(self.net(fp.float()).float(), dim=-1)


enc = SpecEncoder(args.d, args.layers, args.heads).to(dev)
mol = MolEncoder().to(dev)
params = list(enc.parameters()) + list(mol.parameters())
print('params (M):', sum(p.numel() for p in params) / 1e6, flush=True)
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
steps_per_epoch = args.spe // args.bs
total = steps_per_epoch * args.epochs
warm = min(2000, total // 20)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))


def loss_fn(b, train=True):
    logits, z = enc(b)
    srow = b['srow']
    fp_true = unpack(fp_packed[srow]).float()
    bce = F.binary_cross_entropy_with_logits(logits.float(), fp_true)
    m_pos = mol(fp_true)
    B = len(srow)
    # hard negatives: K random same-formula PubChem isomers per anchor (fallback: random pool rows)
    st = torch.from_numpy(s_hn_start).to(dev)[srow]; en = torch.from_numpy(s_hn_end).to(dev)[srow]
    has = st >= 0
    r = torch.rand(B, args.hn, device=dev)
    idx = torch.where(has.unsqueeze(1), st.unsqueeze(1) + (r * (en - st).unsqueeze(1).float()).long(),
                      (r * hn_packed.shape[0]).long())
    hn_p = hn_packed[idx.reshape(-1)]
    same = (hn_p.view(B, args.hn, -1) == fp_packed[srow].unsqueeze(1)).all(-1)  # identical fp -> not a negative
    if args.hn_mask_ik:   # same molecule drawn differently (tautomer/charge) -> not a negative either
        hh = hn_hash[idx]
        same = same | (hh == rep_h[srow].unsqueeze(1)) | (hh == rep_mh[srow].unsqueeze(1))
    m_hn = mol(unpack(hn_p).float()).view(B, args.hn, -1)
    l_in = z @ m_pos.T / args.tau
    dup = (srow.unsqueeze(0) == srow.unsqueeze(1)) & ~torch.eye(B, dtype=torch.bool, device=dev)
    l_in = l_in.masked_fill(dup, -1e4)
    l_hn = torch.einsum('bd,bkd->bk', z, m_hn) / args.tau
    l_hn = l_hn.masked_fill(same, -1e4)
    con = F.cross_entropy(torch.cat([l_in, l_hn], 1), torch.arange(B, device=dev))
    return bce, con


# ---------------- eval: isomer panels on holdouts ----------------
def _encode(b, policy):
    """Encoder outputs under an instrument policy: 'given' = the spectrum's own token (0 = timsTOF for H_np/H_e180), 'avg12' = mean
    logits / summed and renormalised embeddings of the orbitrap (1) and qtof (2) tokens, as encoder_model.encode_spectra (CV + test)."""
    if policy == 'given':
        return enc(b)
    lgs, zs = [], []
    for t in (1, 2):
        lg, z = enc(dict(b, instr=torch.full_like(b['instr'], t)))
        lgs.append(lg.float()); zs.append(z.float())
    return torch.stack(lgs).mean(0), F.normalize(torch.stack(zs).sum(0), dim=-1)


def eval_panels(policies=('avg12', 'given')):
    """Isomer panels on the holdouts: truth vs up to 63 never-trained same-formula PubChem isomers (eval half of hn2), mean over the
    structure's spectra. Per policy: MRR / top-1 of ll, z and their combination, plus ll / z MRR of exposed and unexposed truths."""
    enc.eval(); mol.eval()
    res = {}
    rng = np.random.default_rng(0)
    for split in ['H_np', 'H_coc', 'H_e180']:
        rows = np.flatnonzero((ds.split == split).values & ds.adduct_id.isin(range(10)).values & FOLD_OK)
        if split == 'H_np':
            rows = rows[ds.lib.values[rows] == 'enveda-np-examples']
        if len(rows) > args.eval_cap:
            rows = np.sort(rng.choice(rows, args.eval_cap, replace=False))
        srows = ds.struct_row.values[rows]
        for pol in policies:
            lls, zs = [], []
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                for i in range(0, len(rows), 1024):
                    b = make_batch(rows[i:i + 1024], train=False)
                    lg, z = _encode(b, pol)
                    lls.append(F.logsigmoid(lg.float()).cpu()); zs.append(z.float().cpu())
            lp = torch.cat(lls); zz = torch.cat(zs)
            acc = {k: [] for k in ('ll', 'z', 'c')}; expo = []
            for s in np.unique(srows):
                sel = np.flatnonzero(srows == s)
                st, en = e_hn_start[s], e_hn_end[s]
                if st < 0 or en - st < 5:
                    continue
                cand = ev_packed[st:min(en, st + 63)]
                keep = ~(cand == fp_packed[s]).all(-1)
                if args.hn_mask_ik:
                    hh = ev_hash[st:min(en, st + 63)]
                    keep = keep & (hh != rep_h[s]) & (hh != rep_mh[s])
                cand = torch.cat([fp_packed[s:s + 1], cand[keep]])
                fpc = unpack(cand).float()
                with torch.no_grad():
                    lpp = lp[sel].to(dev); lpn = torch.log1p(-lpp.exp().clamp(max=1 - 1e-6))
                    ll = (fpc @ lpp.T + (1 - fpc) @ lpn.T).mean(1)  # mean over spectra
                    zc = mol(fpc)
                    cz = (zc @ zz[sel].to(dev).T).mean(1)
                    comb = ll / ll.std().clamp_min(1e-6) + cz / cz.std().clamp_min(1e-6)
                for sc, nm in [(ll, 'll'), (cz, 'z'), (comb, 'c')]:
                    acc[nm].append(int((sc > sc[0]).sum().item()) + 1)
                expo.append(bool(EXPOSED[s]))
            n = len(expo); ex = np.array(expo, bool)
            r = {'n': n, 'n_exposed': int(ex.sum())}
            for nm in ('ll', 'z', 'c'):
                rk = np.array(acc[nm], float)
                r[f'top1_{nm}'] = float((rk == 1).mean()) if n else 0.0
                r[f'mrr_{nm}'] = float((1 / rk).mean()) if n else 0.0
                if nm != 'c':
                    r[f'mrr_{nm}_exp'] = float((1 / rk[ex]).mean()) if ex.any() else float('nan')
                    r[f'mrr_{nm}_unexp'] = float((1 / rk[~ex]).mean()) if (~ex).any() else float('nan')
            res[f'{split}:{pol}'] = r
    enc.train(); mol.train()
    return res


if args.eval_ckpt:
    ck = torch.load(args.eval_ckpt, map_location='cpu', weights_only=False)
    enc.load_state_dict(ck['enc']); mol.load_state_dict(ck['mol'])
    print('EVAL', args.eval_ckpt, json.dumps({k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in eval_panels().items()}), flush=True)
    raise SystemExit
step = 0
t0 = time.time()
for ep in range(args.epochs):
    order = np.random.choice(tr_idx, size=steps_per_epoch * args.bs, replace=True, p=w)
    tb = tc = 0.0
    for it_ in range(steps_per_epoch):
        rows = np.sort(order[it_ * args.bs:(it_ + 1) * args.bs])
        b = make_batch(rows)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            bce, con = loss_fn(b)
            loss = bce * 100 + args.w_con * con
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step(); step += 1
        tb += bce.item(); tc += con.item()
        if (it_ + 1) % 500 == 0:
            print(f'ep {ep} it {it_+1}/{steps_per_epoch} bce {tb/500*100:.4f} con {tc/500:.4f} lr {sched.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s', flush=True)
            tb = tc = 0.0
    r = eval_panels()
    print(f'=== epoch {ep} eval:', json.dumps({k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in r.items()}), flush=True)
    ck = {'enc': enc.state_dict(), 'mol': mol.state_dict(), 'args': vars(args), 'epoch': ep, 'eval': r, 'n_ins': N_INS}
    torch.save(ck, f'{args.out}/model_ep{ep}.pt')   # every epoch: the heads peak at different epochs (epoch choice / snapshot averaging)
    torch.save(ck, f'{args.out}/model.pt')
print('done', time.time() - t0)
