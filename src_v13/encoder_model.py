"""Spectrum encoder / molecule encoder definitions (state-dict compatible with train_encoder.py) + inference helpers."""
import math, os
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

N_FP = 4096 + 2048 + 167
NF = 64


class Sinus(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('lam', torch.tensor(np.power(10.0, np.linspace(-3.0, 3.2, NF)), dtype=torch.float64), persistent=False)

    def forward(self, x):
        ph = torch.remainder(x.unsqueeze(-1) / self.lam, 1.0) * (2 * math.pi)
        return torch.cat([torch.sin(ph), torch.cos(ph)], -1).float()


class SpecEncoder(nn.Module):
    def __init__(self, d, L, H, n_add, n_ins):
        super().__init__()
        self.sinus = Sinus()
        self.peak_in = nn.Sequential(nn.Linear(4 * NF + 4, d), nn.GELU(), nn.Linear(d, d))
        self.add_emb = nn.Embedding(n_add, d); self.ins_emb = nn.Embedding(n_ins, d); self.pol_emb = nn.Embedding(2, d)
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
        x = self.peak_in(torch.cat([self.sinus(mz), self.sinus(nl), itf], -1))
        ce = torch.stack([b['ce_min'] / 100, b['ce_max'] / 100, b['ce_n'] / 4, (b['ce_min'] < 0).float()], -1)
        c = self.cls_in(torch.cat([self.sinus(prec), ce], -1)) + self.add_emb(b['adduct']) + self.ins_emb(b['instr']) + self.pol_emb(b['pos'])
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


def load_encoder(path, n_add, n_ins, dev='cuda'):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    a = ck['args']
    # models trained with --instr_dropout carry an extra 'unknown instrument' token: the table size comes from the weights themselves
    n_ins = int(ck['enc']['ins_emb.weight'].shape[0]) if 'ins_emb.weight' in ck['enc'] else ck.get('n_ins', n_ins)
    enc = SpecEncoder(a['d'], a['layers'], a['heads'], n_add, n_ins)
    sd = {k: v for k, v in ck['enc'].items()}
    missing, unexpected = enc.load_state_dict(sd, strict=False)
    assert not [m for m in missing if not m.startswith('sinus')], missing
    mol = MolEncoder(); mol.load_state_dict(ck['mol'])
    return enc.to(dev).eval(), mol.to(dev).eval()


def batch_from_peaks(spectra, dev='cuda'):
    """spectra: list of dicts with mz (float64 array), it (float array, rel), prec, adduct_id, pos, instr_id, ce_min, ce_max, ce_n."""
    L = max(1, max(len(s['mz']) for s in spectra))
    B = len(spectra)
    mz = np.zeros((B, L)); it = np.zeros((B, L), np.float32); mask = np.zeros((B, L), bool)
    for i, s in enumerate(spectra):
        n = len(s['mz']); mz[i, :n] = s['mz']; it[i, :n] = s['it']; mask[i, :n] = True
    t = lambda k, dt: torch.tensor([s[k] for s in spectra], dtype=dt, device=dev)
    return {'mz': torch.from_numpy(mz).to(dev), 'it': torch.from_numpy(it).to(dev), 'mask': torch.from_numpy(mask).to(dev),
            'prec': t('prec', torch.float64), 'adduct': t('adduct_id', torch.long), 'pos': t('pos', torch.long), 'instr': t('instr_id', torch.long),
            'ce_min': t('ce_min', torch.float32), 'ce_max': t('ce_max', torch.float32), 'ce_n': t('ce_n', torch.float32)}


# The timsTOF token (0) was learned almost only from enveda-180 (drug-like screening library) and acts as a chemistry prior that
# halves encoder accuracy on natural products (paired single-channel MRR +0.13..0.22 for avg(1, 2) on H_np/H_coc/R_nl).
# The same policy is applied to CV queries and test spectra so that rankers see test-like encoder features.
INSTR_POLICY = os.environ.get('CASMI_INSTR_POLICY', 'avg12')


def encode_spectra(enc, spectra, dev='cuda'):
    """Encoder forward under INSTR_POLICY. 'given': each spectrum's instr_id; 'avg12': mean of the orbitrap (1) and qtof (2) token
    predictions for every spectrum (logits averaged, embeddings summed and renormalised); an integer string: that token."""
    if INSTR_POLICY == 'given':
        return enc(batch_from_peaks(spectra, dev))
    toks = [1, 2] if INSTR_POLICY == 'avg12' else [int(INSTR_POLICY)]
    lgs, zs = [], []
    for t in toks:
        lg, z = enc(batch_from_peaks([dict(s, instr_id=t) for s in spectra], dev))
        lgs.append(lg.float()); zs.append(z.float())
    return torch.stack(lgs).mean(0), F.normalize(torch.stack(zs).sum(0), dim=-1)
