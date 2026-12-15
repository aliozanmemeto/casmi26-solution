"""Minimal inference port of the DreaMS spectrum-embedding model (Bushuiev et al., Nat. Biotechnol. 2025; code MIT,
github.com/pluskal-lab/DreaMS; weights CC BY 4.0, Zenodo 10997887 `embedding_model.ckpt`).
Architecture constants are the ones stored in the released checkpoints: 7-layer pre-norm transformer (d=1024 = 44 peak +
980 Fourier dims, 8 heads, no attention biases, m/z-difference attention bias), input = [precursor (m/z, 1.1)] + top-100 peaks
with base-peak-relative intensities; the embedding is a linear projection of the precursor token.
Quirks of the original kept on purpose: padding masks attention *rows* (padded queries), not keys."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

N_PEAKS, MAX_MZ, PREC_INTENS = 100, 1000.0, 1.1
D_FOURIER, D_PEAK, N_LAYERS, N_HEADS = 980, 44, 7, 8
D_MODEL = D_FOURIER + D_PEAK


class _FF(nn.Module):
    """dreams FeedForward with act_last=True: Linear, [Dropout], ReLU per layer (dropout is a no-op at inference)."""

    def __init__(self, dims):
        super().__init__()
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i != len(dims) - 2:
                layers.append(nn.Dropout(0.0))
            layers.append(nn.ReLU())
        self.ff = nn.Sequential(*layers)

    def forward(self, x):
        return self.ff(x)


class _Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(torch.empty(4 * D_MODEL, D_MODEL))

    def forward(self, x, pad, bias):
        b, n, d = x.shape
        hd = d // N_HEADS
        q, k, v = F.linear(x, self.weights[:3 * d]).chunk(3, dim=-1)
        q, k, v = (t.reshape(b, n, N_HEADS, hd).transpose(1, 2) for t in (q, k, v))
        att = (q @ k.transpose(-2, -1)) * hd ** -0.5 + bias
        att = att.masked_fill(pad[:, None, :, None], -1e9)
        out = (att.softmax(-1) @ v).transpose(1, 2).reshape(b, n, d)
        return F.linear(out, self.weights[3 * d:])


class _FFN(nn.Module):
    def __init__(self):
        super().__init__()
        self.in_proj = nn.Linear(D_MODEL, 4 * D_MODEL, bias=False)
        self.out_proj = nn.Linear(4 * D_MODEL, D_MODEL, bias=False)

    def forward(self, x):
        return self.out_proj(F.relu(self.in_proj(x)))


class DreamsEmbedder(nn.Module):
    def __init__(self, n_freqs=5997):
        super().__init__()
        self.fourier_b = nn.Parameter(torch.zeros(1, n_freqs), requires_grad=False)
        self.ff_fourier = _FF([2 * n_freqs, 512, 512, 512, 512, D_FOURIER])
        self.ff_peak = _FF([2, D_PEAK])
        self.atts = nn.ModuleList([_Attn() for _ in range(N_LAYERS)])
        self.ffs = nn.ModuleList([_FFN() for _ in range(N_LAYERS)])
        self.scales = nn.ModuleList([nn.LayerNorm(D_MODEL) for _ in range(2 * N_LAYERS + 1)])
        self.head = nn.Linear(D_MODEL, D_MODEL)

    def forward(self, spec):
        """spec: (b, 1 + N_PEAKS, 2) raw m/z and relative intensity (padding rows are zeros). Returns (b, 1024) embeddings."""
        pad = spec[:, :, 0] == 0
        spec = spec.float()
        peak = self.ff_peak(spec / spec.new_tensor([MAX_MZ, 1.0]))
        with torch.autocast(spec.device.type, enabled=False):   # phases reach ~3e7 rad: keep float32 as in the original
            x = 2 * torch.pi * spec[..., [0]] @ self.fourier_b.float()
            x = torch.cat([torch.cos(x), torch.sin(x)], dim=-1)
        four = self.ff_fourier(x)
        h = torch.cat([peak, four], dim=-1)
        s = four.float().sum(-1)
        bias = (s[:, :, None] - s[:, None, :])[:, None]          # graphormer m/z-difference bias (unparametrized)
        for i in range(N_LAYERS):
            h = h + self.atts[i](self.scales[2 * i](h), pad, bias)
            h = h + self.ffs[i](self.scales[2 * i + 1](h))
        h = self.scales[-1](h)
        return self.head(h[:, 0])


def load_dreams(path, device='cuda'):
    from dreams_ckpt import load_ckpt
    sd = load_ckpt(path)['state_dict']
    m = DreamsEmbedder(sd['backbone.fourier_enc.b'].shape[1])
    new = {'fourier_b': sd['backbone.fourier_enc.b'], 'head.weight': sd['head.weight'], 'head.bias': sd['head.bias']}
    for k, v in sd.items():
        if k.startswith('backbone.ff_fourier.') or k.startswith('backbone.ff_peak.'):
            new[k[len('backbone.'):]] = v
        elif k.startswith('backbone.transformer_encoder.'):
            new[k[len('backbone.transformer_encoder.'):]] = v
    m.load_state_dict(new, strict=True)
    return m.eval().to(device)


def preprocess(mz, it, prec_mz):
    """Top-100 peaks (m/z order), intensities relative to the base peak, zero padding, precursor peak prepended."""
    mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
    if len(mz) > N_PEAKS:
        keep = np.sort(np.argsort(it)[-N_PEAKS:]); mz, it = mz[keep], it[keep]
    out = np.zeros((1 + N_PEAKS, 2), np.float32)
    out[0] = (prec_mz, PREC_INTENS)
    if len(mz):
        out[1:1 + len(mz), 0] = mz
        out[1:1 + len(mz), 1] = it / it.max()
    return out
