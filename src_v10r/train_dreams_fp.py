"""Fingerprint head on frozen DreaMS embeddings: MLP(DreaMS embedding + adduct) -> 6311-bit fingerprint logits (Morgan|AtomPair|
MACCS, as fingerprints.fp_bits). Trained on library spectra of T-split structures only (H/R stay unseen for the rankers).
Output: work/dreams_fp/model.pt"""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from encoder_model import N_FP

W = 'work'
OUT = sys.argv[1] if len(sys.argv) > 1 else f'{W}/dreams_fp'
EPOCHS = int(os.environ.get('EPOCHS', '6'))
dev = 'cuda'


class DreamsFP(nn.Module):
    def __init__(self, n_add, d_in=1024, h=2048):
        super().__init__()
        self.add_emb = nn.Embedding(n_add, 32)
        self.net = nn.Sequential(nn.Linear(d_in + 32, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, h), nn.GELU(), nn.Dropout(0.1),
                                 nn.Linear(h, N_FP))

    def forward(self, e, add):
        return self.net(torch.cat([e.float(), self.add_emb(add)], -1))


def main():
    ds = pd.read_parquet(f'{W}/train_ds.parquet', columns=['struct_row', 'adduct_id', 'split'])
    n_add = len(json.load(open(f'{W}/vocab.json'))['ADDUCT_LIST'])
    E = torch.from_numpy(np.load(f'{W}/dreams_lib.npy')).to(dev)                      # (n_lib, 1024) fp16
    FPK = torch.from_numpy(np.load(f'{W}/train_struct_fp_packed.npy')).to(dev)        # (n_struct, 789) uint8
    shifts = torch.arange(7, -1, -1, device=dev, dtype=torch.uint8)
    sr = torch.from_numpy(ds.struct_row.values.astype(np.int64)).to(dev); ad = torch.from_numpy(ds.adduct_id.values.astype(np.int64)).to(dev)
    tr = np.flatnonzero(ds.split.values == 'T'); va = np.flatnonzero(ds.split.str.startswith('H').values)
    rng = np.random.default_rng(0); va = rng.choice(va, min(len(va), 50000), replace=False)
    m = DreamsFP(n_add).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = EPOCHS * (len(tr) // 4096); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.05)

    def bits(idx):
        return ((FPK[sr[idx]].unsqueeze(-1) >> shifts) & 1).reshape(len(idx), -1)[:, :N_FP].float()

    def val_loss():
        m.eval(); tot = 0.0
        with torch.no_grad():
            for c0 in range(0, len(va), 8192):
                idx = torch.from_numpy(va[c0:c0 + 8192]).to(dev)
                tot += F.binary_cross_entropy_with_logits(m(E[idx], ad[idx]), bits(idx), reduction='sum').item()
        m.train(); return tot / len(va) / N_FP
    t0 = time.time(); step = 0
    for ep in range(EPOCHS):
        perm = torch.from_numpy(rng.permutation(tr)).to(dev)
        for c0 in range(0, len(perm) - 4095, 4096):
            idx = perm[c0:c0 + 4096]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logit = m(E[idx], ad[idx])
            loss = F.binary_cross_entropy_with_logits(logit.float(), bits(idx))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); step += 1
        print(f'epoch {ep} train {loss.item():.5f} val(H) {val_loss():.5f} {time.time() - t0:.0f}s', flush=True)
    os.makedirs(OUT, exist_ok=True)
    torch.save({'state': m.state_dict(), 'n_add': n_add}, f'{OUT}/model.pt')
    print('saved', OUT)


if __name__ == '__main__':
    main()
