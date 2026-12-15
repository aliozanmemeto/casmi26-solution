"""In-process ICEBERG scoring (ms-pred ICEBERG, MassSpecGym weights: gen + inten_contr) for candidate lists, shared by CV feature
building and inference. Needs ext/dgl_full (pure-PyTorch DGL replacement) and ms-pred src on sys.path. ICEBERG was trained on
[M+H]+ and [M+Na]+ only, so other adducts get no score. Predicted peaks are coalesced into GLACIER's 0.01-Da training bins and the
collision energies of a stepped spectrum are averaged before comparison with the observed spectrum (entropy similarity)."""
import numpy as np, torch

ICE_ADDUCTS = ('[M+H]+', '[M+Na]+')
ICE_COLS = ['ice_ent', 'ice_max', 'ice_n']
ICE_SCORING = 'ice-msg-coalesce-v1'   # recorded with ICEBERG features; inference refuses rankers trained on another version
BIN_SCALE = 149999 / 1500.0
MAX_HEAVY = 64


def coalesce(mz, w):
    if len(mz) == 0:
        return mz, w
    b = np.floor(mz * BIN_SCALE).astype(np.int64)
    o = np.argsort(b, kind='stable'); b, mz, w = b[o], mz[o], w[o]
    _, st = np.unique(b, return_index=True)
    return mz[st], np.maximum.reduceat(w, st)


class IcebergScorer:
    def __init__(self, gen_ckpt, inten_ckpt, dev='cuda', batch_size=64, instrument='QTOF', max_nodes=100):
        import pathlib
        torch.serialization.add_safe_globals([(pathlib.PosixPath, 'pathlib.PosixPath')])   # path objects stored in the checkpoints
        from ms_pred.iceberg import joint_model
        self.model = joint_model.JointModel.from_checkpoints(gen_ckpt, inten_ckpt).to(dev).eval()
        self.dev, self.bs, self.instrument, self.max_nodes = dev, batch_size, instrument, max_nodes

    @staticmethod
    def supported(smi):
        from rdkit import Chem
        m = Chem.MolFromSmiles(smi)
        return m is not None and 2 <= m.GetNumHeavyAtoms() <= MAX_HEAVY and '.' not in smi

    def predict(self, entries):
        """entries: (key, smiles, ce, adduct, precursor_mz). Returns {key: (mz, w)} coalesced, intensities summing to 1 per prediction."""
        out = {}
        ok = [e for e in entries if e[3] in ICE_ADDUCTS]
        for b0 in range(0, len(ok), self.bs):
            bb = ok[b0:b0 + self.bs]
            try:
                with torch.no_grad():
                    res = self.model.predict_mol([e[1] for e in bb], collision_eng=[float(e[2]) for e in bb], precursor_mz=[float(e[4]) for e in bb],
                                                 adduct=[e[3] for e in bb], threshold=0.0, device=self.dev, max_nodes=self.max_nodes,
                                                 instrument=[self.instrument] * len(bb), binned_out=False)
                specs = res['spec']
            except Exception:   # one molecule must not cost the batch: retry singly
                specs = []
                for e in bb:
                    try:
                        with torch.no_grad():
                            r1 = self.model.predict_mol([e[1]], collision_eng=[float(e[2])], precursor_mz=[float(e[4])], adduct=[e[3]], threshold=0.0,
                                                        device=self.dev, max_nodes=self.max_nodes, instrument=[self.instrument], binned_out=False)
                        specs.append(r1['spec'][0])
                    except Exception:
                        specs.append(None)
            for e, spec in zip(bb, specs):
                if spec is None:
                    continue
                spec = spec.detach().cpu().numpy().astype(np.float64)
                mz, w = coalesce(spec[:, 0], np.clip(spec[:, 1], 0, None))
                if w.sum() > 0:
                    out[e[0]] = (mz, w / w.sum())
        return out

    def entries_for(self, qkey, spectra, smiles):
        ents = []
        for si, s in enumerate(spectra):
            if s['adduct'] not in ICE_ADDUCTS:
                continue
            for ci, smi in enumerate(smiles):
                if not self.supported(smi):
                    continue
                for ce in (s.get('ce') or [30.0]):
                    ents.append((f'{qkey}|{si}|{ci}|{float(ce)}', smi, ce, s['adduct'], s['prec']))
        return ents

    @staticmethod
    def features(qkey, spectra, n_cand, pred):
        """Per candidate: mean / max entropy similarity over scorable spectra (energies of a stepped spectrum averaged), n scored."""
        from specsim import entropy_sim
        S = np.full((n_cand, len(spectra)), np.nan)
        for si, s in enumerate(spectra):
            if s['adduct'] not in ICE_ADDUCTS:
                continue
            keep = s['it'] >= 0.005
            qmz = np.asarray(s['mz'])[keep]; qi = np.asarray(s['it'])[keep].astype(np.float64)
            for ci in range(n_cand):
                parts = [pred.get(f'{qkey}|{si}|{ci}|{float(ce)}') for ce in (s.get('ce') or [30.0])]
                parts = [p for p in parts if p is not None]
                if not parts:
                    continue
                if len(parts) == 1:
                    m, w = parts[0]
                else:
                    m, w = coalesce(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]) / len(parts))
                S[ci, si] = entropy_sim(qmz, qi, m, w, 0.01) if w.sum() > 0 else 0.0
        f = np.zeros((n_cand, len(ICE_COLS)), np.float32)
        if np.isfinite(S).any():
            f[:, 0] = np.nan_to_num(np.nanmean(S, 1)); f[:, 1] = np.nan_to_num(np.nanmax(S, 1)); f[:, 2] = np.isfinite(S).sum(1)
        return f
