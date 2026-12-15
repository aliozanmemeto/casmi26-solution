"""In-process GLACIER scoring for candidate shortlists (needs ms-pred src + dgl stub on sys.path).
Off-the-shelf MassSpecGym checkpoint is trained only on [M+H]+ / [M+Na]+; other positive adducts are mapped to a proxy."""
import numpy as np, torch
from torch.utils.data import DataLoader

PROXY = {'[M+H]+': '[M+H]+', '[M+Na]+': '[M+Na]+', '[M+NH4]+': '[M+H]+', '[M-H2O+H]+': '[M+H]+', '[M-2H2O+H]+': '[M+H]+',
         '[M+K]+': '[M+Na]+'}
# fine-tuned checkpoint: every test adduct is modelled directly (ms-pred spells two of them differently)
MAX_HEAVY = 64
ORGANIC = {'C', 'H', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I', 'B', 'Si', 'Se', 'As'}   # metals can crash the fragment engine   # GLACIER fragment enumeration can need >10 GB per worker on some larger molecules; skip those
ALL_ADDUCTS = {'[M+H]+': '[M+H]+', '[M+NH4]+': '[M+NH4]+', '[M-H2O+H]+': '[M-H2O+H]+', '[M-2H2O+H]+': '[M-H4O2+H]+', '[M+Na]+': '[M+Na]+',
               '[M+K]+': '[M+K]+', '[M-H]-': '[M-H]-', '[M-H2O-H]-': '[M-H2O-H]-', '[M+CH2O2-H]-': '[M+CHO2]-', '[M+Cl]-': '[M+Cl]-'}


# GLACIER's training loss (ms_pred glacier joint_model.cos_loss_sparse) max-pools predicted rows into num_bins=150000 bins over
# upper_limit=1500 Da: bin = floor(mz * (num_bins - 1) / upper_limit) + 1. Scoring the raw top-100 rows instead counts ~40% duplicate
# rows in the norm. Coalescing raised GLACIER single-channel MRR by +0.021 (sqrt-cosine) / +0.027 (entropy), paired on 1,500 C2 queries.
BIN_SCALE = 149999 / 1500.0
GLACIER_SCORING = 'coalesce-multice-v2'   # recorded with GLACIER features; inference refuses rankers trained on another version
# v2 (2026-10-25): + gl_ents = entropy(sqrt observed, prediction) - GLACIER is trained on sqrt intensities; forward-model harness:
# +0.002 overall (n.s.), +0.028 on negative-only queries single-channel; stage B decides how to use it.


def coalesce(m, w):
    """Max-pool predicted peaks per GLACIER training bin; returns m/z-sorted (m/z of the strongest row, pooled intensity)."""
    m = np.asarray(m, np.float64); w = np.asarray(w, np.float64)
    if not len(m):
        return m, w
    b = np.floor(m * BIN_SCALE).astype(np.int64) + 1
    o = np.lexsort((-w, b)); b, m, w = b[o], m[o], w[o]
    first = np.r_[True, b[1:] != b[:-1]]
    return m[first], w[first]


def merge_avg(parts):
    """Average per-bin intensities of coalesced spectra (bins missing from a part count as 0); m/z of the strongest row per bin.
    A stepped-energy acquisition is the mixture of its single-energy spectra (+0.023..0.028 MRR on stepped queries)."""
    m = np.concatenate([p[0] for p in parts]); w = np.concatenate([p[1] for p in parts])
    b = np.floor(m * BIN_SCALE).astype(np.int64) + 1
    o = np.lexsort((-w, b)); b, m, w = b[o], m[o], w[o]
    first = np.flatnonzero(np.r_[True, b[1:] != b[:-1]])
    return m[first], np.add.reduceat(w, first) / len(parts)


class GlacierScorer:
    def __init__(self, ckpt, dev='cuda', workers=4, batch_size=64, instrument='QTOF', proxy=PROXY):
        from ms_pred.glacier import joint_model, dataset as gds
        import ms_pred.glacier.predict_smis_joint as ps
        self.ps = ps
        self.model = joint_model.JointModel.load_from_checkpoint(ckpt, map_location='cpu')
        self.model.eval(); self.model.freeze()
        self.tp = gds.TreeProcessor(pe_embed_k=self.model.pe_embed_k, root_encode='graphormer', embed_elem_group=self.model.embed_elem_group,
                                    multi_hop_max_dist=self.model.multi_hop_max_dist)
        self.dev, self.workers, self.bs, self.instrument, self.proxy = dev, workers, batch_size, instrument, proxy
        self._on_dev = False

    def predict(self, entries):
        """entries: list of (smiles, key, ce, adduct). Returns {key: (mz, inten)}."""
        ents = [(s, k, float(ce), a, self.instrument, 'x') for s, k, ce, a in entries]
        if not ents:
            return {}
        ds = self.ps.GraphormerFeatDataset(ents, tree_processor=self.tp, sort_for_batching=True, feat_cache_size=128)
        kw = dict(batch_size=self.bs, num_workers=self.workers, collate_fn=self.ps.collate_predict, shuffle=False)
        if self.workers > 0:
            kw.update(multiprocessing_context='fork', prefetch_factor=4)
        it = iter(DataLoader(ds, **kw))
        if not self._on_dev:
            self.model = self.model.to(self.dev); self._on_dev = True
        out = {}
        with torch.inference_mode():
            for batch in it:
                batch = self.ps._batch_to_device(batch, self.dev)
                res = self.model.predict_inten_frag_batch_sparse(batch, 100)
                m, v, c = res['masses'], res['intens'], res['counts']
                m = m.cpu().numpy() if torch.is_tensor(m) else np.asarray(m)
                v = v.cpu().numpy() if torch.is_tensor(v) else np.asarray(v)
                for i, nm in enumerate(batch['pred_names']):
                    n = int(c[i]); out[nm] = (m[i, :n].astype(np.float64), v[i, :n].astype(np.float64))
        return out

    _ok_cache = {}

    def supported(self, smi):
        """GLACIER's fragment engine only handles its element table and <=100 heavy atoms."""
        r = self._ok_cache.get(smi)
        if r is None:
            from rdkit import Chem
            from ms_pred.common import chem_utils
            m = Chem.MolFromSmiles(smi)
            r = m is not None and m.GetNumAtoms() <= MAX_HEAVY and all(
                a.GetSymbol() in ORGANIC and a.GetSymbol() in chem_utils.ELEMENT_TO_MASS and a.GetIsotope() == 0 for a in m.GetAtoms())
            self._ok_cache[smi] = r
        return r

    def entries_for(self, qkey, spectra, smiles):
        ents = []
        for si, s in enumerate(spectra):
            a = self.proxy.get(s['adduct'])
            if a is None:
                continue
            ces = s.get('ce') or [30.0]
            for ci, smi in enumerate(smiles):
                if not self.supported(smi):
                    continue
                for ce in ces:
                    ents.append((smi, f'{qkey}|{si}|{ci}|{float(ce)}', ce, a))
        return ents

    @staticmethod
    def features(qkey, spectra, n_cand, pred, proxy=PROXY):
        """Per candidate (columns of GL_COLS): mean/max sqrt-intensity cosine over scorable spectra, n scored, exact-adduct-only
        mean (exact = spectrum adduct modelled natively; always true in ALL_ADDUCTS mode), then means over spectra of: raw-intensity
        cosine, entropy similarity, fraction of observed intensity explained by predicted peaks, fraction of predicted intensity
        matched, and the best single-collision-energy cosine."""
        from specsim import cosine_greedy, entropy_sim, match_fracs
        S = np.full((len(GL_COLS) - 4 + 1, n_cand, len(spectra)), np.nan)   # [sqrt-cos, raw-cos, ent, rec, prec, ce-best, ent-sqrt-q]
        exact = np.zeros(len(spectra), bool)
        for si, s in enumerate(spectra):
            a = proxy.get(s['adduct'])
            if a is None:
                continue
            exact[si] = (a == s['adduct']) or (proxy is ALL_ADDUCTS)
            keep = s['it'] >= 0.005
            qmz = np.asarray(s['mz'])[keep]; qi = np.asarray(s['it'])[keep].astype(np.float64); qw = np.sqrt(qi)
            ces = s.get('ce') or [30.0]
            for ci in range(n_cand):
                parts, ceb = [], 0.0
                for ce in ces:
                    r = pred.get(f'{qkey}|{si}|{ci}|{float(ce)}')
                    if r is not None:
                        mc, wc = coalesce(r[0], np.clip(r[1], 0, None))   # as in GLACIER training: one row per 0.01-Da bin
                        parts.append((mc, wc))
                        ceb = max(ceb, cosine_greedy(qmz, qw, mc, np.sqrt(wc), 0.01)[0])
                if not parts:
                    continue
                m, w = parts[0] if len(parts) == 1 else merge_avg(parts)   # stepped spectrum = average of its energies
                S[0, ci, si] = cosine_greedy(qmz, qw, m, np.sqrt(w), 0.01)[0]
                S[1, ci, si] = cosine_greedy(qmz, qi, m, w, 0.01)[0]
                S[2, ci, si] = entropy_sim(qmz, qi, m, w, 0.01) if w.sum() > 0 else 0.0
                S[3, ci, si], S[4, ci, si] = match_fracs(qmz, qi, m, w, 0.01)
                S[5, ci, si] = ceb
                S[6, ci, si] = entropy_sim(qmz, qw, m, w, 0.01) if w.sum() > 0 else 0.0
        f = np.zeros((n_cand, len(GL_COLS)), np.float32)
        cos = S[0]
        if np.isfinite(cos).any():
            f[:, 0] = np.nan_to_num(np.nanmean(cos, 1)); f[:, 1] = np.nan_to_num(np.nanmax(cos, 1))
            f[:, 2] = np.isfinite(cos).sum(1)
            ce_ = cos[:, exact] if exact.any() else np.full((n_cand, 1), np.nan)
            f[:, 3] = np.nan_to_num(np.nanmean(ce_, 1)) if np.isfinite(ce_).any() else 0.0
            for j in range(1, S.shape[0]):
                f[:, 3 + j] = np.nan_to_num(np.nanmean(S[j], 1))
        return f


GL_COLS = ['gl_mean', 'gl_max', 'gl_n', 'gl_exact', 'gl_raw', 'gl_ent', 'gl_rec', 'gl_prec', 'gl_ceb', 'gl_ents']


def add_derived(top):
    """Within-query relative GLACIER features (shared by training and inference)."""
    for c in ['gl_mean', 'gl_max']:
        v = top[c].values
        top[c + '_gap'] = v - v.max()
        vv = np.where(np.isnan(v), -np.inf, v); srt = np.sort(vv)
        top[c + '_rk'] = (len(v) - np.searchsorted(srt, vv, side='right')) / max(len(v), 1)   # tie-aware
    if 'formula_id' in top:   # GLACIER is most informative between same-formula isomers
        top['gl_mean_fgap'] = top['gl_mean'].values - top.groupby('formula_id')['gl_mean'].transform('max').values
    return top
