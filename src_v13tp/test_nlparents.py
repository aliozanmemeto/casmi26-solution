"""Neutral-loss-guided database edit parents (2026-10-26, v13 candidate). Spectrum-aware "truth produced" benchmark on CV class-2/3
truths (NP splits H_np / H_coc / R_nl, C2 queries; random --n). Parent search = genpool.db_edit_parents (signed edit windows at M - delta,
MACCS top-40 per window vs references = stage-A top-5 of the truth-removed list + top-10 hybrid analogs, Morgan re-score, simll =
z(Morgan) + z(encoder ll)), with each parent's window edit tracked. Neutral-loss support of a "+group" edit = max relative intensity over
the query spectra of peaks within tol = 15 ppm + 0.002 Da of (precursor m/z - delta(group)) (the conjugate loses the group in MS/MS).
Variants: w * support added to simll (w 0 = production), support over all "+" edits or conjugate groups only (sugars, acyls, sulfate,
prenyl); exclusion none (loose) or strict (parents with Morgan Tanimoto >= 0.7 to the truth skipped, z-scores after exclusion, as the
CV C3S lists). Reports truth produced among the products of the top --npar parents, by reach group (no library parent; reach edit is a
conjugate addition).
Usage: python test_nlparents.py [--n 150] [--npar 80]"""
import sys, os, time, argparse, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.chdir('/home/chi-pc/casmi')
os.environ.setdefault('GEN_VERSION', '2'); os.environ['GEN_DBEDIT'] = '1'
import numpy as np, pandas as pd, torch, torch.nn.functional as F
p = argparse.ArgumentParser(); p.add_argument('--n', type=int, default=150); p.add_argument('--npar', type=int, default=80)
p.add_argument('--out', default='work/nlparents_bench.parquet')
a = p.parse_args()
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog('rdApp.*')
from structdb import StructDB
import featurize as FZ
from featurize import R
R['DB'] = StructDB('work/structdb2')
import genpool as GP
import transforms as TF
import encoder_model as EM
from pipeline import prep_peaks, cand_fps
from fingerprints import maccs_bits, _morgan, mol_from_smiles
from train_ranker_utils import _split_map
V = json.load(open('work/vocab.json')); EM.INSTR_POLICY = 'avg12'
enc, mol = EM.load_encoder('work/enc_v6c/model.pt', len(V['ADDUCT_LIST']), len(V['INSTR']), 'cuda')
DS = pd.read_parquet('work/train_ds.parquet', columns=['spec_idx', 'adduct_id', 'pos', 'ce_min', 'ce_max', 'ce_n', 'prec_mz', 'instr_id'])
MZ = np.load('work/spec_mz.npy', mmap_mode='r'); IT = np.load('work/spec_int.npy', mmap_mode='r'); OFF = np.load('work/spec_off.npy', mmap_mode='r')
PN = np.load('work/cv_prec_noise.npy')
qrows = {}
for f in ['work/queries_H.parquet', 'work/queries_R.parquet']:
    qq = pd.read_parquet(f, columns=['qid', 'rows']); qrows.update({k: np.asarray(v) for k, v in zip(qq.qid, qq.rows)})


def specs(rows):
    out = []
    for r in rows:
        i = DS.spec_idx.values[r]; prec = DS.prec_mz.values[r] * (1 + PN[r] * 1e-6)
        mz, it = prep_peaks(np.asarray(MZ[OFF[i]:OFF[i + 1]]), np.asarray(IT[OFF[i]:OFF[i + 1]]), prec)
        out.append(dict(mz=mz, it=it, prec=prec, adduct_id=int(DS.adduct_id.values[r]), pos=int(DS.pos.values[r]), instr_id=int(DS.instr_id.values[r]),
                        ce_min=float(np.nan_to_num(DS.ce_min.values[r], nan=-1)), ce_max=float(np.nan_to_num(DS.ce_max.values[r], nan=-1)), ce_n=float(DS.ce_n.values[r])))
    return out


qm = _split_map()
d = pd.concat([pd.read_parquet(f'work/feat8_v9p_{t}.parquet', columns=['qid', 'cond', 'db_idx', 'label', 'smiles']) for t in ['H_C2', 'R_c2']])
d = d[d.qid.map(qm).isin(['H_np', 'H_coc', 'R_nl'])]
d = d.merge(pd.read_parquet('work/oofA_v9p_an2.parquet'), on=['qid', 'cond', 'db_idx'])
reach = pd.read_parquet('work/class3_reach_cvtruths_all.parquet')[['db_idx', 'lib1', 'db1', 'strict', 'edits_db']]
lists = pd.read_parquet('work/analog2_lists_v9.parquet').set_index(['qid', 'cond'])
rep = GP.rep_smiles()
tl = d[d.label].drop_duplicates('qid')[['qid', 'db_idx', 'smiles']].merge(reach, on='db_idx')
tl = tl.iloc[np.random.default_rng(0).permutation(len(tl))[:a.n]]
PC = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)
EDITS = [(n, s, s * dm) for n, dm in TF.DELTA.items() for s in (1, -1)] + [('H2', 1, TF.DELTA_H2), ('H2', -1, -TF.DELTA_H2)]
CONJ = {'hexosyl', 'deoxyhexosyl', 'pentosyl', 'glucuronyl', 'coumaroyl', 'caffeoyl', 'feruloyl', 'galloyl', 'benzoyl', 'sulfo', 'malonyl',
        'acetyl', 'prenyl'}
W_ = [0.0, 1.0, 2.0, 4.0]
VARIANTS = [('all', w) for w in W_[1:]] + [('conj', w) for w in W_[1:]]


def nl_support(sp, dm):
    """Max relative intensity (peaks normalised to the spectrum maximum by prep_peaks) of a peak at precursor - dm, tolerance
    15 ppm + 0.002 Da, over the query spectra; 0 if none."""
    best = 0.0
    for s in sp:
        if len(s['mz']) == 0:
            continue
        hit = np.abs(np.asarray(s['mz']) - (s['prec'] - dm)) <= s['prec'] * 15e-6 + 0.002
        if hit.any():
            best = max(best, float(np.asarray(s['it'])[hit].max()))
    return best


def parents(M, refs, enc_lp, sp, tfp):
    """All window-top parents with (smiles, Morgan-to-references, encoder ll, support_all, support_conj, Morgan-to-truth)."""
    DB = R['DB']
    rm = [m for m in (mol_from_smiles(x) for x in refs) if m is not None]
    rmac = np.stack([np.packbits(maccs_bits(m)) for m in rm]); nr = PC[rmac].sum(1)
    rmor = np.stack([_morgan.GetFingerprintAsNumPy(m).astype(bool) for m in rm])
    picked = {}
    for name, sg, dm in EDITS:
        lo, hi = DB.window(M - dm, 10.0)
        if hi <= lo:
            continue
        mac = np.asarray(DB.maccs[lo:hi])
        inter = PC[mac[:, None, :] & rmac[None, :, :]].sum(2); uni = PC[mac].sum(1)[:, None] + nr[None, :] - inter
        sim = (inter / np.maximum(uni, 1)).max(1)
        s_all = nl_support(sp, dm) if sg > 0 and name != 'H2' else 0.0
        s_conj = s_all if name in CONJ else 0.0
        for t in np.argsort(-sim, kind='stable')[:40]:
            j = lo + int(t)
            if sim[t] > picked.get(j, (-1.0,))[0]:
                picked[j] = (float(sim[t]), s_all, s_conj)
    rows = np.array(sorted(picked), np.int64)
    keep, mor, sa, sc, tt = [], [], [], [], []
    for j, smi in zip(rows, DB.smiles(rows)):
        m = mol_from_smiles(smi)
        if m is None:
            continue
        fp = _morgan.GetFingerprintAsNumPy(m).astype(bool)
        keep.append(smi); mor.append(float(((fp[None, :] & rmor).sum(1) / np.maximum((fp[None, :] | rmor).sum(1), 1)).max()))
        sa.append(picked[j][1]); sc.append(picked[j][2]); tt.append(float((fp & tfp).sum() / max((fp | tfp).sum(), 1)))
    lp, ln = enc_lp
    fps, ok = cand_fps(keep)
    bits = np.unpackbits(fps, axis=1)[:, :lp.shape[1]].astype(np.float32)
    ll = np.where(ok, (bits @ lp.T + (1 - bits) @ ln.T).mean(1), -np.inf)
    return keep, np.asarray(mor), ll, np.asarray(sa), np.asarray(sc), np.asarray(tt)


def simll(mor, ll):
    ok = np.isfinite(ll)
    zl = (ll - ll[ok].mean()) / (ll[ok].std() + 1e-6) if ok.any() else np.zeros(len(ll))
    return zl + (mor - mor.mean()) / (mor.std() + 1e-6)


res = []; t0 = time.time()
for qid, tsmi, lib1, strict, edits_db in zip(tl.qid, tl.smiles, tl.lib1, tl.strict, tl.edits_db):
    g = d[(d.qid == qid) & ~d.label].sort_values('stageA', ascending=False)
    refs = g.smiles.head(5).tolist()
    if (qid, 'C2') in lists.index:
        refs += [rep[sr] for sr in lists.loc[(qid, 'C2'), 'analog_struct_rows'][:10]]
    m = Chem.MolFromSmiles(tsmi); M = rdMolDescriptors.CalcExactMolWt(m); tk = Chem.MolToInchiKey(m)[:14]
    tfp = _morgan.GetFingerprintAsNumPy(m).astype(bool)
    sp = specs(qrows[qid])
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        lg, z = EM.encode_spectra(enc, sp, 'cuda')
    lp = F.logsigmoid(lg.float()).cpu().numpy(); ln = F.logsigmoid(-lg.float()).cpu().numpy()
    keep, mor, ll, sa, sc, tt = parents(M, refs, (lp, ln), sp, tfp)
    reach_e = [e for e in (edits_db if isinstance(edits_db, str) else '').split(';') if e]
    conj_reach = any(e[0] == '-' and e[1:] in CONJ for e in reach_e)   # truth minus a conjugate group is in the database
    rec = dict(qid=qid, lib1=bool(lib1), strict=bool(strict), conj_reach=conj_reach, n_par=len(keep),
               frac_sup_all=float((sa > 0).mean()), frac_sup_conj=float((sc > 0).mean()))
    prod_cache = {}

    def produced(idx, score):
        for i in idx[np.argsort(-score, kind='stable')][:a.npar]:
            ps = keep[i]
            if ps not in prod_cache:
                prod_cache[ps] = {Chem.MolToInchiKey(mv)[:14] for v, e in GP.transform_products(ps, M) if (mv := Chem.MolFromSmiles(v)) is not None}
            if tk in prod_cache[ps]:
                return True
        return False
    for ex, idx in [('loose', np.arange(len(keep))), ('strict', np.flatnonzero(tt < 0.7))]:
        base = simll(mor[idx], ll[idx])
        rec[f'{ex}_w0'] = produced(idx, base)
        for kind, w in VARIANTS:
            rec[f'{ex}_{kind}_w{w:g}'] = produced(idx, base + w * (sa if kind == 'all' else sc)[idx])
    res.append(rec)
    if len(res) % 25 == 0:
        print(len(res), 'tasks', f'{time.time() - t0:.0f}s', flush=True)
R_ = pd.DataFrame(res); R_.to_parquet(a.out)
rng = np.random.default_rng(1)
for ex in ['loose', 'strict']:
    print(f'== exclusion {ex}')
    for c in [f'{ex}_w0'] + [f'{ex}_{k}_w{w:g}' for k, w in VARIANTS]:
        x = R_[c].astype(float).values; b = R_[f'{ex}_w0'].astype(float).values
        dd = x - b; bs = np.array([dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(2000)])
        sub = lambda msk: f'{R_[msk][c].mean():.3f} (n={int(msk.sum())})'
        print(f'{c:>18}: all {x.mean():.3f} diff {dd.mean():+.3f} CI [{np.quantile(bs, .025):+.3f}, {np.quantile(bs, .975):+.3f}] | '
              f'no-lib {sub(~R_.lib1)} | conj-reach {sub(R_.conj_reach)} | strict-reachable {sub(R_.strict)}')
print('parents per task', R_.n_par.median(), '| share with support (all / conj):', round(R_.frac_sup_all.mean(), 3), round(R_.frac_sup_conj.mean(), 3),
      '| conj-reach share', round(R_.conj_reach.mean(), 3))
