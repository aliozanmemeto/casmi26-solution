"""Database-edit parent levers (2026-10-26, v13 candidate; generalises test_maccsll_prefilter.py: per-variant pre-filter kind, per-window K and parents kept npar). genpool.db_edit_parents keeps the MACCS top-40
of every edit window by Tanimoto to the references, BEFORE the spectrum (encoder ll) is used. Here the window rows are also scored by
the encoder's MACCS log-likelihood (the last 167 of the encoder's 6,311 fingerprint bits; structdb2 stores MACCS for every row):
pre-filter variants per window: 'sim' (production), 'll' (MACCS ll only), 'simll' (z sim + z ll within the window), K per window 40
(and 'simll80': K 80). Then, as production: Morgan to references + full encoder ll on the picked rows (simll), top --npar parents,
products by transforms.transform_products. Truth produced (loose / strict exclusion of parents with Morgan >= 0.7 to the truth) on the
test_nlparents task sample (CV class-2/3 truths of the NP splits, seed 0), paired bootstrap vs 'sim'.
Usage: python test_dbparent_levers.py [--n 300] [--variants name:kind:K:npar,...] (first variant = reference)"""
import sys, os, time, argparse, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.chdir('/home/chi-pc/casmi')
os.environ.setdefault('GEN_VERSION', '2'); os.environ['GEN_DBEDIT'] = '1'
import numpy as np, pandas as pd, torch, torch.nn.functional as F
p = argparse.ArgumentParser(); p.add_argument('--n', type=int, default=300); p.add_argument('--npar', type=int, default=80)
p.add_argument('--out', default='work/dbparent_levers.parquet')
p.add_argument('--variants', default='sim:sim:40:80,ll:ll:40:80,simll:simll:40:80,simll80:simll:80:80')
a = p.parse_args()
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog('rdApp.*')
from structdb import StructDB
import featurize as FZ
from featurize import R
R['DB'] = StructDB('work/structdb2')
DB = R['DB']
import genpool as GP
import transforms as TF
import encoder_model as EM
from pipeline import prep_peaks, cand_fps
from fingerprints import maccs_bits, _morgan, mol_from_smiles
from train_ranker_utils import _split_map
V = json.load(open('work/vocab.json')); EM.INSTR_POLICY = 'avg12'
enc, _ = EM.load_encoder('work/enc_v6c/model.pt', len(V['ADDUCT_LIST']), len(V['INSTR']), 'cuda')
DS = pd.read_parquet('work/train_ds.parquet', columns=['spec_idx', 'adduct_id', 'pos', 'ce_min', 'ce_max', 'ce_n', 'prec_mz', 'instr_id'])
MZ = np.load('work/spec_mz.npy', mmap_mode='r'); IT = np.load('work/spec_int.npy', mmap_mode='r'); OFF = np.load('work/spec_off.npy', mmap_mode='r')
PN = np.load('work/cv_prec_noise.npy')
qrows = {}
for f in ['work/queries_H.parquet', 'work/queries_R.parquet']:
    qq = pd.read_parquet(f, columns=['qid', 'rows']); qrows.update({k: np.asarray(v) for k, v in zip(qq.qid, qq.rows)})
N_MACCS0 = EM.N_FP - 167   # first MACCS column of the encoder output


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
reach = pd.read_parquet('work/class3_reach_cvtruths_all.parquet')[['db_idx', 'lib1', 'db1', 'strict']]
lists = pd.read_parquet('work/analog2_lists_v9.parquet').set_index(['qid', 'cond'])
rep = GP.rep_smiles()
tl = d[d.label].drop_duplicates('qid')[['qid', 'db_idx', 'smiles']].merge(reach, on='db_idx')
tl = tl.iloc[np.random.default_rng(0).permutation(len(tl))[:a.n]]
PC = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)
EDITS = [(n, s, s * dm) for n, dm in TF.DELTA.items() for s in (1, -1)] + [('H2', 1, TF.DELTA_H2), ('H2', -1, -TF.DELTA_H2)]
VARS = {v.split(':')[0]: (v.split(':')[1], int(v.split(':')[2]), int(v.split(':')[3])) for v in a.variants.split(',')}   # name:kind:K:npar


def z(x):
    return (x - x.mean()) / (x.std() + 1e-6)


res = []; t0 = time.time()
for qid, tsmi, lib1, strict in zip(tl.qid, tl.smiles, tl.lib1, tl.strict):
    g = d[(d.qid == qid) & ~d.label].sort_values('stageA', ascending=False)
    refs = g.smiles.head(5).tolist()
    if (qid, 'C2') in lists.index:
        refs += [rep[sr] for sr in lists.loc[(qid, 'C2'), 'analog_struct_rows'][:10]]
    m = Chem.MolFromSmiles(tsmi); M = rdMolDescriptors.CalcExactMolWt(m); tk = Chem.MolToInchiKey(m)[:14]
    tfp = _morgan.GetFingerprintAsNumPy(m).astype(bool)
    sp = specs(qrows[qid])
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        lg, _ = EM.encode_spectra(enc, sp, 'cuda')
    lp = F.logsigmoid(lg.float()).cpu().numpy(); ln = F.logsigmoid(-lg.float()).cpu().numpy()
    mlp = lp[:, N_MACCS0:].mean(0); mln = ln[:, N_MACCS0:].mean(0)            # [167]
    rm = [x for x in (mol_from_smiles(s) for s in refs) if x is not None]
    rmac = np.stack([np.packbits(maccs_bits(x)) for x in rm]); nr = PC[rmac].sum(1)
    rmor = np.stack([_morgan.GetFingerprintAsNumPy(x).astype(bool) for x in rm])
    picked = {v: {} for v in VARS}
    for name, sg, dm in EDITS:
        lo, hi = DB.window(M - dm, 10.0)
        if hi <= lo:
            continue
        mac = np.asarray(DB.maccs[lo:hi])
        inter = PC[mac[:, None, :] & rmac[None, :, :]].sum(2); uni = PC[mac].sum(1)[:, None] + nr[None, :] - inter
        sim = (inter / np.maximum(uni, 1)).max(1)
        bits = np.unpackbits(mac, axis=1)[:, :167].astype(np.float32)
        ll = bits @ mlp + (1 - bits) @ mln
        sc = {'sim': sim, 'll': ll, 'simll': z(sim) + z(ll) if len(sim) > 1 else sim}
        for v, (kind, K, _np) in VARS.items():
            s_ = sc[kind]
            for t in np.argsort(-s_, kind='stable')[:K]:
                j = lo + int(t)
                if j not in picked[v]:
                    picked[v][j] = True
    allrows = np.array(sorted(set().union(*[set(p_) for p_ in picked.values()])), np.int64)
    info = {}
    for j, smi in zip(allrows, DB.smiles(allrows)):
        x = mol_from_smiles(smi)
        if x is None:
            continue
        fp = _morgan.GetFingerprintAsNumPy(x).astype(bool)
        info[int(j)] = (smi, float(((fp[None, :] & rmor).sum(1) / np.maximum((fp[None, :] | rmor).sum(1), 1)).max()),
                        float((fp & tfp).sum() / max((fp | tfp).sum(), 1)))
    js = [j for j in allrows if int(j) in info]
    smis = [info[int(j)][0] for j in js]
    fps, ok = cand_fps(smis, maccs_packed=np.asarray(DB.maccs[np.asarray(js, np.int64)]) if js else None)   # precomputed MACCS (70% of the cost)
    bb = np.unpackbits(fps, axis=1)[:, :lp.shape[1]].astype(np.float32)
    llf = dict(zip([int(j) for j in js], np.where(ok, (bb @ lp.T + (1 - bb) @ ln.T).mean(1), -np.inf)))
    prod_cache = {}

    def produced(rows_, npar):
        rows_ = [j for j in rows_ if j in info]
        if not rows_:
            return False
        l_ = np.array([llf[j] for j in rows_]); m_ = np.array([info[j][1] for j in rows_]); okk = np.isfinite(l_)
        zl = (l_ - l_[okk].mean()) / (l_[okk].std() + 1e-6) if okk.any() else np.zeros(len(l_))
        sc_ = zl + z(m_)
        for i in np.argsort(-sc_, kind='stable')[:npar]:
            smi = info[rows_[i]][0]
            if smi not in prod_cache:
                prod_cache[smi] = {Chem.MolToInchiKey(mv)[:14] for v_, e in GP.transform_products(smi, M) if (mv := Chem.MolFromSmiles(v_)) is not None}
            if tk in prod_cache[smi]:
                return True
        return False
    rec = dict(qid=qid, lib1=bool(lib1), strict_reach=bool(strict))
    for v in VARS:
        rows_v = [int(j) for j in picked[v]]
        rec[f'n_{v}'] = len(rows_v)
        rec[f'loose_{v}'] = produced(rows_v, VARS[v][2])
        rec[f'strict_{v}'] = produced([j for j in rows_v if j in info and info[j][2] < 0.7], VARS[v][2])
    res.append(rec)
    if len(res) % 25 == 0:
        print(len(res), 'tasks', f'{time.time() - t0:.0f}s', flush=True)
R_ = pd.DataFrame(res); R_.to_parquet(a.out)
rng = np.random.default_rng(1)
for ex in ['loose', 'strict']:
    print(f'== exclusion {ex}')
    b = R_[f'{ex}_{list(VARS)[0]}'].astype(float).values   # first variant = reference
    for v in VARS:
        x = R_[f'{ex}_{v}'].astype(float).values; dd = x - b
        bs = np.array([dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(2000)])
        print(f'{v:>8}: produced {x.mean():.3f} diff {dd.mean():+.3f} CI [{np.quantile(bs, .025):+.3f}, {np.quantile(bs, .975):+.3f}] | no-lib '
              f'{R_[~R_.lib1][f"{ex}_{v}"].mean():.3f} (n={int((~R_.lib1).sum())}) | strict-reachable {R_[R_.strict_reach][f"{ex}_{v}"].mean():.3f} | '
              f'parents scanned {R_[f"n_{v}"].median():.0f}')
