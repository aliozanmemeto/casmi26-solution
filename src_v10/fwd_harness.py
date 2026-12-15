"""Cached forward-model harness (review plan #2 and #8): GLACIER FT3, ICEBERG (MassSpecGym weights) and ICEBERG fine-tuned on our
spectra, predicted for the SAME class-2 NP same-formula panels and the SAME spectra (all 10 adducts, ms-pred spellings via
glacier_feat.ALL_ADDUCTS), cached once; then scoring variants are compared like-for-like:
  merge of stepped energies : cur (current: per-bin average of unnormalised coalesced parts) | eic (raw space: square each part,
                              normalise to unit ion current, average, back to sqrt space) | max (raw-space max)
  similarity                : ent_cur (entropy(q, pred) = current gl_ent) | cos_sqrt (cosine(sqrt q, pred): the space GLACIER is
                              trained in) | ent_sq (entropy(q, pred^2): raw space) | ent_sqrtq (entropy(sqrt q, pred))
Per query: mean over its spectra; truth RR among same-formula candidates (ties count against the truth); structure bootstrap.
Groups: all, stepped / single-energy queries, adduct groups, obscure truths; plus z-sum combinations of the best variants.
Run in .venv_msp with PYTHONPATH=ext/dgl_stub:ext/ms-pred/src for GLACIER; ICEBERG needs ext/dgl_full (separate stage, see --stage).
Usage: python fwd_harness.py --stage panels|glacier|iceberg|score --out_dir work/fwd_harness [--n 1500] [--ice_gen ... --ice_inten ... --ice_tag ft]"""
import sys, os, argparse, json, hashlib, pickle, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd

p = argparse.ArgumentParser()
p.add_argument('--stage', required=True, choices=['panels', 'glacier', 'iceberg', 'score'])
p.add_argument('--out_dir', default='work/fwd_harness')
p.add_argument('--n', type=int, default=1500)
p.add_argument('--scores', default='work/cvB2_v9ng_scores.parquet')
p.add_argument('--gl_ckpt', default='work/glacier_ft3_slim.ckpt')
p.add_argument('--ice_gen', default='ext/weights/iceberg_msg/gen/best.ckpt')
p.add_argument('--ice_inten', default='ext/weights/iceberg_msg/inten_contr/best.ckpt')
p.add_argument('--ice_tag', default='msg')
p.add_argument('--boot', type=int, default=2000)
p.add_argument('--gl_tag', default='', help='glacier stage: save as pred_glacier_<tag>.pkl (checkpoint ensembles)')
a = p.parse_args()
W = 'work'
os.makedirs(a.out_dir, exist_ok=True)
PANELS = f'{a.out_dir}/panels.pkl'
BIN = 149999 / 1500.0


def coalesce(m, w):
    m = np.asarray(m, np.float64); w = np.asarray(w, np.float64)
    if not len(m):
        return m, w
    b = np.floor(m * BIN).astype(np.int64) + 1
    o = np.lexsort((-w, b)); b, m, w = b[o], m[o], w[o]
    first = np.r_[True, b[1:] != b[:-1]]
    return m[first], w[first]


if a.stage == 'panels':
    from pipeline import prep_peaks
    DS = pd.read_parquet(f'{W}/train_ds.parquet', columns=['spec_idx', 'adduct_id', 'prec_mz'])
    CE_ALL = pd.read_parquet('data/comp/train.parquet', columns=['collision_energy_ev']).collision_energy_ev.values
    ADD = json.load(open(f'{W}/vocab.json'))['ADDUCT_LIST']
    MZ = np.load(f'{W}/spec_mz.npy', mmap_mode='r'); IT = np.load(f'{W}/spec_int.npy', mmap_mode='r'); OFF = np.load(f'{W}/spec_off.npy', mmap_mode='r')
    q = pd.concat([pd.read_parquet(f'{W}/{f}', columns=['qid', 'rows']) for f in ['queries_H.parquet', 'queries_R.parquet']]).drop_duplicates('qid').set_index('qid')
    d = pd.read_parquet(a.scores, columns=['qkey', 'qid', 'cond', 'split', 'label', 'smiles', 'formula_id', 'in_pc', 'in_coc', 'in_tr', 'is_gen'])
    d = d[(d['cond'] == 'C2') & d.split.isin(['H_np', 'H_coc', 'R_nl']) & (d.is_gen.fillna(0) != 1)]
    d['struct'] = d.qid.str.rsplit('_', n=1).str[0]
    d = d[~d.struct.map(lambda x: int(hashlib.md5(f'lockbox:{x}'.encode()).hexdigest()[:8], 16) % 5 == 0)]
    td = pd.read_parquet(f'{W}/truth_doc.parquet').set_index('struct').obscure
    items = []
    for qk, g in d.groupby('qkey', sort=False):
        if not g.label.any():
            continue
        t = g[g.label].iloc[0]
        if t.in_pc <= 0 and t.in_coc <= 0 and t.in_tr <= 0:
            continue
        same = g[g.formula_id == t.formula_id].drop_duplicates('smiles')
        if len(same) < 3:
            continue
        items.append((qk, t.struct, t.split, same.smiles.tolist(), same.label.values))
    rng = np.random.default_rng(0)
    hnp = [it for it in items if it[2] == 'H_np']
    rest = [it for it in items if it[2] != 'H_np']
    if len(rest) > a.n:
        rest = [rest[i] for i in sorted(rng.choice(len(rest), a.n, replace=False))]
    items = hnp + rest
    panels = []
    for qk, st, sp, smis, lab in items:
        spectra = []
        for r in np.asarray(q.loc[qk.split('|')[0], 'rows']):
            i = DS.spec_idx.values[r]; s0, e0 = OFF[i], OFF[i + 1]; prec = DS.prec_mz.values[r]
            mz, it = prep_peaks(np.asarray(MZ[s0:e0]), np.asarray(IT[s0:e0]), prec)
            ce = CE_ALL[i]; ce = list(dict.fromkeys(float(np.round(x)) for x in ce)) if ce is not None and len(ce) else [30.0]
            spectra.append(dict(mz=mz, it=it, prec=float(prec), adduct=ADD[DS.adduct_id.values[r]], ce=ce))
        panels.append(dict(qkey=qk, struct=st, split=sp, smiles=smis, label=np.asarray(lab, bool), spectra=spectra, obscure=bool(td.get(st, False))))
    pickle.dump(panels, open(PANELS, 'wb'))
    print('panels', len(panels), '| H_np', len(hnp), '| candidates', sum(len(x['smiles']) for x in panels),
          '| stepped queries', sum(any(len(s['ce']) > 1 for s in x['spectra']) for x in panels))
    sys.exit(0)

panels = pickle.load(open(PANELS, 'rb'))
from glacier_feat import ALL_ADDUCTS

if a.stage == 'glacier':
    from glacier_feat import GlacierScorer
    gs = GlacierScorer(a.gl_ckpt, workers=8, batch_size=64, proxy=ALL_ADDUCTS)
    ents = []
    for x in panels:
        ents += gs.entries_for(x['qkey'], x['spectra'], x['smiles'])
    t0 = time.time(); pred = gs.predict(ents)
    pred = {k: coalesce(v[0], np.clip(v[1], 0, None)) for k, v in pred.items()}
    pickle.dump(pred, open(f'{a.out_dir}/pred_glacier{"_" + a.gl_tag if a.gl_tag else ""}.pkl', 'wb'))
    print('glacier entries', len(ents), 'predicted', len(pred), f'{time.time() - t0:.0f}s')
    sys.exit(0)

if a.stage == 'iceberg':
    import torch, pathlib
    torch.serialization.add_safe_globals([(pathlib.PosixPath, 'pathlib.PosixPath')])
    from ms_pred.iceberg import joint_model
    from rdkit import Chem
    m = joint_model.JointModel.from_checkpoints(a.ice_gen, a.ice_inten).to('cuda').eval()
    ents = []
    for x in panels:
        for si, s in enumerate(x['spectra']):
            ad = ALL_ADDUCTS.get(s['adduct'])
            if ad is None:
                continue
            for ci, smi in enumerate(x['smiles']):
                mol = Chem.MolFromSmiles(smi)
                if mol is None or mol.GetNumHeavyAtoms() > 64:
                    continue
                for ce in s['ce']:
                    ents.append((f"{x['qkey']}|{si}|{ci}|{float(ce)}", smi, float(ce), ad, s['prec']))
    pred = {}; t0 = time.time(); nfail = 0
    for b0 in range(0, len(ents), 64):
        bb = ents[b0:b0 + 64]
        try:
            with torch.no_grad():
                out = m.predict_mol([e[1] for e in bb], collision_eng=[e[2] for e in bb], precursor_mz=[e[4] for e in bb], adduct=[e[3] for e in bb],
                                    threshold=0.0, device='cuda', max_nodes=100, instrument=['QTOF'] * len(bb), binned_out=False)
            specs = out['spec']
        except Exception:
            specs = []
            for e in bb:
                try:
                    with torch.no_grad():
                        o1 = m.predict_mol([e[1]], collision_eng=[e[2]], precursor_mz=[e[4]], adduct=[e[3]], threshold=0.0, device='cuda',
                                           max_nodes=100, instrument=['QTOF'], binned_out=False)
                    specs.append(o1['spec'][0])
                except Exception:
                    specs.append(None); nfail += 1
        for e, sp_ in zip(bb, specs):
            if sp_ is None:
                continue
            sp_ = sp_.detach().cpu().numpy().astype(np.float64)
            pred[e[0]] = coalesce(sp_[:, 0], np.clip(sp_[:, 1], 0, None))
        if (b0 // 64) % 500 == 0:
            print(f'{b0}/{len(ents)} entries, {time.time() - t0:.0f}s', flush=True)
    pickle.dump(pred, open(f'{a.out_dir}/pred_iceberg_{a.ice_tag}.pkl', 'wb'))
    print(f'iceberg[{a.ice_tag}] entries {len(ents)} predicted {len(pred)} failed {nfail} {time.time() - t0:.0f}s')
    sys.exit(0)

# ---------------- scoring ----------------
from specsim import entropy_sim, cosine_greedy


def merge(parts, rule):
    if len(parts) == 1:
        return parts[0]
    if rule == 'cur':   # current glacier_feat.merge_avg on the model's output space
        m = np.concatenate([p_[0] for p_ in parts]); w = np.concatenate([p_[1] for p_ in parts])
        b = np.floor(m * BIN).astype(np.int64) + 1
        o = np.lexsort((-w, b)); b, m, w = b[o], m[o], w[o]
        first = np.flatnonzero(np.r_[True, b[1:] != b[:-1]])
        return m[first], np.add.reduceat(w, first) / len(parts)
    raw = [(p_[0], p_[1] ** 2 / max((p_[1] ** 2).sum(), 1e-12)) for p_ in parts]   # back to raw space, unit ion current per energy
    m = np.concatenate([r[0] for r in raw]); w = np.concatenate([r[1] for r in raw])
    b = np.floor(m * BIN).astype(np.int64) + 1
    o = np.lexsort((-w, b)); b, m, w = b[o], m[o], w[o]
    first = np.flatnonzero(np.r_[True, b[1:] != b[:-1]])
    agg = np.add.reduceat(w, first) / len(parts) if rule == 'eic' else np.maximum.reduceat(w, first)
    return m[first], np.sqrt(agg)   # back to the model's (sqrt) space


def sim(qmz, qi, pm, pw, kind):
    if pw.sum() <= 0 or not len(qmz):
        return 0.0
    if kind == 'ent_cur':
        return entropy_sim(qmz, qi, pm, pw, 0.01)
    if kind == 'cos_sqrt':
        return cosine_greedy(qmz, np.sqrt(qi), pm, pw, 0.01)[0]
    if kind == 'ent_sq':
        return entropy_sim(qmz, qi, pm, pw ** 2, 0.01)
    if kind == 'ent_sqrtq':
        return entropy_sim(qmz, np.sqrt(qi), pm, pw, 0.01)
    raise ValueError(kind)


models = {}
import glob as _glob
_extra = sorted(os.path.basename(f)[len('pred_glacier_'):-4] for f in _glob.glob(f'{a.out_dir}/pred_glacier_*.pkl'))
for tag, f in [('glacier', 'pred_glacier.pkl'), ('ice_msg', 'pred_iceberg_msg.pkl'), ('ice_ft', 'pred_iceberg_ft.pkl')] + \
        [(f'gl_{t}', f'pred_glacier_{t}.pkl') for t in _extra]:
    if os.path.exists(f'{a.out_dir}/{f}'):
        models[tag] = pickle.load(open(f'{a.out_dir}/{f}', 'rb'))
print('models', list(models))
MERGES = ['cur', 'eic', 'max']; SIMS = ['ent_cur', 'cos_sqrt', 'ent_sq', 'ent_sqrtq']
VARIANTS = {t: ([('cur', 'ent_cur'), ('cur', 'ent_sqrtq')] if t.startswith('gl_') else [(m_, s_) for m_ in MERGES for s_ in SIMS]) for t in models}
rows = []; scores = {}
for x in panels:
    lab = x['label']; n = len(x['smiles'])
    rec = dict(qkey=x['qkey'], struct=x['struct'], split=x['split'], obscure=x['obscure'],
               stepped=any(len(s['ce']) > 1 for s in x['spectra']),
               grp=('[M+H]+ present' if any(s['adduct'] == '[M+H]+' for s in x['spectra']) else
                    ('negative only' if all(s['adduct'].endswith('-') for s in x['spectra']) else 'positive w/o [M+H]+')))
    for tag, pred in models.items():
        for mr, sk in VARIANTS[tag]:
            if True:
                S = np.full((n, len(x['spectra'])), np.nan)
                for si, s in enumerate(x['spectra']):
                    keep = s['it'] >= 0.005
                    qmz = np.asarray(s['mz'])[keep]; qi = np.asarray(s['it'])[keep].astype(np.float64)
                    for ci in range(n):
                        parts = [pred.get(f"{x['qkey']}|{si}|{ci}|{float(ce)}") for ce in s['ce']]
                        parts = [pp for pp in parts if pp is not None]
                        if not parts:
                            continue
                        pm, pw = merge(parts, mr)
                        S[ci, si] = sim(qmz, qi, pm, pw, sk)
                v = np.nan_to_num(np.nanmean(S, 1), nan=-1e9) if np.isfinite(S).any() else np.full(n, -1e9)
                key = f'{tag}|{mr}|{sk}'; scores[(x['qkey'], key)] = v
                tv = v[lab].max(); rec[key] = 1.0 / (int(((v >= tv) & ~lab).sum()) + 1)
    rows.append(rec)
R = pd.DataFrame(rows)
R.to_parquet(f'{a.out_dir}/rr.parquet')
pickle.dump(scores, open(f'{a.out_dir}/scores.pkl', 'wb'))


def boot(x, col_b, col_a):
    c_, u_ = pd.factorize(x.struct); k = len(u_)
    dd = (x[col_b] - x[col_a]).values
    S_ = np.bincount(c_, weights=dd, minlength=k); C = np.bincount(c_, minlength=k).astype(float)
    Wb = np.random.default_rng(1).multinomial(k, np.full(k, 1 / k), size=a.boot).astype(float); bs = (Wb @ S_) / (Wb @ C)
    return dd.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), dd.mean() / max(bs.std(), 1e-12)


base = 'glacier|cur|ent_cur'
cols = [c for c in R.columns if '|' in c]
print(f'queries {len(R)} | stepped {int(R.stepped.sum())} | groups', R.grp.value_counts().to_dict())
summ = []
for c in cols:
    r = dict(variant=c, all=R[c].mean(), stepped=R.loc[R.stepped, c].mean(), single=R.loc[~R.stepped, c].mean(), obscure=R.loc[R.obscure, c].mean())
    for g_ in R.grp.unique():
        r[g_] = R.loc[R.grp == g_, c].mean()
    if c != base:
        m_, lo, hi, z = boot(R, c, base); r.update(d_vs_base=m_, lo=lo, hi=hi, z=z)
        ws = np.where(R.stepped, 0.8 / max(R.stepped.mean(), 1e-9), 0.2 / max(1 - R.stepped.mean(), 1e-9))
        r['d_stepped_rw'] = float(np.average(R[c] - R[base], weights=ws))
    summ.append(r)
Sm = pd.DataFrame(summ).sort_values('all', ascending=False)
print(Sm.round(4).to_string(index=False))
# z-sum combinations: best GLACIER variant with each ICEBERG model's best variant
best = {t: Sm[Sm.variant.str.startswith(t + '|')].iloc[0].variant for t in models}
print('best per model:', best)
zs = lambda v: (v - v.mean()) / (v.std() + 1e-9)
for t in [t for t in models if t != 'glacier']:
    comb = []
    for x in panels:
        v = zs(scores[(x['qkey'], best['glacier'])]) + zs(scores[(x['qkey'], best[t])]); lab = x['label']
        tv = v[lab].max(); comb.append(1.0 / (int(((v >= tv) & ~lab).sum()) + 1))
    R[f'comb_{t}'] = comb
    m_, lo, hi, z = boot(R, f'comb_{t}', best['glacier'])
    print(f'z-sum {best["glacier"]} + {best[t]}: all {R[f"comb_{t}"].mean():.4f} vs GLACIER best {R[best["glacier"]].mean():.4f} | '
          f'diff {m_:+.4f} [{lo:+.4f}, {hi:+.4f}] z {z:.2f}')
    for g_ in R.grp.unique():
        sel = R.grp == g_
        m_, lo, hi, z = boot(R[sel], f'comb_{t}', best['glacier'])
        print(f'   {g_:22s} n={int(sel.sum()):4d} diff {m_:+.4f} [{lo:+.4f}, {hi:+.4f}]')
R.to_parquet(f'{a.out_dir}/rr.parquet')
# GLACIER checkpoint ensembles: z-sum of the current scoring (cur|ent_cur) of FT3 with each other checkpoint, and of all of them
gls = [t for t in models if t == 'glacier' or t.startswith('gl_')]
if len(gls) > 1:
    base_k = 'glacier|cur|ent_cur'
    def ens(keys):
        out = []
        for x in panels:
            v = sum(zs(scores[(x['qkey'], k)]) for k in keys); lab = x['label']
            tv = v[lab].max(); out.append(1.0 / (int(((v >= tv) & ~lab).sum()) + 1))
        return np.array(out)
    combos = [[base_k, f'{t}|cur|ent_cur'] for t in gls if t != 'glacier'] + [[f'{t}|cur|ent_cur' if t != 'glacier' else base_k for t in gls]]
    for keys in combos:
        nm = 'ens:' + '+'.join(k.split('|')[0] for k in keys)
        R[nm] = ens(keys)
        m_, lo, hi, z = boot(R, nm, base_k)
        ws = np.where(R.stepped, 0.8 / max(R.stepped.mean(), 1e-9), 0.2 / max(1 - R.stepped.mean(), 1e-9))
        print(f'{nm:40s} all {R[nm].mean():.4f} vs FT3 {R[base_k].mean():.4f} | diff {m_:+.4f} [{lo:+.4f}, {hi:+.4f}] z {z:.2f} | '
              f'stepped-rw {np.average(R[nm] - R[base_k], weights=ws):+.4f} | ' +
              ' '.join(f'{g_[:8]} {R.loc[R.grp == g_, nm].mean() - R.loc[R.grp == g_, base_k].mean():+.4f}' for g_ in R.grp.unique()))
    for t in gls:
        if t != 'glacier':
            print(f'single {t}: all {R[f"{t}|cur|ent_cur"].mean():.4f}')
R.to_parquet(f'{a.out_dir}/rr.parquet')
