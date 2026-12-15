"""Paired comparison of two GLACIER checkpoints on real stage-B candidates, scored exactly as run_glacier_sb.py does (coalesced bins,
multi-CE merge, ALL_ADDUCTS, QTOF token). Queries: class-2 (C2) queries of the NP splits in a stage-B score file, lockbox structures
excluded, orphan truths removed, truth with at least 2 same-formula database competitors. Per query and GL column: reciprocal rank of
the truth among its same-formula candidates, ties counted against the truth. Reports B - A with a structure bootstrap CI.
Run in .venv_msp with PYTHONPATH=ext/dgl_stub:ext/ms-pred/src.
Usage: python glacier_ckpt_paired.py CKPT_A CKPT_B --n 1500 --out work/gl_paired.parquet [--scores work/cvB2_v7ng_scores.parquet]"""
import sys, os, argparse, json, hashlib, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from pipeline import prep_peaks
from glacier_feat import GlacierScorer, ALL_ADDUCTS, GL_COLS

p = argparse.ArgumentParser()
p.add_argument('ckpt_a'); p.add_argument('ckpt_b')
p.add_argument('--n', type=int, default=1500)
p.add_argument('--out', required=True)
p.add_argument('--scores', default='work/cvB2_v7ng_scores.parquet')
p.add_argument('--workers', type=int, default=6)
p.add_argument('--boot', type=int, default=3000)
p.add_argument('--splits', default='H_np,H_coc,R_nl', help='query splits (H_np,H_coc for checkpoints trained on R)')
a = p.parse_args()
W = 'work'
DS = pd.read_parquet(f'{W}/train_ds.parquet', columns=['spec_idx', 'adduct_id', 'prec_mz'])
CE_ALL = pd.read_parquet('data/comp/train.parquet', columns=['collision_energy_ev']).collision_energy_ev.values
ADD = json.load(open(f'{W}/vocab.json'))['ADDUCT_LIST']
MZ = np.load(f'{W}/spec_mz.npy', mmap_mode='r'); IT = np.load(f'{W}/spec_int.npy', mmap_mode='r'); OFF = np.load(f'{W}/spec_off.npy', mmap_mode='r')
q = pd.concat([pd.read_parquet(f'{W}/{f}', columns=['qid', 'rows']) for f in ['queries_H.parquet', 'queries_R.parquet']]).drop_duplicates('qid').set_index('qid')


def query_spectra(rows):   # as run_glacier_sb.query_spectra
    out = []
    for r in rows:
        i = DS.spec_idx.values[r]; s, e = OFF[i], OFF[i + 1]
        prec = DS.prec_mz.values[r]
        mz, it = prep_peaks(np.asarray(MZ[s:e]), np.asarray(IT[s:e]), prec)
        ce = CE_ALL[i]; ce = list(dict.fromkeys(float(np.round(x)) for x in ce)) if ce is not None and len(ce) else [30.0]
        out.append(dict(mz=mz, it=it, prec=prec, adduct=ADD[DS.adduct_id.values[r]], ce=ce))
    return out


d = pd.read_parquet(a.scores, columns=['qkey', 'qid', 'cond', 'split', 'label', 'smiles', 'formula_id', 'in_pc', 'in_coc', 'in_tr', 'is_gen'])
d = d[(d['cond'] == 'C2') & d.split.isin(a.splits.split(',')) & (d.is_gen.fillna(0) != 1)]
d['struct'] = d.qid.str.rsplit('_', n=1).str[0]
lock = d.struct.map(lambda x: int(hashlib.md5(f'lockbox:{x}'.encode()).hexdigest()[:8], 16) % 5 == 0)
d = d[~lock]
items = []
for qk, g in d.groupby('qkey', sort=False):
    if not g.label.any():
        continue
    t = g[g.label].iloc[0]
    if t.in_pc <= 0 and t.in_coc <= 0 and t.in_tr <= 0:
        continue   # orphan truths cannot occur in the test
    same = g[g.formula_id == t.formula_id].drop_duplicates('smiles')
    if len(same) < 3:
        continue
    items.append((qk, t.struct, t.split, same.smiles.tolist(), same.label.values))
rng = np.random.default_rng(0)
if len(items) > a.n:
    items = [items[i] for i in sorted(rng.choice(len(items), a.n, replace=False))]
spec = {qk: query_spectra(np.asarray(q.loc[qk.split('|')[0], 'rows'])) for qk, *_ in items}
print('queries', len(items), '| candidates', sum(len(x[3]) for x in items), flush=True)
rr = {}
for tag, ck in (('a', a.ckpt_a), ('b', a.ckpt_b)):
    t0 = time.time()
    gs = GlacierScorer(ck, workers=a.workers, batch_size=64, proxy=ALL_ADDUCTS)
    ents = []
    for qk, st, sp, smis, lab in items:
        ents += gs.entries_for(qk, spec[qk], smis)
    pred = gs.predict(ents)
    for qk, st, sp, smis, lab in items:
        f = GlacierScorer.features(qk, spec[qk], len(smis), pred, proxy=ALL_ADDUCTS)
        for j, c in enumerate(GL_COLS[:f.shape[1]]):
            s = np.nan_to_num(f[:, j], nan=-1e9); tv = s[lab].max()
            rank = int(((s >= tv) & ~lab).sum()) + 1   # competitors scoring at least the best positive (ties count against it)
            rr[(qk, tag, c)] = 1.0 / rank
    print(f'{tag}: {ck} scored, {len(ents)} entries, {time.time() - t0:.0f}s', flush=True)
    del gs
rows = []
for qk, st, sp, smis, lab in items:
    r = dict(qkey=qk, struct=st, split=sp, n_cand=len(smis))
    for c in GL_COLS:
        if (qk, 'a', c) in rr:
            r[f'{c}_a'] = rr[(qk, 'a', c)]; r[f'{c}_b'] = rr[(qk, 'b', c)]
    rows.append(r)
R = pd.DataFrame(rows)
if os.path.exists(f'{W}/truth_doc.parquet'):   # obscure truths: documentation in the range of real class-2 molecules
    R['obscure'] = R.struct.map(pd.read_parquet(f'{W}/truth_doc.parquet').set_index('struct').obscure).eq(True).values
R.to_parquet(a.out)


def ci(x, c):
    dd = (x[f'{c}_b'] - x[f'{c}_a']).values; codes, uniq = pd.factorize(x.struct); k = len(uniq)
    S = np.bincount(codes, weights=dd, minlength=k); C = np.bincount(codes, minlength=k).astype(float)
    Wb = np.random.default_rng(1).multinomial(k, np.full(k, 1 / k), size=a.boot).astype(float); bs = (Wb @ S) / (Wb @ C)
    return dd.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


GROUPS = [('NP', R.split.notna()), ('H_np', R.split == 'H_np'), ('H_coc', R.split == 'H_coc'), ('R_nl', R.split == 'R_nl')]
if 'obscure' in R:
    GROUPS += [('NP obscure truths', R.obscure), ('NP documented truths', ~R.obscure)]
for grp, sel in GROUPS:
    x = R[sel]
    print(f'== {grp}: n={len(x)}')
    for c in ['gl_ent', 'gl_mean', 'gl_raw', 'gl_ceb', 'gl_max']:
        if f'{c}_a' in x:
            m, lo, hi = ci(x, c)
            print(f'   {c}: A {x[f"{c}_a"].mean():.4f} B {x[f"{c}_b"].mean():.4f} diff {m:+.4f} CI [{lo:+.4f}, {hi:+.4f}]')
