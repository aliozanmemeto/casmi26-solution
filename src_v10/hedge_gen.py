"""Hedged generation (tuning block Gen3), offline on out-of-fold stage-B scores: generated candidates are penalised by delta
within-query standard deviations of the stage-B score (or capped to at most k in the top 5), lists re-ranked, and compared with the
database-only stage B (class-3 queries score 0 there) by J at class-3 weights 0.04 / 0.078 / 0.12. The robust choice maximises the
smallest dJ over that range. NP splits, lockbox excluded (compare_paired conventions).
Usage: python hedge_gen.py --gen work/cvB2_v8r_scores.parquet --db work/cvB2_v8rng_scores.parquet"""
import sys, os, argparse, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import compare_paired as CP

p = argparse.ArgumentParser()
p.add_argument('--gen', required=True); p.add_argument('--db', required=True)
p.add_argument('--deltas', default='0,0.25,0.5,0.75,1,1.5,2,3')
p.add_argument('--caps', default='0,1,2')
p.add_argument('--boot', type=int, default=1000)
p.add_argument('--e3r', default='0.1,0.19,0.3', help='class-3 weights on class3R (reach-reweighted; real/CV calibration: 0.5 x\n'
               'real-to-CV ratio of the gen-only class3R MRR, 0.38 from v5gen -> 0.19)')
a = p.parse_args()
spl = ['H_np', 'H_coc', 'R_nl']
cols = ['qkey', 'qid', 'cond', 'split', 'label', 'in_tr', 'in_pc', 'in_coc', 'n_sid', 'is_gen', 'scoreB']
G = pd.read_parquet(a.gen, columns=cols); G = G[G.split.isin(spl)].copy()
G['is_gen'] = G.is_gen.fillna(0).values == 1
G['sd'] = G.groupby('qkey').scoreB.transform('std').fillna(1.0).clip(lower=1e-6)
Dq = CP.per_query(a.db, 'scoreB', spl)   # database-only reference (per query RR, classes)


def rr_of(df, score):
    rows = []
    for qk, g in df.groupby('qkey', sort=False):
        if g.label.any():
            s = g[score].values; t = s[g.label.values].max(); r = 1 + int((s > t).sum()); rr = 1.0 / r if r <= 25 else 0.0
        else:
            rr = 0.0
        rows.append((qk, rr))
    return pd.DataFrame(rows, columns=['qkey', 'rr'])


def evaluate(name, score_col):
    Rg = rr_of(G, score_col)
    Gq = CP.per_query(a.gen, 'scoreB', spl)[['qkey', 'struct', 'cls', 'cond', 'split', 'sid', 'obscure']].merge(Rg, on='qkey')
    A = pd.concat([Dq, Gq[~Gq.qkey.isin(set(Dq.qkey))].assign(rr=0.0)], ignore_index=True)
    m = A.merge(Gq[['qkey', 'rr']], on='qkey', suffixes=('_a', '_b')); m['d'] = m.rr_b - m.rr_a
    m['obscure'] = m.obscure.eq(True).values if 'obscure' in m else False
    lock = m.struct.map(lambda x: int(hashlib.md5(f'lockbox:{x}'.encode()).hexdigest()[:8], 16) % 5 == 0)
    m = m[~lock].reset_index(drop=True)
    out = {'variant': name}
    for c in ['class1', 'class2', 'class3', 'class3s']:
        x = m[m.cls == c]; out[c] = round(float(x.d.mean()), 4) if len(x) else np.nan
    for e3 in (0.04, 0.078, 0.12):
        j = CP.boot_J(m[m.cls.isin(['class1', 'class2', 'class3'])].reset_index(drop=True), [0.164, 0.335, e3], a.boot)
        out[f'dJtw_{e3}'] = round(j['J_tw'][0], 5); out[f'se_{e3}'] = round(j['J_tw'][1], 5)
        if 'J_obs' in j:
            out[f'dJobs_{e3}'] = round(j['J_obs'][0], 5)
    out['min_dJtw'] = min(out['dJtw_0.04'], out['dJtw_0.078'], out['dJtw_0.12'])
    if os.path.exists('work/class3_reach_struct.parquet'):   # class3R: C3 queries whose truth has no library parent, reach-reweighted
        rs = pd.read_parquet('work/class3_reach_struct.parquet').set_index('struct')
        x = m[(m.cls == 'class3') & m.struct.map(rs.lib1).eq(False).values]
        if len(x):
            db1 = x.struct.map(rs.db1).eq(True).values; sh = db1.mean()
            w = np.where(db1, 0.5 / max(sh, 1e-9), 0.5 / max(1 - sh, 1e-9))
            out['class3R_w'] = round(float(np.average(x.d, weights=w)), 4)
            c1 = m[m.cls == 'class1'].d.mean(); c2o = m[(m.cls == 'class2') & m.obscure].d.mean()
            for e in [float(v) for v in a.e3r.split(',')]:
                out[f'dJR_{e}'] = round(float(0.164 * c1 + 0.335 * c2o + e * out['class3R_w']), 5)
    if 'dJobs_0.04' in out:
        out['class2_obs'] = round(float(m[(m.cls == 'class2') & m.obscure].d.mean()), 4) if 'obscure' in m else np.nan
    return out


res = []
for dl in [float(x) for x in a.deltas.split(',')]:
    G['s_h'] = G.scoreB - dl * G.sd * G.is_gen
    res.append(evaluate(f'penalty {dl} sd', 's_h')); print(res[-1], flush=True)
for k in [int(x) for x in a.caps.split(',')]:   # at most k generated candidates in the top 5: later generated ones sink below rank 5
    G['s_c'] = G.scoreB
    for qk, g in G.groupby('qkey', sort=False):
        o = g.sort_values('scoreB', ascending=False)
        top5 = o.head(5); gen_top = top5.index[top5.is_gen.values][k:]
        if len(gen_top):
            G.loc[gen_top, 's_c'] = g.scoreB.min() - 1.0
    res.append(evaluate(f'cap {k} generated in top 5 (rest to bottom)', 's_c')); print(res[-1], flush=True)
R = pd.DataFrame(res).sort_values('min_dJtw', ascending=False)
print(R.to_string(index=False))
