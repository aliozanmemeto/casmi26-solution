"""Paired comparison of two CV score files (train_stageB2 --scores_out format: qkey, qid, cond, split, label, in_tr, in_pc, in_coc,
n_sid, scoreB). Per query: reciprocal rank of the truth (0 beyond rank 25). Classes as in the test definition:
class 1 = C1/C1s queries whose truth keeps library spectra, class 2 = C2 queries (orphan truths, which cannot occur in the test,
removed), class 3 = C3. Reports per class (NP splits by default) mean A, mean B, paired difference with a bootstrap 95% CI that
resamples structures (draws and conditions of one structure are not independent), Wilcoxon p and win/loss/tie counts; class 2 also
reweighted to the expected popularity mix of real class-2 molecules (train_ranker_utils.SID_TARGET); and test-mix estimates.
Usage: python compare_paired.py A.parquet B.parquet [--splits H_np,H_coc,R_nl] [--col_a scoreB --col_b scoreB]"""
import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from train_ranker_utils import SID_BINS, SID_TARGET

MIXES = [(0.16, 0.30, 0.54), (0.16, 0.40, 0.44), (0.28, 0.20, 0.52)]


def per_query(path, col, splits):
    cols = ['qkey', 'qid', 'cond', 'split', 'label', 'in_tr', 'in_pc', 'in_coc', 'n_sid', col]
    d = pd.read_parquet(path, columns=list(dict.fromkeys(cols)))
    if splits:
        d = d[d.split.isin(splits)]
    t = d[d.label]
    lib = t.groupby('qkey').in_tr.max().gt(0)
    orph = set(t[t['cond'].isin(['C1', 'C1s', 'C2']) & (t.in_pc.fillna(0) <= 0) & (t.in_coc.fillna(0) <= 0) & (t.in_tr.fillna(0) <= 0)].qkey)
    rows = []
    for qk, g in d.groupby('qkey', sort=False):
        if qk in orph:
            continue
        cond = g['cond'].iloc[0]
        if g.label.any():
            s = g[col].values.astype(float); tv = s[g.label.values].max(); r = 1 + int((s > tv).sum())
            rr = 1.0 / r if r <= 25 else 0.0; sid = float(g.n_sid.values[g.label.values][0])
        else:
            rr, sid = 0.0, np.nan
        if cond in ('C1', 'C1s'):
            cls = 'class1' if lib.get(qk, False) else 'class2'   # no library spectra left: behaves as class 2
        elif cond == 'C2':
            cls = 'class2'
        else:
            cls = 'class3'
        rows.append(dict(qkey=qk, struct=g.qid.iloc[0].rsplit('_', 1)[0], cls=cls, cond=cond, split=g.split.iloc[0], rr=rr, sid=sid))
    return pd.DataFrame(rows)


def _struct_codes(df):
    codes, uniq = pd.factorize(df.struct)
    return codes, len(uniq)


def boot_mean_diff(df, n=3000, seed=0):
    """95% CI of the pooled mean of d, resampling structures (draws and conditions of one structure are not independent)."""
    codes, k = _struct_codes(df)
    S = np.bincount(codes, weights=df.d.values, minlength=k); C = np.bincount(codes, minlength=k).astype(float)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(k, np.full(k, 1.0 / k), size=n).astype(float)   # bootstrap counts per structure
    return np.percentile((W @ S) / (W @ C), [2.5, 97.5])


def boot_tw_diff(df, n=3000, seed=1):
    """95% CI of the popularity-target-weighted class-2 difference (B - A), resampling structures."""
    codes, k = _struct_codes(df)
    b = pd.cut(df.sid, SID_BINS, labels=False).fillna(-1).astype(int).values
    nb = len(SID_TARGET); w = np.asarray(SID_TARGET)
    Sa = np.zeros((k, nb)); Sb = np.zeros((k, nb)); C = np.zeros((k, nb))
    ok = b >= 0
    np.add.at(Sa, (codes[ok], b[ok]), df.rr_a.values[ok]); np.add.at(Sb, (codes[ok], b[ok]), df.rr_b.values[ok]); np.add.at(C, (codes[ok], b[ok]), 1.0)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(k, np.full(k, 1.0 / k), size=n).astype(float)
    cnt = W @ C
    ma = np.where(cnt > 0, (W @ Sa) / np.maximum(cnt, 1e-12), np.nan); mb = np.where(cnt > 0, (W @ Sb) / np.maximum(cnt, 1e-12), np.nan)
    wm = np.where(np.isfinite(ma), w[None, :], 0.0)
    da = np.nansum(ma * wm, 1) / wm.sum(1); db = np.nansum(mb * wm, 1) / wm.sum(1)
    return np.percentile(db - da, [2.5, 97.5])


def tw(df, c):
    """Popularity-target-weighted class-2 mean of column c."""
    b = pd.cut(df.sid, SID_BINS, labels=False)
    m = df.groupby(b)[c].mean().reindex(range(len(SID_TARGET)))
    w = np.asarray(SID_TARGET)
    ok = m.notna().values
    return float(np.sum(w[ok] * m.values[ok]) / w[ok].sum())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('a'); p.add_argument('b')
    p.add_argument('--splits', default='H_np,H_coc,R_nl')
    p.add_argument('--col_a', default='scoreB'); p.add_argument('--col_b', default='scoreB')
    p.add_argument('--boot', type=int, default=3000)
    a = p.parse_args()
    splits = [s for s in a.splits.split(',') if s]
    A = per_query(a.a, a.col_a, splits); B = per_query(a.b, a.col_b, splits)
    m = A.merge(B[['qkey', 'rr']], on='qkey', suffixes=('_a', '_b'))
    m['d'] = m.rr_b - m.rr_a
    print(f'A = {a.a} [{a.col_a}]\nB = {a.b} [{a.col_b}]\npaired queries {len(m)} (A {len(A)}, B {len(B)}); splits {splits}')
    res = {}
    for cls in ['class1', 'class2', 'class3']:
        x = m[m.cls == cls]
        if not len(x):
            continue
        ci = boot_mean_diff(x, a.boot)
        nz = x.d[x.d.abs() > 1e-12]
        pv = wilcoxon(nz).pvalue if len(nz) > 10 else float('nan')
        res[cls] = (x.rr_a.mean(), x.rr_b.mean())
        print(f'{cls}: n={len(x)} A {x.rr_a.mean():.4f} B {x.rr_b.mean():.4f} diff {x.d.mean():+.4f} CI [{ci[0]:+.4f}, {ci[1]:+.4f}] '
              f'W/L/T {int((x.d > 1e-12).sum())}/{int((x.d < -1e-12).sum())}/{int((x.d.abs() <= 1e-12).sum())} p={pv:.3g}')
        if cls == 'class2':
            ci2 = boot_tw_diff(x, a.boot)
            res['class2_tw'] = (tw(x, 'rr_a'), tw(x, 'rr_b'))
            print(f'   class2 popularity-target-weighted: A {tw(x, "rr_a"):.4f} B {tw(x, "rr_b"):.4f} diff {tw(x, "rr_b") - tw(x, "rr_a"):+.4f} CI [{ci2[0]:+.4f}, {ci2[1]:+.4f}]')
    for s1, s2, s3 in MIXES:
        if 'class1' in res and 'class2_tw' in res:
            c3 = res.get('class3', (0.0, 0.0))
            ea = s1 * res['class1'][0] + s2 * res['class2_tw'][0] + s3 * c3[0]
            eb = s1 * res['class1'][1] + s2 * res['class2_tw'][1] + s3 * c3[1]
            print(f'test-mix {s1:.2f}/{s2:.2f}/{s3:.2f} (class 2 target-weighted): A {ea:.4f} B {eb:.4f} diff {eb - ea:+.4f}')


if __name__ == '__main__':
    main()
