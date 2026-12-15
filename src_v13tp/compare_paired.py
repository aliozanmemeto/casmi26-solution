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


_META = {}


def load_scores(path, col, feats=''):
    """Stage-B score file (train_stageB2 --scores_out), or - with feats - a stage-A out-of-fold file (qid, cond, db_idx, stageA)
    joined with the label and prior columns of the feature tables it was computed on."""
    cols = ['qkey', 'qid', 'cond', 'split', 'label', 'in_tr', 'in_pc', 'in_coc', 'n_sid', col]
    if not feats:
        return pd.read_parquet(path, columns=list(dict.fromkeys(cols)))
    if feats not in _META:
        from train_ranker_utils import _split_map
        m = pd.concat([pd.read_parquet(f, columns=['qid', 'cond', 'db_idx', 'label', 'in_tr', 'in_pc', 'in_coc', 'n_sid'])
                       for f in feats.split(',')], ignore_index=True)
        m['split'] = m.qid.map(_split_map()); m['qkey'] = m.qid + '|' + m['cond'].astype(str)
        _META[feats] = m
    o = pd.read_parquet(path, columns=['qid', 'cond', 'db_idx', col])
    d = _META[feats].merge(o, on=['qid', 'cond', 'db_idx'], how='inner')
    return d[list(dict.fromkeys(cols))]


def per_query(path, col, splits, feats=''):
    """Per-query reciprocal rank and TRUE class (work/true_class.parquet: from the condition's exclusion rule, not from the candidate
    list): truth-missing C1/C1s queries keep their class, C3S is its own class. Hygiene: orphan truths removed; C1/C1s queries with no
    references left are duplicates of the C2 query of the same structure draw (dropped when that C2 query is in the file); C1s queries
    with the same exclusion set as the C1 query of the same draw are the same query twice (dropped when the C1 query is present)."""
    d = load_scores(path, col, feats)
    if splits:
        d = d[d.split.isin(splits)]
    t = d[d.label]
    orph = set(t[t['cond'].isin(['C1', 'C1s', 'C2']) & (t.in_pc.fillna(0) <= 0) & (t.in_coc.fillna(0) <= 0) & (t.in_tr.fillna(0) <= 0)].qkey)
    present = set(d.qkey.unique())
    c2_qids = set(d.qid[d['cond'] == 'C2'])
    tc = _true_class()
    lib = t.groupby('qkey').in_tr.max().gt(0)   # fallback only (queries absent from the true-class table)
    sid_of = _truth_sid()
    rows = []
    for qk, g in d.groupby('qkey', sort=False):
        if qk in orph:
            continue
        cond = g['cond'].iloc[0]; qid = g.qid.iloc[0]; struct = qid.rsplit('_', 1)[0]
        info = tc.get(qk)
        if info is not None:
            cls = info[0]
            if cond in ('C1', 'C1s') and cls == 'class2' and qid in c2_qids:
                continue   # duplicate of the C2 query
            if cond == 'C1s' and info[1] and (qid + '|C1') in present:
                continue   # identical to the C1 query
            in_win = info[2]
        else:
            in_win = np.nan
            if cond in ('C1', 'C1s'):
                cls = 'class1' if lib.get(qk, False) else 'class2'
            elif cond == 'C2':
                cls = 'class2'
            elif cond == 'C3S':
                cls = 'class3s'
            elif cond == 'C3L':
                cls = 'class3l'
            else:
                cls = 'class3'
        if g.label.any():
            s = g[col].values.astype(float); tv = s[g.label.values].max(); r = 1 + int((s > tv).sum())
            rr = 1.0 / r if r <= 25 else 0.0
        else:
            rr = 0.0
        rows.append(dict(qkey=qk, struct=struct, cls=cls, cond=cond, split=g.split.iloc[0], rr=rr, sid=sid_of.get(struct, np.nan),
                         in_window=in_win))
    out = pd.DataFrame(rows)
    if len(out):
        out['obscure'] = out.struct.map(_truth_doc()).eq(True).values
        out['n_spec'] = out.qkey.str.split('|').str[0].map(_n_spec()).values
    fx = os.environ.get('CASMI_EXCLUDE_FLAGS', '')   # 2026-10-27 clean decision metric: drop CV-only artefact query sets
    if fx and len(out):   # (work/flags_all/flags_qid.parquet: precursor > 10 ppm, chimeric / formula-inconsistent, twins, uninformative)
        _f = pd.read_parquet(fx, columns=['qid', 'flag']); bad = set(_f.qid[_f.flag.astype(bool)])
        keep = ~out.qkey.str.split('|').str[0].isin(bad).values
        print(f'[compare_paired] CASMI_EXCLUDE_FLAGS: dropped {int((~keep).sum())} of {len(out)} queries (flagged query sets)', file=sys.stderr)
        out = out[keep].reset_index(drop=True)
    return out


def _true_class():
    if 'tc' not in _DOC:
        f = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work', 'true_class.parquet')
        if os.path.exists(f):
            t = pd.read_parquet(f, columns=['qkey', 'true_class', 'dup_of_C1', 'in_window'])
            _DOC['tc'] = {k: (c, bool(dp), bool(w) if w == w else np.nan) for k, c, dp, w in zip(t.qkey, t.true_class, t.dup_of_C1, t.in_window)}
        else:
            _DOC['tc'] = {}
    return _DOC['tc']


def _truth_sid():
    if 'sid' not in _DOC:
        f = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work', 'truth_doc.parquet')
        _DOC['sid'] = pd.read_parquet(f, columns=['struct', 'n_sid']).set_index('struct').n_sid.to_dict() if os.path.exists(f) else {}
    return _DOC['sid']


def _n_spec():
    if 'k' not in _DOC:
        d = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work')
        _DOC['k'] = pd.concat([pd.read_parquet(os.path.join(d, f), columns=['qid', 'k']) for f in ['queries_H.parquet', 'queries_R.parquet']]
                              ).drop_duplicates('qid').set_index('qid').k
    return _DOC['k']


# Spectra per molecule on the test (visible test.parquet, same design as the hidden test: 1-16, median 3) vs simulated queries
# (31.7% single-spectrum vs 13.8%): J_obs_ns reweights every query to the test distribution of spectra per molecule.
NS_BINS = [0, 1, 2, 4, 1000]
NS_TARGET = np.array([0.138, 0.242, 0.512, 0.108])


def ns_weights(m):
    """Per-query weights moving each class's spectra-per-molecule distribution to NS_TARGET (computed within each class, so the
    class mix of the file does not leak into the weights)."""
    b = pd.cut(m.n_spec, NS_BINS, labels=False).fillna(1).astype(int).values
    w = np.zeros(len(m))
    for c in pd.unique(m.cls):
        sel = (m.cls == c).values
        cv = np.bincount(b[sel], minlength=len(NS_TARGET)) / max(sel.sum(), 1)
        w[sel] = np.where(cv[b[sel]] > 0, NS_TARGET[b[sel]] / np.maximum(cv[b[sel]], 1e-9), 0.0)
    return w


_DOC = {}


def _truth_doc():
    """struct -> obscure flag (truth documentation in the range of real class-2 molecules; build_truth_doc.py)."""
    if 'm' not in _DOC:
        f = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work', 'truth_doc.parquet')
        _DOC['m'] = pd.read_parquet(f, columns=['struct', 'obscure']).set_index('struct').obscure if os.path.exists(f) else pd.Series(dtype=bool)
    return _DOC['m']


def _struct_codes(df):
    codes, uniq = pd.factorize(df.struct)
    return codes, len(uniq)


def boot_mean_diff_w(x, w, nboot):
    """Bootstrap CI of a weighted mean difference, resampling structures."""
    rng_ = np.random.default_rng(1)
    codes, uq = pd.factorize(x.struct); k = len(uq)
    S = np.bincount(codes, weights=x.d.values * w, minlength=k); C = np.bincount(codes, weights=w, minlength=k)
    W = rng_.multinomial(k, np.full(k, 1 / k), size=nboot).astype(float); bs = (W @ S) / np.maximum(W @ C, 1e-12)
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)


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


def boot_J(m, e, n=3000, seed=2):
    """Joint structure bootstrap of dJ = e1*dC1 + e2*dC2 (+ e3*dC3), with C2 plain (J_plain) or popularity-target-weighted (J_tw):
    every replicate resamples structures once for all classes. Returns {name: (point, se, lo, hi)}."""
    codes, k = _struct_codes(m)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(k, np.full(k, 1.0 / k), size=n).astype(float)
    ones = np.ones((1, k))

    def cls_mean(mask, wq=None):   # point estimate and bootstrap replicates of the (optionally query-weighted) class mean difference
        wq = np.ones(len(m)) if wq is None else wq
        S = np.bincount(codes[mask], weights=(m.d.values * wq)[mask], minlength=k); C = np.bincount(codes[mask], weights=wq[mask], minlength=k)
        return float(S.sum() / max(C.sum(), 1e-12)), (W @ S) / np.maximum(W @ C, 1e-12)

    def tw_mean(mask):
        b = pd.cut(m.sid, SID_BINS, labels=False).fillna(-1).astype(int).values
        ok = mask & (b >= 0); nb = len(SID_TARGET); w = np.asarray(SID_TARGET)
        S = np.zeros((k, nb)); C = np.zeros((k, nb))
        np.add.at(S, (codes[ok], b[ok]), m.d.values[ok]); np.add.at(C, (codes[ok], b[ok]), 1.0)
        out = []
        for Wm in (ones, W):
            cnt = Wm @ C; mb = np.where(cnt > 0, (Wm @ S) / np.maximum(cnt, 1e-12), 0.0); wm = np.where(cnt > 0, w[None, :], 0.0)
            out.append((mb * wm).sum(1) / np.maximum(wm.sum(1), 1e-12))
        return float(out[0][0]), out[1]

    cl = m.cls.values
    p1, b1 = cls_mean(cl == 'class1'); p2, b2 = cls_mean(cl == 'class2'); q2, t2 = tw_mean(cl == 'class2')
    obs = m.obscure.values.astype(bool) if 'obscure' in m else np.zeros(len(m), bool)
    o2, ob2 = cls_mean((cl == 'class2') & obs) if ((cl == 'class2') & obs).any() else (np.nan, np.full(n, np.nan))
    if 'n_spec' in m and ((cl == 'class2') & obs).any():
        wns = ns_weights(m)
        p1n, b1n = cls_mean(cl == 'class1', wns); o2n, ob2n = cls_mean((cl == 'class2') & obs, wns)
        p3n, b3n = cls_mean(cl == 'class3', wns) if (cl == 'class3').any() else (0.0, np.zeros(n))
    else:
        p1n = o2n = p3n = np.nan; b1n = ob2n = b3n = np.full(n, np.nan)
    has3 = (cl == 'class3').any()
    p3, b3 = cls_mean(cl == 'class3') if has3 else (0.0, np.zeros(n))
    res = {}
    for name, pt, bs in (('J_plain', e[0] * p1 + e[1] * p2 + e[2] * p3, e[0] * b1 + e[1] * b2 + e[2] * b3),
                         ('J_tw', e[0] * p1 + e[1] * q2 + e[2] * p3, e[0] * b1 + e[1] * t2 + e[2] * b3),
                         ('J_obs', e[0] * p1 + e[1] * o2 + e[2] * p3, e[0] * b1 + e[1] * ob2 + e[2] * b3),
                         ('J_obs_ns', e[0] * p1n + e[1] * o2n + e[2] * p3n, e[0] * b1n + e[1] * ob2n + e[2] * b3n)):
        if not np.isfinite(pt):
            continue
        res[name] = (pt, float(bs.std()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
    return res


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
    p.add_argument('--oof_feats', default='', help='A and B are stage-A out-of-fold files (column stageA); labels from these tables')
    p.add_argument('--oof_feats_b', default='', help='tables for B when they differ from A (e.g. rebuild check: v7 vs v8 OOF)')
    p.add_argument('--b_only_zero', action='store_true', help='queries only in B score 0 for A (generation vs database-only: A cannot\n'
                   'answer class-3 queries at all)')
    p.add_argument('--ledger', default='', help='append one CSV row (tuning ledger) with the class and J differences')
    p.add_argument('--id', default=''); p.add_argument('--block', default=''); p.add_argument('--variant', default='')
    p.add_argument('--e', default='0.164,0.335,0.078', help='class weights e1,e2,e3 of J (public-LB units, refit from class probes)')
    p.add_argument('--lockbox', default='exclude', choices=['exclude', 'only', 'all'],
                   help='20%% of structures (md5("lockbox:" + struct) mod 5 == 0) are held out of tuning decisions')
    a = p.parse_args()
    splits = [s for s in a.splits.split(',') if s]
    if a.oof_feats and a.col_a == 'scoreB':
        a.col_a = a.col_b = 'stageA'
    A = per_query(a.a, a.col_a, splits, a.oof_feats); B = per_query(a.b, a.col_b, splits, a.oof_feats_b or a.oof_feats)
    if a.b_only_zero:   # class-3 queries exist only for the generating model; the other one ranks no candidate of theirs
        extra = B[~B.qkey.isin(set(A.qkey))].copy()
        A = pd.concat([A, extra.assign(rr=0.0)], ignore_index=True)
    m = A.merge(B[['qkey', 'rr']], on='qkey', suffixes=('_a', '_b'))
    m['d'] = m.rr_b - m.rr_a
    import hashlib
    lock = m.struct.map(lambda x: int(hashlib.md5(f'lockbox:{x}'.encode()).hexdigest()[:8], 16) % 5 == 0)
    if a.lockbox != 'all':
        m = m[~lock] if a.lockbox == 'exclude' else m[lock]
    print(f'A = {a.a} [{a.col_a}]\nB = {a.b} [{a.col_b}]\npaired queries {len(m)} (A {len(A)}, B {len(B)}); splits {splits}; lockbox {a.lockbox}')
    res = {}; row = dict(id=a.id, block=a.block, variant=a.variant, a=os.path.basename(a.a), b=os.path.basename(a.b), n=len(m),
                         changed=round(float((m.d.abs() > 1e-12).mean()), 4))
    if 'obscure' in m:
        m['cls_obs'] = np.where((m.cls == 'class2') & m.obscure, 'class2_obs', '')
    for cls in ['class1', 'class2', 'class2_obs', 'class3', 'class3s', 'class3l']:
        x = m[m.cls_obs == cls] if cls == 'class2_obs' else m[m.cls == cls]
        if not len(x):
            continue
        ci = boot_mean_diff(x, a.boot)
        nz = x.d[x.d.abs() > 1e-12]
        pv = wilcoxon(nz).pvalue if len(nz) > 10 else float('nan')
        res[cls] = (x.rr_a.mean(), x.rr_b.mean())
        row.update({f'd_{cls}': round(float(x.d.mean()), 5), f'd_{cls}_lo': round(float(ci[0]), 5), f'd_{cls}_hi': round(float(ci[1]), 5)})
        print(f'{cls}: n={len(x)} A {x.rr_a.mean():.4f} B {x.rr_b.mean():.4f} diff {x.d.mean():+.4f} CI [{ci[0]:+.4f}, {ci[1]:+.4f}] '
              f'W/L/T {int((x.d > 1e-12).sum())}/{int((x.d < -1e-12).sum())}/{int((x.d.abs() <= 1e-12).sum())} p={pv:.3g}')
        if cls == 'class2_obs':   # obscure truths reweighted to the real class-2 source mix (probes: ~71% COCONUT, ~29% PubChem-only;
            # CV obscure truths are ~40% COCONUT)
            # COCONUT membership of the TRUTH STRUCTURE from work/splits.parquet (index ik14_metric = the qid prefix), not of its labelled
            # list row (queries whose truth missed the shortlist have none; audit 2026-10-26) and not truth_doc.in_coc (wrong for 181 of
            # 10,127 structures; lever-map critic 2026-10-27); list rows only as fallback
            tdf = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work', 'splits.parquet')
            tcs = pd.read_parquet(tdf, columns=['in_coc']).in_coc.astype(bool) if os.path.exists(tdf) else pd.Series(dtype=bool)
            tc = load_scores(a.a, a.col_a, a.oof_feats)
            tc = tc[tc.label].groupby('qkey').in_coc.max().gt(0)
            coc = x.struct.map(tcs).fillna(x.qkey.map(tc)).fillna(False).values.astype(bool)
            if 0 < coc.mean() < 1:
                wm = np.where(coc, 0.71 / coc.mean(), 0.29 / (1 - coc.mean()))
                cm = boot_mean_diff_w(x, wm, a.boot)
                row.update(d_class2_obs_mix=round(float(np.average(x.d, weights=wm)), 5))
                print(f'   class2_obs reweighted to the real source mix (COCONUT 0.71; CV {coc.mean():.2f}): A {np.average(x.rr_a, weights=wm):.4f} '
                      f'B {np.average(x.rr_b, weights=wm):.4f} diff {np.average(x.d, weights=wm):+.4f} CI [{cm[0]:+.4f}, {cm[1]:+.4f}]')
        if cls == 'class2':
            ci2 = boot_tw_diff(x, a.boot)
            row.update(d_class2_tw=round(tw(x, 'rr_b') - tw(x, 'rr_a'), 5), d_class2_tw_lo=round(float(ci2[0]), 5), d_class2_tw_hi=round(float(ci2[1]), 5))
            res['class2_tw'] = (tw(x, 'rr_a'), tw(x, 'rr_b'))
            print(f'   class2 popularity-target-weighted: A {tw(x, "rr_a"):.4f} B {tw(x, "rr_b"):.4f} diff {tw(x, "rr_b") - tw(x, "rr_a"):+.4f} CI [{ci2[0]:+.4f}, {ci2[1]:+.4f}]')
            if os.path.exists('work/docshift_w.parquet'):   # documentation-shift importance weights (build_docshift_w.py: truths
                # reweighted to the documentation of COCONUT structures without public spectra = the real class-2 population)
                dw = x.struct.map(pd.read_parquet('work/docshift_w.parquet').set_index('struct').w).fillna(1.0).values
                cd = boot_mean_diff_w(x, dw, a.boot)
                row.update(d_class2_dw=round(float(np.average(x.d, weights=dw)), 5))
                print(f'   class2 documentation-shift-weighted: A {np.average(x.rr_a, weights=dw):.4f} B {np.average(x.rr_b, weights=dw):.4f} '
                      f'diff {np.average(x.d, weights=dw):+.4f} CI [{cd[0]:+.4f}, {cd[1]:+.4f}]')
    # reach-matched class 3 (2026-10-25): CV truths are far more reachable than real novel molecules (library one-edit parent 48.6%
    # vs 3.6%, any database parent 86.4% vs 51.8%); class3R = C3 queries whose truth has no library parent, weighted so that the
    # database-parent share matches novel-like natural products (0.50)
    if (m.cls == 'class3l').any() and os.path.exists('work/class3_reach_struct.parquet'):   # C3L: library relatives hidden by construction
        rs = pd.read_parquet('work/class3_reach_struct.parquet').set_index('struct')
        x = m[m.cls == 'class3l'].copy()
        db1 = x.struct.map(rs.db1).eq(True).values; sh = db1.mean()
        w = np.where(db1, 0.50 / max(sh, 1e-9), 0.50 / max(1 - sh, 1e-9))
        print(f'class3l reweighted to DB-parent reach 0.50 (CV share {sh:.3f}): A {np.average(x.rr_a, weights=w):.4f} '
              f'B {np.average(x.rr_b, weights=w):.4f} diff {np.average(x.d, weights=w):+.4f}')
        row.update(d_class3l_w=round(float(np.average(x.d, weights=w)), 5))
    if (m.cls == 'class3').any() and os.path.exists('work/class3_reach_struct.parquet'):
        rs = pd.read_parquet('work/class3_reach_struct.parquet').set_index('struct')
        x = m[(m.cls == 'class3') & m.struct.map(rs.lib1).eq(False).values].copy()
        if len(x):
            db1 = x.struct.map(rs.db1).eq(True).values
            sh = db1.mean() if len(x) else 0.5
            w = np.where(db1, 0.50 / max(sh, 1e-9), 0.50 / max(1 - sh, 1e-9))
            ci = boot_mean_diff(x, a.boot)
            print(f'class3R (no library parent; n={len(x)}, DB-parent share {sh:.3f}): A {x.rr_a.mean():.4f} B {x.rr_b.mean():.4f} diff '
                  f'{x.d.mean():+.4f} CI [{ci[0]:+.4f}, {ci[1]:+.4f}] | reweighted to DB reach 0.50: A {np.average(x.rr_a, weights=w):.4f} '
                  f'B {np.average(x.rr_b, weights=w):.4f} diff {np.average(x.d, weights=w):+.4f}')
            row.update(d_class3R=round(float(x.d.mean()), 5), d_class3R_w=round(float(np.average(x.d, weights=w)), 5))
    e = [float(x) for x in a.e.split(',')]
    for name, (pt, se, lo, hi) in boot_J(m[m.cls.isin(['class1', 'class2', 'class3'])].reset_index(drop=True), e, a.boot).items():
        print(f'{name} (e={a.e}{"" if (m.cls == "class3").any() else ", no class 3"}): dJ {pt:+.5f} SE {se:.5f} z {pt / max(se, 1e-12):+.2f} '
              f'CI [{lo:+.5f}, {hi:+.5f}]')
        row.update({f'd{name}': round(pt, 6), f'd{name}_se': round(se, 6), f'd{name}_z': round(pt / max(se, 1e-12), 3)})
    if a.ledger:
        import csv
        new = not os.path.exists(a.ledger)
        cols = ['id', 'block', 'variant', 'a', 'b', 'n', 'changed', 'dJ_plain', 'dJ_plain_se', 'dJ_plain_z', 'dJ_tw', 'dJ_tw_se', 'dJ_tw_z',
                'd_class1', 'd_class1_lo', 'd_class1_hi', 'd_class2', 'd_class2_lo', 'd_class2_hi', 'd_class2_tw', 'd_class2_tw_lo',
                'd_class2_tw_hi', 'd_class3', 'd_class3_lo', 'd_class3_hi', 'lockbox']
        row['lockbox'] = a.lockbox
        with open(a.ledger, 'a', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
            if new:
                w.writeheader()
            w.writerow(row)
        print('ledger row appended to', a.ledger)
        lo = a.ledger.replace('.csv', '_obs.csv'); newo = not os.path.exists(lo)
        colo = ['id', 'block', 'variant', 'a', 'b', 'n', 'd_class2_obs', 'd_class2_obs_lo', 'd_class2_obs_hi', 'dJ_obs', 'dJ_obs_se', 'dJ_obs_z', 'lockbox']
        with open(lo, 'a', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=colo, extrasaction='ignore')
            if newo:
                w.writeheader()
            w.writerow(row)
    for s1, s2, s3 in MIXES:
        if 'class1' in res and 'class2_tw' in res:
            c3 = res.get('class3', (0.0, 0.0))
            ea = s1 * res['class1'][0] + s2 * res['class2_tw'][0] + s3 * c3[0]
            eb = s1 * res['class1'][1] + s2 * res['class2_tw'][1] + s3 * c3[1]
            print(f'test-mix {s1:.2f}/{s2:.2f}/{s3:.2f} (class 2 target-weighted): A {ea:.4f} B {eb:.4f} diff {eb - ea:+.4f}')


if __name__ == '__main__':
    main()
