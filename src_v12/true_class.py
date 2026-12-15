"""True class of every CV query, from the condition's exclusion rule (run_features.work1), independent of any candidate list
(review 2026-10-25: compare_paired / probe_expect took the class from the list, so truth-missing C1/C1s queries and C3S queries were
booked as class 2). For each query and condition:
  allt  = library rows of the truth (standard IK14) + rows of metric-identical copies (metric IK14)
  excl  = C2: all of allt; C1: allt within the query's source library; C1s: none; always + the query rows + identical copies of the
          query spectra (any annotation; CASMI_COPY_EXCL=1 in every table build)
  class = class 1 iff allt minus excl is non-empty (C1/C1s); C2 -> class 2; C3 -> class 3; C3S -> class3s; C3L -> class3l
Also: n_refs_left, an exclusion-set hash (identical C1/C1s pairs are the same query twice) and whether the truth's database mass lies
within the 10-ppm window of the query's consensus neutral mass (with the CV precursor noise), i.e. whether the query is answerable.
Writes work/true_class.parquet (qkey = qid|cond). Usage: python true_class.py [--workers 12]"""
import sys, os, argparse, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from multiprocessing import get_context

p = argparse.ArgumentParser()
p.add_argument('--workers', type=int, default=12)
a = p.parse_args()
W = 'work'
DS = pd.read_parquet(f'{W}/train_ds.parquet', columns=['spec_idx', 'adduct_id', 'prec_mz', 'lib', 'ik14'])
STD = pd.read_parquet(f'{W}/train_meta2.parquet', columns=['inchikey14']).inchikey14.values[DS.spec_idx.values]
BY_STD = pd.Series(np.arange(len(DS))).groupby(STD).indices
BY_MET = pd.Series(np.arange(len(DS))).groupby(DS.ik14.values).indices
LIBV = DS.lib.values
PREC_NOISE = np.load(f'{W}/cv_prec_noise.npy')
import json
ADD = json.load(open(f'{W}/vocab.json'))['ADDUCT_LIST']
from chem_utils import neutral_mass
from pipeline import Library
LIB = None


def init():
    global LIB
    LIB = Library(W)


def work(item):
    qid, src_lib, rows = item
    rows = np.asarray(rows)
    struct = qid.rsplit('_', 1)[0]
    tstd = STD[rows[0]]
    allt = np.union1d(BY_STD.get(tstd, np.zeros(0, int)), BY_MET.get(struct, np.zeros(0, int)))
    copies = LIB.copy_rows(rows)
    base = np.union1d(rows, copies)
    out = []
    for cond in ('C1', 'C1s', 'C2'):
        if cond == 'C2':
            excl = np.union1d(allt, base)
        elif cond == 'C1':
            excl = np.union1d(allt[LIBV[allt] == src_lib], base)
        else:
            excl = base
        left = np.setdiff1d(allt, excl)
        h = hashlib.md5(np.sort(excl).astype(np.int64).tobytes()).hexdigest()[:16]
        out.append((qid, cond, len(left), h))
    # consensus neutral mass (median over the query spectra, CV precursor noise as in run_features.query_spectra)
    ms = [neutral_mass(DS.prec_mz.values[r] * (1 + PREC_NOISE[r] * 1e-6), ADD[DS.adduct_id.values[r]]) for r in rows]
    return out, float(np.median(ms)), tstd


if __name__ == '__main__':
    qs = pd.concat([pd.read_parquet(f'{W}/{f}', columns=['qid', 'src_lib', 'rows', 'split']) for f in ['queries_H.parquet', 'queries_R.parquet']]
                   ).drop_duplicates('qid').reset_index(drop=True)
    items = list(zip(qs.qid, qs.src_lib, qs.rows))
    with get_context('fork').Pool(a.workers, initializer=init) as pool:
        res = pool.map(work, items, chunksize=64)
    recs, mass = [], {}
    for (out, M, tstd), qid in zip(res, qs.qid):
        recs += out; mass[qid] = (M, tstd)
    t = pd.DataFrame(recs, columns=['qid', 'cond', 'n_refs_left', 'excl_hash'])
    t['true_class'] = np.where(t['cond'] == 'C2', 'class2', np.where(t.n_refs_left > 0, 'class1', 'class2'))
    t3 = t[t['cond'] == 'C2'].copy()
    t = pd.concat([t, t3.assign(cond='C3', true_class='class3'), t3.assign(cond='C3S', true_class='class3s'),
                   t3.assign(cond='C3L', true_class='class3l')], ignore_index=True)
    # answerable: the truth's database mass within 10 ppm of the consensus mass (truth DB row via the standard IK14)
    from structdb import StructDB
    DB = StructDB(f'{W}/structdb2')
    tr = np.flatnonzero(np.asarray(DB.f['in_tr']) > 0)
    ikm = {(k.decode() if isinstance(k, bytes) else str(k)): float(m) for k, m in zip(np.asarray(DB.ik14[tr]), np.asarray(DB.mono[tr]))}
    q_m = pd.DataFrame([(q, M, ikm.get(ts, np.nan)) for q, (M, ts) in mass.items()], columns=['qid', 'qmass', 'tmass'])
    q_m['in_window'] = (np.abs(q_m.qmass - q_m.tmass) / q_m.tmass * 1e6 <= 10.0)
    t = t.merge(q_m[['qid', 'in_window']], on='qid', how='left')
    t['split'] = t.qid.map(dict(zip(qs.qid, qs.split)))
    t['qkey'] = t.qid + '|' + t['cond']
    # identical C1 / C1s pairs: same exclusion set -> the same query twice
    piv = t[t['cond'].isin(['C1', 'C1s'])].pivot(index='qid', columns='cond', values='excl_hash')
    same = set(piv.index[piv.C1 == piv.C1s]) if {'C1', 'C1s'} <= set(piv.columns) else set()
    t['dup_of_C1'] = (t['cond'] == 'C1s') & t.qid.isin(same)
    t.to_parquet(f'{W}/true_class.parquet', index=False)
    np_ = t[t.split.isin(['H_np', 'H_coc', 'R_nl'])]
    print(np_.groupby(['cond', 'true_class']).size().unstack(fill_value=0).to_string())
    print('in window:', round(float(t.drop_duplicates('qid').in_window.mean()), 4), '| identical C1/C1s pairs:', len(same))
