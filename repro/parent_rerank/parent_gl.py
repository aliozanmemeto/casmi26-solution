"""Forward-model feature for parent selection, kill test (2026-11-01; rule in docs/RESULTS.md 'GLACIER parent feature'). C3S tasks with a strict true parent. Top rows by the deployed out-of-fold ranker,
GLACIER FT3 prediction of each parent, similarity to the query with and without the parent-to-query mass shift (specsim.hybrid_entropy). Writes work/pg_1101/feats.parquet in batches. No model is trained here."""
import sys, os, json, time, hashlib, pickle
R = os.path.join(os.path.abspath(os.environ.get('CASMI_ROOT') or os.getcwd()), '')   # project root: env CASMI_ROOT, else the current directory (work/pg_1101/parent_gl.py had the fixed path)
for p in (R + 'ext/dgl_stub', R + 'ext/ms-pred/src', R + 'src_v13'):
    sys.path.insert(0, p)
os.chdir(R)
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
from pipeline import prep_peaks
from glacier_feat import GlacierScorer, ALL_ADDUCTS, coalesce, merge_avg
from specsim import cosine_greedy, entropy_sim, hybrid_entropy
from structdb import StructDB
NT, TOP, BS = int(sys.argv[1]), int(sys.argv[2]), 40; W = 'work/'; PR = W + 'parent_ranker_v13/'; O = W + 'pg_1101/'; t0 = time.time()
os.makedirs(O, exist_ok=True)   # work/pg_1101 was created by hand on 2026-11-01 (transcript line 69647)
K = pd.read_parquet(PR + 'oof_ranks.parquet'); K = K[(K['cond'] == 'C3S') & K.strict_model.notna() & np.isfinite(K.strict_model.astype(float))].copy()
K['h'] = K.qid.map(lambda x: hashlib.md5(f'pg1101:{x}'.encode()).hexdigest()); K = K.sort_values('h').head(NT).reset_index(drop=True); print('tasks', len(K), 'of C3S strict', flush=True)
T = pd.read_parquet(PR + 'oof_tasks.parquet'); tk = K.task.values; tset = pa.array(tk.astype(np.int64))
parts = []
for b in pq.ParquetFile(PR + 'oof.parquet').iter_batches(batch_size=4_000_000, columns=['task', 'db_row', 'label', 'oof']):
    parts.append(b.filter(pc.is_in(b.column('task'), value_set=tset)).to_pandas())
D = pd.concat(parts, ignore_index=True); del parts; print('oof rows', len(D), f'{time.time() - t0:.0f}s', flush=True)
qset = pa.array(sorted(set(K.qid))); ex = []
f = pq.ParquetFile(PR + 'dump_v11.parquet')
for rg in range(f.metadata.num_row_groups):
    t = f.read_row_group(rg, columns=['qid', 'cond', 'db_row', 'smiles', 'M', 'excl', 'pool']); qc = pc.cast(t['qid'], pa.string()); m = pc.and_(pc.and_(pc.is_in(qc, value_set=qset), pc.equal(pc.cast(t['cond'], pa.string()), 'C3S')), t['pool']); s = t.filter(m)
    if s.num_rows:
        ex.append(pd.DataFrame(dict(qid=pc.cast(s['qid'], pa.string()).to_pylist(), db_row=s['db_row'].to_numpy(), smiles=s['smiles'].to_pylist(), M=s['M'].to_numpy(), excl=s['excl'].to_numpy(zero_copy_only=False))))
    del t
E_ = pd.concat(ex, ignore_index=True); del ex; print('dump rows', len(E_), f'{time.time() - t0:.0f}s', flush=True)
D = D.merge(K[['task', 'qid', 'lib1', 'strict_model']], on='task').merge(E_, on=['qid', 'db_row'], how='left'); assert D.smiles.notna().all(), 'rows missing from the dump'; del E_
D = D[~D.excl.astype(bool)].copy(); D['rk'] = D.groupby('task').oof.rank(method='first', ascending=False)
bad = 0
for tid, g in D[D.label].groupby('task'):
    r = int(g.rk.min()); bad += abs(r - float(K.strict_model[K.task == tid].iloc[0])) > 2
print(f'IDENTITY strict rank disagreements over 2 positions: {bad} of {len(K)} | sample strict recall@80 {float((D[D.label].groupby("task").rk.min() <= 80).sum() / len(K)):.4f}', flush=True)
D.to_parquet(O + 'all_rows.parquet'); S = D[D.rk <= TOP].copy(); print('rows to score', len(S), flush=True)
DB = StructDB(W + 'structdb2'); S['mono'] = np.asarray(DB.mono[S.db_row.values.astype(np.int64)]); S['dm'] = S.M.values - S.mono.values
DS = pd.read_parquet(W + 'train_ds.parquet', columns=['spec_idx', 'adduct_id', 'prec_mz']); ADD = json.load(open(W + 'vocab.json'))['ADDUCT_LIST']
CE_ALL = pd.read_parquet('data/comp/train.parquet', columns=['collision_energy_ev']).collision_energy_ev.values
MZ = np.load(W + 'spec_mz.npy', mmap_mode='r'); IT = np.load(W + 'spec_int.npy', mmap_mode='r'); OFF = np.load(W + 'spec_off.npy', mmap_mode='r')
q = pd.concat([pd.read_parquet(W + f, columns=['qid', 'rows']) for f in ['queries_H.parquet', 'queries_R.parquet']]).drop_duplicates('qid').set_index('qid')
def spectra_of(qid):
    out = []
    for r in np.asarray(q.loc[qid, 'rows'])[:5]:
        i = DS.spec_idx.values[r]; a, e = OFF[i], OFF[i + 1]; p = DS.prec_mz.values[r]; mz, it = prep_peaks(np.asarray(MZ[a:e]), np.asarray(IT[a:e]), p); ce = CE_ALL[i]
        ce = list(dict.fromkeys(float(np.round(x)) for x in ce)) if ce is not None and len(ce) else [30.0]
        out.append(dict(mz=mz, it=it, prec=float(p), adduct=ADD[DS.adduct_id.values[r]], ce=ce))
    return out
gs = GlacierScorer(R + 'work/glacier_ft3_slim.ckpt', workers=4, batch_size=64, proxy=ALL_ADDUCTS); G = dict(tuple(S.groupby('task', sort=False))); ids = list(G); done = []; t1 = time.time()
if os.path.exists(O + 'feats.parquet'):
    p0 = pd.read_parquet(O + 'feats.parquet'); done = [p0]; have = set(p0.task); ids = [i for i in ids if i not in have]; print('resuming, tasks done', len(have), 'left', len(ids), flush=True)
for b in range(0, len(ids), BS):
    ents = []; sp = {}
    for tid in ids[b:b + BS]:
        g = G[tid]; sp[tid] = spectra_of(g.qid.iloc[0]); ents += gs.entries_for(str(tid), sp[tid], g.smiles.tolist())
    pred = gs.predict(ents)
    for tid in ids[b:b + BS]:
        g = G[tid]; n = len(g); A = np.full((3, n, len(sp[tid])), np.nan); dm = g.dm.values
        for si, s in enumerate(sp[tid]):
            keep = s['it'] >= .005; qmz = np.asarray(s['mz'])[keep]; qw = np.sqrt(np.asarray(s['it'])[keep].astype(np.float64))
            for ci in range(n):
                p_ = [pred.get(f'{tid}|{si}|{ci}|{float(ce)}') for ce in s['ce']]; p_ = [coalesce(x[0], np.clip(x[1], 0, None)) for x in p_ if x is not None]
                if not p_ or not len(qmz):
                    continue
                pm, pw = merge_avg(p_) if len(p_) > 1 else p_[0]
                if not len(pm) or pw.sum() <= 0:
                    continue
                A[0, ci, si] = cosine_greedy(qmz, qw, pm, pw, .01)[0]; A[1, ci, si] = entropy_sim(qmz, qw, pm, pw, .01); A[2, ci, si] = hybrid_entropy(qmz, qw, pm, pw, .01, float(dm[ci]))
        with np.errstate(all='ignore'):
            import warnings; warnings.simplefilter('ignore'); f_ = np.nanmean(A, 2)
        done.append(pd.DataFrame(dict(task=tid, db_row=g.db_row.values, cos=f_[0], ent=f_[1], hyb=f_[2])))
    pd.concat(done, ignore_index=True).to_parquet(O + 'feats.parquet')
    print(f'{min(b + BS, len(ids))}/{len(ids)} tasks | entries {len(ents)} | {time.time() - t1:.0f}s', flush=True); del pred
print('PG_DONE', round(time.time() - t0), flush=True)
