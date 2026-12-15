"""Labels for the learned database-edit parent ranker (v13). Input: a candidate dump written by gen_stageB_data --dump_parents (production
references and exclusions of C3S / C3L tasks; genpool.dbpar_candidates rows). Per task the truth is the query's STRUCT-ROW structure
(train_struct_rep row truth_sr = train_ds.struct_row of the query's first spectrum; its ik14_metric must equal the qid prefix), and a
candidate is a TRUE PARENT when its forward generation at the query mass reproduces the truth's metric key: some product of
transforms.transform_products(candidate SMILES, M) (exactly the call genpool.generate makes for gen_src 3) has the truth's heavy-atom
composition and canon_ik14 == truth metric IK14 (the pipeline's metric-label rule, gen_stageB_data.cpu_part2 / fix_labels).
Bounded check (cost): only candidates flagged by the inverse-edit search (class3_reach.neighbours of the truth: every single edit of the
generator vocabulary, any mass; a candidate is flagged when its standard IK14 is one of those products) plus every POOL row with Morgan
Tanimoto >= --tan_thr (0.5) to the truth are forward-checked; all others are negatives. --full_check N re-checks EVERY pool row of the first
N tasks and reports the positives the bounded rule missed.
Also per row: t_tan (Morgan Tanimoto to the truth), near (t_tan >= 0.7 by the production C3S rule: the 'strict' arm), inv, checked; per
task lib1 (a one-edit neighbour of the truth is a training-library structure: the no-library subset is lib1 == False).
Output: <out> = one row per dumped candidate IN THE DUMP'S ROW ORDER (qid, cond, db_row, pool, label, t_tan, near, inv, checked, lib1;
parent_ranker_train aligns it with the dump by position), <out>_tasks.parquet (per-task counts, timings), <out>.json (summary).
The dump is streamed by row group (memory ~ one row group); tasks are labelled in batches by --workers processes.
Usage (from the project root): python src_v13/parent_ranker_label.py --dump D.parquet [--out D_labels.parquet] [--workers 4] [--full_check 5]"""
import sys, os, argparse, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--dump', required=True)
ap.add_argument('--out', default='')
ap.add_argument('--workers', type=int, default=1)
ap.add_argument('--tan_thr', type=float, default=0.5, help='pool rows at or above this Morgan Tanimoto to the truth are forward-checked')
ap.add_argument('--full_check', type=int, default=0, help='forward-check every pool row of the first N tasks (measures what the bounded rule misses)')
ap.add_argument('--limit', type=int, default=0, help='label only the first N tasks (tests)')
A = ap.parse_args()
OUT = A.out or A.dump.replace('.parquet', '_labels.parquet')
SIDE = json.load(open(A.dump.replace('.parquet', '.json')))
os.environ['GEN_VERSION'] = str(SIDE['cand']['gen_version'])   # transforms vocabulary of the generator that wrote the dump
W = 'work'
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
RDLogger.DisableLog('rdApp.*')
import transforms as TF
assert TF.GEN_VERSION == SIDE['cand']['gen_version']
from metric import canon_ik14
from chem_utils import heavy_key
from fingerprints import mol_from_smiles, _morgan
from structdb import StructDB
DB = StructDB(SIDE.get('structdb') or f'{W}/structdb2')
REP = pd.read_parquet(f'{W}/train_struct_rep.parquet')
FPK = np.load(f'{W}/train_struct_fp_packed.npy', mmap_mode='r')
_ds = pd.read_parquet(f'{W}/train_ds.parquet', columns=['spec_idx'])
LIBK = set(pd.read_parquet(f'{W}/train_meta2.parquet', columns=['inchikey14']).inchikey14.values[_ds.spec_idx.values])   # library std IK14
del _ds


def std_ik14(smi):
    m = Chem.MolFromSmiles(smi)
    return Chem.MolToInchiKey(m)[:14] if m is not None else None


def neighbours(smi):
    """All single-edit products of smi (any mass): class3_reach.neighbours (same vocabulary as the generator)."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return []
    H = [x.GetTotalNumHs() for x in mol.GetAtoms()]
    out = []
    for name in TF.GROUPS:
        for sign in (1, -1):
            out += [(s, ('+' if sign > 0 else '-') + name) for s in TF._apply_edit(mol, name, sign, H)]
    for sign in (1, -1):
        out += [(s, ('+' if sign > 0 else '-') + 'H2') for s in TF._apply_edit(mol, 'H2', sign, H)]
    for name, (dm, fn) in TF.SPECIAL.items():
        for sign in (1, -1):
            seen = {Chem.MolToSmiles(mol)}; res = []
            try:
                fn(mol, sign, seen, res, H)
            except Exception:
                continue
            out += [(s, ('+' if sign > 0 else '-') + name) for s in res]
    return out


def reproduces(smi, M, thk, tmet, cache):
    """Does genpool's forward edit of this parent at the query mass produce the truth (pipeline metric-label rule)?"""
    for v, _ in TF.transform_products(smi, M):
        if v not in cache:
            m = Chem.MolFromSmiles(v)
            cache[v] = canon_ik14(v) if m is not None and heavy_key(CalcMolFormula(m)) == thk else None
        if cache[v] == tmet:
            return True
    return False


def label_task(item):
    ti, qid, cond, sr, M, db_row, smiles, pool = item
    t0 = time.time()
    tsmi = REP.normalized_smiles.values[sr]; tmet = REP.ik14_metric.values[sr]
    assert tmet == qid.rsplit('_', 1)[0], f'{qid}: struct row {sr} has metric key {tmet}'
    thk = heavy_key(REP.molecular_formula.values[sr]) or '!'
    me = std_ik14(tsmi)
    nb = {k for k in (std_ik14(v) for v, _ in neighbours(tsmi)) if k is not None and k != me}
    lib1 = bool(nb & LIBK)
    cik = np.array([x.decode() for x in DB.ik14[db_row]], dtype=object)
    inv = np.array([k in nb for k in cik], bool)
    tfp = np.unpackbits(np.asarray(FPK[sr, :512])).astype(bool)
    inter = np.zeros(len(smiles), np.int64); union = np.ones(len(smiles), np.int64)
    for i, s in enumerate(smiles):
        m = mol_from_smiles(s)
        if m is not None:
            fp = _morgan.GetFingerprintAsNumPy(m).astype(bool)
            inter[i] = (fp & tfp).sum(); union[i] = max((fp | tfp).sum(), 1)
    t_tan = inter / union
    near = inter >= 0.7 * union   # production C3S exclusion rule (genpool.db_edit_parents)
    chk = inv | (pool & (t_tan >= A.tan_thr))
    lab = np.zeros(len(smiles), bool); cache = {}
    for i in np.flatnonzero(chk):
        lab[i] = reproduces(smiles[i], M, thk, tmet, cache)
    t_b = time.time() - t0
    extra = -1; n_full = 0
    if ti < A.full_check:   # every pool row: what the bounded rule misses
        full = lab.copy()
        for i in np.flatnonzero(pool & ~chk):
            full[i] = reproduces(smiles[i], M, thk, tmet, cache)
        extra = int((full & ~lab).sum()); n_full = int((pool & ~chk).sum())
    rows = pd.DataFrame({'qid': qid, 'cond': cond, 'db_row': db_row, 'pool': pool, 'label': lab, 't_tan': t_tan.astype(np.float32),
                         'near': near, 'inv': inv, 'checked': chk, 'lib1': lib1})
    task = dict(qid=qid, cond=cond, truth_sr=int(sr), n_nb=len(nb), lib1=lib1, n_cand=len(smiles), n_pool=int(pool.sum()), n_inv=int(inv.sum()),
                n_checked=int(chk.sum()), n_pos=int(lab.sum()), n_pos_pool=int((lab & pool).sum()), n_pos_inv=int((lab & inv).sum()),
                n_pos_tan_only=int((lab & ~inv).sum()), full_extra=extra, full_checked=n_full, sec_bounded=t_b, sec=time.time() - t0)
    return rows, task


def tasks_of(path):
    """Tasks of a dump in file order, streamed by row group (memory: about one row group); a task split across row groups is carried
    over (gen_stageB_data flushes whole tasks, so this is only a safeguard)."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    cols = ['qid', 'cond', 'truth_sr', 'M', 'db_row', 'smiles', 'pool']
    carry = None
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=cols).to_pandas()
        if carry is not None:
            t = pd.concat([carry, t], ignore_index=True)
        key = (t.qid.astype(str) + '|' + t['cond'].astype(str)).values
        st = np.r_[0, np.flatnonzero(key[1:] != key[:-1]) + 1, len(t)]
        for a_, b_ in zip(st[:-2], st[1:-1]):
            yield t.iloc[a_:b_]
        carry = t.iloc[st[-2]:st[-1]].reset_index(drop=True)
    if carry is not None and len(carry):
        yield carry


def items_of(path):
    seen = set()
    for ti, g in enumerate(tasks_of(path)):
        if A.limit and ti >= A.limit:
            return
        qid, cond = str(g.qid.iloc[0]), str(g['cond'].iloc[0])
        assert (qid, cond) not in seen, f'task {qid} {cond} is not contiguous in the dump'
        seen.add((qid, cond))
        assert g.truth_sr.nunique() == 1 and g.M.nunique() == 1
        yield (ti, qid, cond, int(g.truth_sr.iloc[0]), float(g.M.iloc[0]), g.db_row.values.astype(np.int64), g.smiles.tolist(),
               g['pool'].values.astype(bool))


def main():
    import pyarrow as pa, pyarrow.parquet as pq
    t0 = time.time(); stats = []; writer = None; n_rows = n_pos = 0
    pool = None
    if A.workers > 1:
        from multiprocessing import get_context
        pool = get_context('fork').Pool(A.workers)
    it = items_of(A.dump)
    while True:   # batches of tasks: labels written in the dump's row order (parent_ranker_train aligns them by position)
        batch = [x for _, x in zip(range(max(8 * A.workers, 16)), it)]
        if not batch:
            break
        res = pool.map(label_task, batch, chunksize=1) if pool is not None else [label_task(x) for x in batch]
        L = pd.concat([r[0] for r in res], ignore_index=True)
        tb = pa.Table.from_pandas(L, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(OUT, tb.schema)
        writer.write_table(tb.cast(writer.schema))
        stats += [r[1] for r in res]; n_rows += len(L); n_pos += int(L.label.sum())
        print(f'{len(stats)} tasks labelled, {time.time() - t0:.0f}s', flush=True)
    if pool is not None:
        pool.close(); pool.join()
    if writer is not None:
        writer.close()
    Tk = pd.DataFrame(stats)
    Tk.to_parquet(OUT.replace('.parquet', '_tasks.parquet'))
    summ = dict(dump=A.dump, tasks=len(Tk), tan_thr=A.tan_thr, rows=n_rows, positives=n_pos,
                tasks_with_pos=int((Tk.n_pos > 0).sum()), tasks_with_pos_in_pool=int((Tk.n_pos_pool > 0).sum()),
                positives_from_inverse=int(Tk.n_pos_inv.sum()), positives_from_tanimoto_only=int(Tk.n_pos_tan_only.sum()),
                checked_per_task=float(Tk.n_checked.mean()), lib1_share=float(Tk.lib1.mean()), sec_per_task=float(Tk.sec_bounded.mean()),
                wall_s=time.time() - t0)
    F = Tk[Tk.full_extra >= 0]
    if len(F):
        summ.update(full_check_tasks=len(F), full_check_rows=int(F.full_checked.sum()), full_check_extra_positives=int(F.full_extra.sum()),
                    full_check_tasks_gaining=int((F.full_extra > 0).sum()), full_check_bounded_positives=int(F.n_pos_pool.sum()),
                    full_check_sec_per_task=float((F.sec - F.sec_bounded).mean()))
    json.dump(summ, open(OUT.replace('.parquet', '.json'), 'w'), indent=1)
    print(json.dumps(summ, indent=1))
    print(Tk.groupby('cond')[['n_cand', 'n_pool', 'n_inv', 'n_checked', 'n_pos', 'n_pos_pool']].mean().round(1).to_string())


if __name__ == '__main__':
    main()
