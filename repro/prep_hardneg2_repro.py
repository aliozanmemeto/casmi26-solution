"""Hard-negative pool v2: up to 192 PubChem isomers per train formula, split by CID hash into
train-negatives (cid % 4 != 0) and eval-panel isomers (cid % 4 == 0). Never use eval isomers in training.

Copy of src/prep_hardneg2.py (md5 f9b1bbc0d47286d35689222e06a090a0) with the paths as arguments, split into three phases.
The sampling lines are unchanged and every SMILES goes through the same work() as in the original.

  sample  reads the filtered PubChem table and writes OUTDIR/hn2_sampled.parquet. About 15 GB for a minute or two.
  fp      fingerprints in worker processes, one file per 20000-row block under OUTDIR/hn2_fp_parts. Under 2 GB in all. Blocks go in
          random order and finished ones are kept, so a run can stop (--minutes) and resume and a partial run is a fair sample.
  finish  drops unparsable SMILES and writes OUTDIR/hn2_smiles.parquet and OUTDIR/hn2_fp_packed.npy.

The original ran all of this in one process: Pool(16) forked after the table was loaded and p.map returned 7 million small arrays.
With 7 workers on a loaded machine that filled 8 GB of swap with idle table pages, which is why the phases are separate here.

Run with .venv/bin/python -I (polars 2.0.0, rdkit 2026.03.3). Fingerprinting takes about 140 CPU minutes. Output files that
already exist are never replaced. As in the table step the parquet bytes follow the polars chunk layout: the original filter ran on
16 equal chunks of the sorted frame, so --layout-chunks 16 gives the original bytes at any pool size. Rows do not depend on it.
"""
import argparse, os, sys, time
import numpy as np, pandas as pd, polars as pl, pyarrow.parquet as pq
from multiprocessing import get_context
K = 192
BLOCK = 20000

def work(s):
    f = fp_from_smiles(s)
    return np.packbits(f) if f is not None else None

def part(i):
    return f'{PARTS}/{i:05d}.npy'

def block(i):
    """Row group i of the sampled table to one file: packed fingerprints, then a last column with 1 for a parsed SMILES."""
    if time.time() > DEADLINE:
        return 0
    smi = pq.ParquetFile(SAMPLED).read_row_group(i, columns=['smiles'], use_threads=False).column(0).to_pylist()
    out = np.zeros((len(smi), NB + 1), dtype=np.uint8)
    for j, s in enumerate(smi):
        f = work(s)
        if f is not None:
            out[j, :NB] = f; out[j, NB] = 1
    tmp = f'{PARTS}/tmp_{i:05d}_{os.getpid()}.npy'
    np.save(tmp, out); os.replace(tmp, part(i))
    return len(smi)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--phase', required=True, choices=['sample', 'fp', 'finish'])
    ap.add_argument('--outdir', required=True, help='directory for all outputs, relative to the root unless absolute')
    ap.add_argument('--table', default='work/pubchem_filtered.parquet', help='filtered PubChem table')
    ap.add_argument('--rep', default='work/train_struct_rep.parquet', help='train structures, source of the formula list')
    ap.add_argument('--code', default='src', help='directory holding fingerprints.py')
    ap.add_argument('--procs', type=int, default=7, help='fingerprint worker processes (the original used 16)')
    ap.add_argument('--minutes', type=float, default=0, help='fp: start no new block after this long, then exit 10 if blocks remain (0: no limit)')
    ap.add_argument('--layout-chunks', type=int, default=0, help='finish: re-cut the frame into this many chunks before writing (rows unchanged)')
    ap.add_argument('--root', default=os.environ.get('CASMI_ROOT', os.getcwd()), help='project root (default: CASMI_ROOT, else the current directory)')
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(a.root, a.code))
    from fingerprints import fp_from_smiles, N_FP
    NB = (N_FP + 7) // 8
    OUT = os.path.join(a.root, a.outdir)
    SAMPLED, PARTS = f'{OUT}/hn2_sampled.parquet', f'{OUT}/hn2_fp_parts'
    out_smi, out_fp = f'{OUT}/hn2_smiles.parquet', f'{OUT}/hn2_fp_packed.npy'

    if a.phase == 'sample':
        if os.path.exists(SAMPLED):
            raise SystemExit(f'refusing to overwrite {SAMPLED}')
        print('polars', pl.__version__, 'pool', pl.thread_pool_size(), 'table', a.table, flush=True)
        rep = pd.read_parquet(os.path.join(a.root, a.rep))
        forms = list(set(rep.molecular_formula.unique()))
        pc = pl.read_parquet(os.path.join(a.root, a.table), columns=['cid', 'formula', 'smiles']).filter(pl.col('formula').is_in(forms))
        pc = pc.with_columns(pl.int_range(pl.len()).shuffle(seed=1).over('formula').alias('r')).filter(pl.col('r') < K).drop('r')
        pc = pc.with_columns(((pl.col('cid') * 2654435761) % 4294967296 % 4 == 0).alias('is_eval')).sort(['is_eval', 'formula'])
        print('sampled', pc.height, 'eval frac', pc['is_eval'].mean(), flush=True)
        pc.write_parquet(SAMPLED, row_group_size=BLOCK)

    elif a.phase == 'fp':
        os.makedirs(PARTS, exist_ok=True)
        n = pq.ParquetFile(SAMPLED).metadata.num_row_groups
        todo = [int(i) for i in np.random.default_rng(0).permutation(n) if not os.path.exists(part(int(i)))]
        print('blocks', n, 'to do', len(todo), 'procs', a.procs, flush=True)
        t0 = time.time()
        DEADLINE = t0 + a.minutes * 60 if a.minutes else float('inf')
        done = 0
        with get_context('fork').Pool(a.procs) as p:
            for rows in p.imap_unordered(block, todo, chunksize=1):
                done += rows > 0
                if rows and done % 10 == 0:
                    print(f'{done} blocks this run, {time.time()-t0:.0f}s', flush=True)
        left = sum(not os.path.exists(part(i)) for i in range(n))
        print('blocks left', left, f'{time.time()-t0:.0f}s', flush=True)
        if left:
            sys.exit(10)

    else:
        for f in (out_smi, out_fp):
            if os.path.exists(f):
                raise SystemExit(f'refusing to overwrite {f}')
        n = pq.ParquetFile(SAMPLED).metadata.num_row_groups
        ok = np.concatenate([np.load(part(i), mmap_mode='r')[:, NB] == 1 for i in range(n)])
        pc = pl.read_parquet(SAMPLED)
        if len(ok) != pc.height:
            raise SystemExit(f'{len(ok)} fingerprint rows for {pc.height} sampled rows')
        n0 = pc.height
        pc = pc.filter(pl.Series(ok))
        arr = np.lib.format.open_memmap(out_fp, mode='w+', dtype=np.uint8, shape=(pc.height, NB))
        o = 0
        for i in range(n):
            b = np.load(part(i), mmap_mode='r')
            b = b[b[:, NB] == 1, :NB]
            arr[o:o + len(b)] = b
            o += len(b)
        arr.flush()
        if a.layout_chunks:
            size = -(-n0 // a.layout_chunks)
            sizes = [int(ok[i * size:(i + 1) * size].sum()) for i in range(a.layout_chunks)]
            pc = pc.rechunk()
            parts, o = [], 0
            for z in sizes:
                parts.append(pc.slice(o, z)); o += z
            pc = pl.concat(parts, rechunk=False)
        pc.write_parquet(out_smi)
        print('saved', pc.height, arr.shape, 'train part', (~pc['is_eval']).sum(), 'eval part', pc['is_eval'].sum())
