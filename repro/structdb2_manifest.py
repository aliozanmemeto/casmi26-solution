"""Manifest of the candidate database (work/structdb2 = kaggle/ds_structdb2 = Kaggle dataset casmi26-structdb) and of the chain
that built it. Companion of repro/build_structdb2.sh, which it serves as the row-count gate and the final verdict.

Usage, from the project root (or pass --root, or set CASMI_ROOT):
  .venv/bin/python -I repro/structdb2_manifest.py --write repro/structdb2.manifest.tsv
  .venv/bin/python -I repro/structdb2_manifest.py --check --manifest repro/structdb2.manifest.tsv
  .venv/bin/python -I repro/structdb2_manifest.py --gate work/pubchem_ik14_2.parquet --manifest repro/structdb2.manifest.tsv

Why two digests per column. The row order of the table is not reproducible. prep_pubchem_2.py aggregates with group_by without
maintain_order, and the following sort keeps the order that gives inside equal masses. On identical input that order changes from one
process to the next, even on one thread. Isomers share a mass, so nearly all rows sit in such ties. Evidence:
repro/_proof/structdb/tie_order.log. A rebuild from identical inputs therefore gives the same rows in a different order, and sha256
of the file bytes cannot confirm it for most columns.
  sha256      of the file bytes.
  row_sha256  of the column with its rows in ascending ik14 order. ik14 is the table's unique key, so this order is defined by the
              data alone, and two tables with equal row_sha256 agree row for row whatever their file order.

Column match_on says which identity a rebuild owes: byte (sha256 must match), row (row_sha256 must match), rows (only the row count,
used for intermediates, whose parquet bytes are not stable). Files with match_on=byte do not depend on the order inside ties: the
sorted masses, the sorted formula vocabulary, and in_pc, which build_structdb2.py's stable argsort fixes as PubChem rows first.

TSV columns: role, path (relative to the root), rows, dtype, shape, bytes, sha256, row_sha256, match_on, step, note.
role: deployed (dataset columns), metadata (dataset-metadata.json), input (raw chain inputs), intermediate (chain products).

--write, and --check of a tree that differs, load whole columns (measured peak 6.5 GB RSS, with smiles.bin), so they run under the
stage-B lock:
  flock work/.stageb.lock .venv/bin/python -I repro/structdb2_manifest.py ...
They stop if MemAvailable is below MIN_AVAILABLE_GIB. --gate reads only headers and parquet footers.
Exit status: 0 when every checked file meets its match_on, 1 otherwise."""
import argparse, csv, hashlib, os, sys, time
from multiprocessing.pool import ThreadPool
import numpy as np
import pyarrow.parquet as pq

DB = 'work/structdb2'
KG = 'kaggle/ds_structdb2'
META = f'{KG}/dataset-metadata.json'
HEADER = ['role', 'path', 'rows', 'dtype', 'shape', 'bytes', 'sha256', 'row_sha256', 'match_on', 'step', 'note']
CH = 1_000_000            # rows per hash update
MIN_AVAILABLE_GIB = 10
BUF = 1 << 22

BUILD = 'step 5 build_structdb2.py'
DEPLOYED = {  # file -> (step, match_on, note)
    'mono.npy': (BUILD, 'byte', 'monoisotopic mass, ascending; rows are in this order'),
    'ik14.npy': (BUILD, 'row', 'first block of the InChIKey; the unique key of the table'),
    'smiles.bin': (BUILD, 'row', 'SMILES bytes, delimited by smiles_off.npy; row_sha256 is over the strings, each followed by a newline'),
    'smiles_off.npy': (BUILD, 'row', 'offsets into smiles.bin, N+1 values; row_sha256 is over the string lengths'),
    'f_n_sid.npy': (BUILD, 'row', ''), 'f_n_pmid.npy': (BUILD, 'row', ''), 'f_n_syn.npy': (BUILD, 'row', ''),
    'f_n_patent.npy': (BUILD, 'row', ''), 'f_n_cid.npy': (BUILD, 'row', ''),
    'f_in_pc.npy': (BUILD, 'byte', ''), 'f_in_coc.npy': (BUILD, 'row', ''), 'f_in_tr.npy': (BUILD, 'row', ''),
    'f_tr_nspec.npy': (BUILD, 'row', ''), 'f_tr_nlib.npy': (BUILD, 'row', ''), 'f_coc_annot.npy': (BUILD, 'row', ''),
    'f_n_org.npy': (BUILD, 'row', ''), 'f_n_coll.npy': (BUILD, 'row', ''), 'f_tr_e180.npy': (BUILD, 'row', ''),
    'f_np_likeness.npy': (BUILD, 'row', ''), 'f_formula_id.npy': (BUILD, 'row', 'index into formula_vocab.txt'),
    'formula_vocab.txt': (BUILD, 'byte', 'sorted distinct formulas, newline separated, no trailing newline; rows counts formulas'),
    'f_maccs.npy': ('step 7 precompute_maccs.py', 'row', '167 MACCS bits packed into 21 bytes'),
    'f_npl.npy': ('step 8 precompute_npl.py', 'row', 'NP-likeness, NaN if unparseable'),
}
INPUTS = {
    'data/comp/train.parquet': 'read by step 1 eda_meta.py and step 1 prep_spectra.py',
    'data/external/pubchem/CID-PMID.gz': 'read by step 2 prep_pubchem_counts.py pmid',
    'data/external/pubchem/CID-SID.gz': 'read by step 2 prep_pubchem_counts.py sid',
    'data/external/pubchem/CID-Synonym-filtered.gz': 'read by step 2 prep_pubchem_counts.py syn',
    'data/external/pubchem/CID-Parent.gz': 'read by step 2 prep_pubchem_counts.py parent',
    'data/external/pubchem/CID-Patent.gz': 'read by step 2 prep_pubchem_counts.py patent',
    'data/external/pubchem/CID-Mass.gz': 'read by step 3 prep_pubchem_1.py',
    'data/external/pubchem/CID-SMILES.gz': 'read by step 3 prep_pubchem_1.py',
    'data/external/pubchem/CID-InChI-Key.gz': 'read by step 4 prep_pubchem_2.py',
    'data/external/coconut/coconut_csv-10-2026.csv': 'read by step 5 build_structdb2.py',
}
INTERMEDIATES = {
    'work/train_meta.parquet': 'step 1 eda_meta.py',
    'work/train_structures.parquet': 'step 1 prep_structures.py',
    'work/spec_mz.npy': 'step 1 prep_spectra.py',
    'work/spec_int.npy': 'step 1 prep_spectra.py',
    'work/spec_off.npy': 'step 1 prep_spectra.py',
    'work/train_meta2.parquet': 'step 1 prep_meta2.py',
    'work/pc_n_pmid.parquet': 'step 2 prep_pubchem_counts.py pmid',
    'work/pc_n_sid.parquet': 'step 2 prep_pubchem_counts.py sid',
    'work/pc_n_syn.parquet': 'step 2 prep_pubchem_counts.py syn',
    'work/pc_parent.parquet': 'step 2 prep_pubchem_counts.py parent',
    'work/pc_n_patent.parquet': 'step 2 prep_pubchem_counts.py patent',
    'work/pubchem_filtered2.parquet': 'step 3 prep_pubchem_1.py',
    'work/pc_ikmap2.parquet': 'step 4 prep_pubchem_2.py',
    'work/pubchem_ik14_2.parquet': 'step 4 prep_pubchem_2.py',
}


def log(*a):
    print(*a, flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(BUF)
            if not b:
                return h.hexdigest()
            h.update(b)


def available_gib():
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) / 1048576
    raise RuntimeError('no MemAvailable in /proc/meminfo')


def describe(root, rel):
    """rows, dtype, shape, bytes of one file, from headers only."""
    p = os.path.join(root, rel)
    size = os.path.getsize(p)
    if rel.endswith('.parquet'):
        m = pq.read_metadata(p)
        return m.num_rows, 'parquet', f'({m.num_rows}, {m.num_columns})', size
    if rel.endswith('.npy'):
        a = np.load(p, mmap_mode='r')
        return a.shape[0], str(a.dtype), str(a.shape), size
    return '', 'bytes', '', size


def canonical_order(root):
    """Row order by ascending ik14. Stops if ik14 is not unique, since the order would then not be defined by the data."""
    avail = available_gib()
    if avail < MIN_AVAILABLE_GIB:
        sys.exit(f'MemAvailable {avail:.1f} GiB is below {MIN_AVAILABLE_GIB} GiB; stopping before the row digests')
    t0 = time.time()
    ik = np.load(f'{root}/{DB}/ik14.npy')
    order = np.argsort(ik, kind='stable')
    s = ik[order]
    dup = int((s[1:] == s[:-1]).sum())
    if dup:
        sys.exit(f'ik14 has {dup} repeated values; row digests are undefined')
    log(f'canonical order of {len(order)} rows, {time.time() - t0:.0f}s')
    return order


def row_digest(root, name, order):
    p = f'{root}/{DB}/{name}'
    h = hashlib.sha256()
    if name == 'formula_vocab.txt':
        return ''
    if name == 'smiles.bin':
        off = np.load(f'{root}/{DB}/smiles_off.npy')
        with open(p, 'rb') as f:
            blob = f.read()
        mv = memoryview(blob)
        for a in range(0, len(order), CH):
            idx = order[a:a + CH]
            parts = [mv[x:y] for x, y in zip(off[idx].tolist(), off[idx + 1].tolist())]
            h.update(b'\n'.join(parts))
            h.update(b'\n')
        return h.hexdigest()
    arr = np.load(p)
    if name == 'smiles_off.npy':
        arr = np.diff(arr)
    for a in range(0, len(order), CH):
        h.update(arr[order[a:a + CH]].tobytes())
    return h.hexdigest()


def table_rows(root):
    """Number of table rows, cross-checks of the layout, and the row count of every deployed file."""
    d = f'{root}/{DB}'
    off = np.load(f'{d}/smiles_off.npy', mmap_mode='r')
    n = len(off) - 1
    bad = []
    if off[0] != 0 or off[-1] != os.path.getsize(f'{d}/smiles.bin'):
        bad.append('smiles_off.npy does not span smiles.bin')
    rows = {}
    for name in DEPLOYED:
        if name == 'smiles.bin':
            rows[name] = n
        elif name == 'smiles_off.npy':
            rows[name] = n
        elif name == 'formula_vocab.txt':
            with open(f'{d}/{name}', 'rb') as f:
                rows[name] = sum(b.count(b'\n') for b in iter(lambda: f.read(BUF), b'')) + 1
        else:
            shape = np.load(f'{d}/{name}', mmap_mode='r').shape
            rows[name] = shape[0]
            if shape[0] != n:
                bad.append(f'{name} has {shape[0]} rows, the table has {n}')
    return n, rows, bad


def kaggle_state(root, name):
    """same_inode, same_bytes, or missing, for the copy of one deployed file in the dataset directory."""
    a, b = f'{root}/{DB}/{name}', f'{root}/{KG}/{name}'
    if not os.path.exists(b):
        return 'missing'
    sa, sb = os.stat(a), os.stat(b)
    if (sa.st_dev, sa.st_ino) == (sb.st_dev, sb.st_ino):
        return 'same_inode'
    return 'same_bytes' if sa.st_size == sb.st_size and sha256_file(a) == sha256_file(b) else 'differs'


def write_manifest(root, out, workers):
    if os.path.exists(out):
        sys.exit(f'{out} exists; refusing to replace it')
    n, rows, bad = table_rows(root)
    if bad:
        sys.exit('layout: ' + '; '.join(bad))
    states = {name: kaggle_state(root, name) for name in DEPLOYED}
    if set(states.values()) - {'same_inode', 'same_bytes'}:
        sys.exit(f'{KG} does not hold the table: {states}')
    extra = sorted(set(os.listdir(f'{root}/{KG}')) - set(DEPLOYED) - {os.path.basename(META)})
    if extra:
        sys.exit(f'{KG} has unexpected files: {extra}')
    t0 = time.time()
    dep = [f'{DB}/{name}' for name in DEPLOYED]
    paths = dep + [META] + list(INPUTS) + list(INTERMEDIATES)
    with ThreadPool(workers) as pool:
        digests = dict(zip(paths, pool.map(lambda r: sha256_file(os.path.join(root, r)), paths)))
    log(f'sha256 of {len(paths)} files, {time.time() - t0:.0f}s')
    order = canonical_order(root)
    table = []
    for name, (step, match_on, note) in DEPLOYED.items():
        rel = f'{DB}/{name}'
        _, dtype, shape, size = describe(root, rel)
        t1 = time.time()
        rd = row_digest(root, name, order)
        log(f'row digest {name}, {time.time() - t1:.0f}s')
        table.append(['deployed', rel, rows[name], dtype, shape, size, digests[rel], rd, match_on, step,
                      ('; '.join(x for x in [note, f'kaggle copy: {states[name]}'] if x))])
    r, dt, sh, sz = describe(root, META)
    table.append(['metadata', META, r, dt, sh, sz, digests[META], '', 'byte', 'step 6 Kaggle assembly', ''])
    for rel, step in INPUTS.items():
        r, dt, sh, sz = describe(root, rel)
        table.append(['input', rel, r, dt, sh, sz, digests[rel], '', 'byte', step, ''])
    for rel, step in INTERMEDIATES.items():
        r, dt, sh, sz = describe(root, rel)
        table.append(['intermediate', rel, r, dt, sh, sz, digests[rel], '', 'rows', step, ''])
    tmp = out + '.tmp'
    with open(tmp, 'w', newline='') as f:
        w = csv.writer(f, delimiter='\t', lineterminator='\n', quoting=csv.QUOTE_NONE, quotechar=None)
        w.writerow(HEADER)
        w.writerows(table)
    os.replace(tmp, out)
    log(f'wrote {out}: {len(table)} files, table rows {n}, {time.time() - t0:.0f}s')


def read_manifest(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f, delimiter='\t', quoting=csv.QUOTE_NONE))


def gate(root, table, paths):
    """Row-count gate between chain steps."""
    by_path = {r['path']: r for r in table}
    failed = 0
    for rel in paths:
        if rel not in by_path:
            sys.exit(f'{rel} is not in the manifest')
        want = int(by_path[rel]['rows'])
        if not os.path.exists(os.path.join(root, rel)):
            log(f'FAIL {rel}: missing')
            failed += 1
            continue
        got = describe(root, rel)[0]
        log(f"{'ok' if got == want else 'FAIL'} {rel}: {got} rows, manifest {want}")
        failed += got != want
    return failed == 0


def check(root, table):
    """Verdict on a tree: every deployed file against its match_on, plus metadata and dataset directory. Prints one line per file."""
    n, rows, bad = table_rows(root)
    for b in bad:
        log('FAIL', b)
    ok = not bad
    deployed = [r for r in table if r['role'] == 'deployed']
    with ThreadPool(4) as pool:
        digests = pool.map(lambda r: sha256_file(os.path.join(root, r['path'])), deployed)
    order = None
    counts = {'BYTE_EQUAL': 0, 'ROW_EQUAL': 0, 'DIFFERS': 0}
    for r, dig in zip(deployed, digests):
        name = os.path.basename(r['path'])
        verdict = 'BYTE_EQUAL' if dig == r['sha256'] else 'DIFFERS'
        if verdict == 'DIFFERS' and r['row_sha256']:
            if order is None:
                order = canonical_order(root)
            if row_digest(root, name, order) == r['row_sha256']:
                verdict = 'ROW_EQUAL'
        if str(rows[name]) != r['rows']:
            verdict = 'DIFFERS'
        met = verdict == 'BYTE_EQUAL' or (verdict == 'ROW_EQUAL' and r['match_on'] == 'row')
        counts[verdict] += 1
        ok &= met
        state = kaggle_state(root, name)
        ok &= state in ('same_inode', 'same_bytes')
        log(f"{verdict:10s} owed={r['match_on']:4s} {'ok  ' if met else 'FAIL'} {r['path']} rows={rows[name]} kaggle={state}")
    for r in [x for x in table if x['role'] == 'metadata']:
        same = os.path.exists(os.path.join(root, r['path'])) and sha256_file(os.path.join(root, r['path'])) == r['sha256']
        log(f"{'BYTE_EQUAL' if same else 'DIFFERS':10s} owed=byte {'ok  ' if same else 'FAIL'} {r['path']}")
        ok &= same
    extra = sorted(set(os.listdir(f'{root}/{KG}')) - {os.path.basename(r['path']) for r in deployed} - {os.path.basename(META)})
    if extra:
        log('FAIL unexpected files in the dataset directory:', extra)
        ok = False
    log(f'table rows {n}; ' + ', '.join(f'{k}={v}' for k, v in counts.items()) + f"; verdict {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default=os.environ.get('CASMI_ROOT') or os.getcwd(),
                    help='project root (default: env CASMI_ROOT, else the current directory)')
    ap.add_argument('--manifest', help='TSV to compare with, for --check and --gate')
    ap.add_argument('--write', metavar='TSV', help='hash the tree and write the TSV; an existing file is not replaced')
    ap.add_argument('--check', action='store_true', help='compare the deployed files of the tree with --manifest')
    ap.add_argument('--gate', nargs='+', metavar='PATH', help='compare row counts of chain files with --manifest')
    ap.add_argument('--workers', type=int, default=4, help='hashing threads for --write')
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    if a.write:
        write_manifest(root, a.write, a.workers)
        return 0
    if not a.manifest or not (a.check or a.gate):
        ap.error('use --write TSV, or --manifest TSV with --check or --gate')
    table = read_manifest(a.manifest)
    return 0 if (gate(root, table, a.gate) if a.gate else check(root, table)) else 1


if __name__ == '__main__':
    sys.exit(main())
