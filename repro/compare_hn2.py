"""Compare a rebuilt file with the existing artifact and record the result as JSON.

Two checks, reported separately:
  bytes  size and sha256 of the two files
  rows   order-sensitive, streamed row by row, so it does not depend on row groups or chunking. The row digest is a sha256 over
         the column values only, so it can be quoted and rechecked later without the other file.

Usage: compare_hn2.py --out repro/_proof/hn2/compare.json NEW OLD [NEW OLD ...]
Paths are relative to the root (--root, else CASMI_ROOT, else the current directory). Memory stays near one batch.
"""
import argparse, hashlib, json, os, time
import numpy as np, pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while True:
            b = f.read(1 << 24)
            if not b:
                return h.hexdigest()
            h.update(b)


def canon(arr):
    """Canonical byte strings of one arrow array; the same values give the same bytes under any chunking."""
    if arr.null_count:
        raise ValueError('nulls are not expected in these tables')
    t = arr.type
    if pa.types.is_string(t) or pa.types.is_large_string(t) or pa.types.is_string_view(t):
        arr = arr.cast(pa.large_string())
        buf = arr.buffers()
        off = np.frombuffer(buf[1], dtype=np.int64)[arr.offset:arr.offset + len(arr) + 1]
        return np.diff(off).astype(np.int64).tobytes(), memoryview(buf[2])[int(off[0]):int(off[-1])]
    if pa.types.is_boolean(t):
        return arr.to_numpy(zero_copy_only=False).astype(np.uint8).tobytes(), b''
    return arr.to_numpy(zero_copy_only=False).tobytes(), b''


def batches(path, batch=1 << 20):
    for b in pq.ParquetFile(path).iter_batches(batch_size=batch):
        yield b


def compare_rows(new, old):
    fa, fb = pq.ParquetFile(new), pq.ParquetFile(old)
    cols = fa.schema_arrow.names
    res = {'rows_new': fa.metadata.num_rows, 'rows_old': fb.metadata.num_rows, 'columns': cols, 'schema_equal': fa.schema_arrow.equals(fb.schema_arrow),
           'row_groups_new': fa.metadata.num_row_groups, 'row_groups_old': fb.metadata.num_row_groups}
    if cols != fb.schema_arrow.names:
        res['rows_equal'] = False
        return res
    ha = [(hashlib.sha256(), hashlib.sha256()) for _ in cols]
    hb = [(hashlib.sha256(), hashlib.sha256()) for _ in cols]
    ia, ib = batches(new), batches(old)
    xa, xb = None, None
    pos, bad, first = 0, 0, []
    bad_col = {c: 0 for c in cols}
    while True:
        if xa is None or xa.num_rows == 0:
            xa = next(ia, None)
        if xb is None or xb.num_rows == 0:
            xb = next(ib, None)
        if xa is None or xb is None:
            break
        k = min(xa.num_rows, xb.num_rows)
        a, b = xa.slice(0, k), xb.slice(0, k)
        any_bad = None
        for j, c in enumerate(cols):
            ca, cb = a.column(j), b.column(j)
            for h, x in zip(ha[j], canon(ca)):
                h.update(x)
            for h, x in zip(hb[j], canon(cb)):
                h.update(x)
            if ca.equals(cb):
                continue
            ne = pc.not_equal(ca, cb)
            bad_col[c] += int(pc.sum(ne).as_py() or 0)
            any_bad = ne if any_bad is None else pc.or_(any_bad, ne)
        if any_bad is not None:
            bad += int(pc.sum(any_bad).as_py() or 0)
            if len(first) < 5:
                first += [pos + int(i) for i in np.flatnonzero(any_bad.to_numpy(zero_copy_only=False))[:5 - len(first)]]
        xa, xb = xa.slice(k), xb.slice(k)
        pos += k
    digest = lambda hs: hashlib.sha256(''.join(x.hexdigest() + y.hexdigest() for x, y in hs).encode()).hexdigest()
    res.update(rows_compared=pos, rows_differing=bad, rows_differing_by_column=bad_col, first_differing_rows=first,
               row_digest_new=digest(ha), row_digest_old=digest(hb))
    res['rows_equal'] = res['rows_new'] == res['rows_old'] == pos and bad == 0 and res['row_digest_new'] == res['row_digest_old']
    return res


def compare_npy(new, old):
    a, b = np.load(new, mmap_mode='r'), np.load(old, mmap_mode='r')
    res = {'shape_new': list(a.shape), 'shape_old': list(b.shape), 'dtype_new': str(a.dtype), 'dtype_old': str(b.dtype)}
    if a.shape != b.shape or a.dtype != b.dtype:
        res['rows_equal'] = False
        return res
    bad, first = 0, []
    for i in range(0, a.shape[0], 1 << 20):
        ne = np.flatnonzero(np.any(np.asarray(a[i:i + (1 << 20)]) != np.asarray(b[i:i + (1 << 20)]), axis=1))
        bad += len(ne)
        first += [i + int(x) for x in ne[:5 - len(first)]] if len(first) < 5 else []
    res.update(rows_compared=int(a.shape[0]), rows_differing=bad, first_differing_rows=first, rows_equal=bad == 0)
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('pairs', nargs='+', help='NEW OLD NEW OLD ...')
    ap.add_argument('--out', required=True, help='JSON file to write; earlier results for other pairs are kept')
    ap.add_argument('--root', default=os.environ.get('CASMI_ROOT', os.getcwd()), help='project root (default: CASMI_ROOT, else the current directory)')
    ap.add_argument('--rows-only', action='store_true', help='pass on equal rows even if the bytes differ (default: bytes and rows must both match)')
    a = ap.parse_args()
    if len(a.pairs) % 2:
        raise SystemExit('give NEW OLD pairs')
    out = os.path.join(a.root, a.out)
    all_res = json.load(open(out)) if os.path.exists(out) else {}
    fails = []
    for new, old in zip(a.pairs[::2], a.pairs[1::2]):
        t0 = time.time()
        pn, po = os.path.join(a.root, new), os.path.join(a.root, old)
        r = {'new': new, 'old': old, 'size_new': os.path.getsize(pn), 'size_old': os.path.getsize(po), 'sha256_new': sha256_file(pn), 'sha256_old': sha256_file(po)}
        r['bytes_equal'] = r['size_new'] == r['size_old'] and r['sha256_new'] == r['sha256_old']
        r.update(compare_rows(pn, po) if new.endswith('.parquet') else compare_npy(pn, po))
        r['seconds'] = round(time.time() - t0, 1)
        all_res[new] = r
        if not (r['rows_equal'] and (a.rows_only or r['bytes_equal'])):
            fails.append(new)
        print(json.dumps(r, indent=1), flush=True)
        with open(out, 'w') as f:
            json.dump(all_res, f, indent=1)
    # 2026-11-01: exit 1 on any mismatch, so a harness that runs this cannot report success after a difference
    print('COMPARE FAIL: ' + ' '.join(fails) if fails else 'COMPARE PASS', flush=True)
    raise SystemExit(1 if fails else 0)
