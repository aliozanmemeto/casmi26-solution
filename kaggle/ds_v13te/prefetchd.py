"""S1 (v13te, 2026-11-06): the structdb prefetch daemon of work/rt_1106/plan/memo.md section 2.1 (md5 e6497622).

kaggle_infer.py starts it (CASMI_STRUCTDB_PREFETCH=1) right after the test queries exist, as a separate process:
    <python> -I -B prefetchd.py STRUCTDB prefetch_M.npy RANKER_B/features.json        (stdout + stderr -> prefetch.log)
It reads, with os.pread only, the structure-database byte ranges that stage A and the database-edit parent pools of the same run will
touch, so that their memory-mapped reads find those pages in the page cache. Every file is opened read-only, nothing but the log is
written, nothing raises (an unexpected error ends it with a PREFETCH_ERROR line) and nobody waits on it: the run's outputs cannot depend on
it. Not in featurize.FEATURE_MODULES / GEN_MODULES, so no md5 guard covers it.
 1. GEN_* from features.json 'gen' are set before transforms is imported (the run sets them only later, in stage_b); the signed edit
    deltas are then those of genpool.dbpar_candidates, 66 at GEN_VERSION 2 (asserted; otherwise the parent-pool part is skipped).
 2. Session meter: 64 random 4 KB preads at 1 MB-aligned offsets of smiles.bin, 8 at a time: median / p90 latency.
 3. Warm: mono.npy and smiles_off.npy are read whole; the windows are computed in RAM from them: stage A at M +- 12 ppm and the 66 edit
    windows at M - delta +- 12 ppm (the run uses 10 ppm; the margin absorbs rounding).
 4. Plan, in consumption order: (a) stage-A ranges (mono, off, blob, maccs, ik14, the 15 FEAT_KEYS, formula_id, npl) in blocks of 32
    molecules (stage A's batches), then (b) parent-pool ranges (the 9 _DBPAR_DBF, ik14, maccs, blob, off, mono) of the 66 windows in
    blocks of 25 molecules. Within a block and file the page runs are merged at a 256 KB gap; pages planned before are not read again (a
    1 MB unit whose needed pages were all read is skipped, a partly read one reads its unread span only); reads are <= 256 KB (S1b; were 8 MB).
    s1fold F6 (2026-11-07, work/kr_1106/verify/memo.md R4): the plan, warm reads included, is capped at PLAN_CAP = 12 GiB in consumption
    order (warm, then the (a) pieces, then the (b) pieces; the first piece that does not fit and every later one are dropped), so the
    daemon's page cache stays bounded whatever the input; the cut tail is left to the run's own reads (PREFETCH_PLAN 'cap ...' note,
    PREFETCH_DONE 'cut=<bytes>'). Visible / pseudo-hidden plans are 8.8 / 9.0 GB: not binding there.
 5. 32 pread threads (S1b; were 8). Memory guard before the first read and every 64 MB (s1fold F6): if the anon headroom, cgroup memory.max - memory.stat
    anon (v1: total_rss), is below 6 GiB, sleep 5 s (logged) and check again; after 900 s of pauses in total it gives up (the rest of the
    plan is not read). Page cache (memory.stat file) is not counted: it is reclaimable, and the daemon's own reads are cache; the old
    memory.current guard could fire on cache alone. A cgroup whose memory.stat has no anon value counts its usage file instead (>= anon:
    conservative; logged once).
 6. Progress every 10% of the plan, then 'PREFETCH_DONE bytes=<read> planned=<planned> s=... MBps=... paused_s=... gave_up=0|1 ...'.
 7. s1fold F5 (memo R3): the daemon sets its own oom_score_adj to 1000 first (logged in the start line), so a cgroup OOM kill takes it, whose
    death changes nothing, before the run's main process.
Test hooks (tests only; a kernel never sets them): CASMI_PREFETCH_TEST_KILL_S=<s> (SIGKILLs itself after s seconds),
CASMI_PREFETCH_TEST_KILL_BYTES=<n> (SIGKILLs itself once n bytes are read: a death in mid-read even where reads are page-cache fast),
CASMI_PREFETCH_TEST_GUARD=force (headroom 0: it pauses until it gives up), CASMI_PREFETCH_TEST_CGDIR=<dir> (memory.current / memory.max /
memory.stat read there), CASMI_PREFETCH_TEST_GIVEUP_S / CASMI_PREFETCH_TEST_PAUSE_S (default 900 / 5), CASMI_PREFETCH_TEST_PLAN=<file.npz>
(the planned page sets and windows, written before the plan is read), CASMI_PREFETCH_TEST_CAP_BYTES=<n> (the plan cap instead of PLAN_CAP)."""
import os
import sys
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):   # this process only: numpy needs no BLAS thread pool here
    os.environ.setdefault(_v, '1')
import io
import json
import signal
import threading
import queue
import time

T0 = time.time()
CODE = os.path.dirname(os.path.abspath(__file__))
PAGE = 4096
GAP_PAGES = 64           # 256 KB: page runs closer than this are read as one
PIECE_PAGES = 64         # S1b (2026-11-07, KT-IO): 256 KB, the largest single pread (8 MB pieces ran at ~2.6 MBps on gcsfuse vs ~9 MBps)
THREADS = 32             # S1b (KT-IO): 32 pread threads (8 gave 4.4-9.1 MBps in a slow session; 16-256 saturate at ~8-10 MBps)
GUARD_EVERY = 64 << 20   # bytes dispatched between two memory-guard checks
GUARD_MIN = 6 << 30      # s1fold F6: pause while the anon headroom (memory.max - memory.stat anon) is below 6 GiB
PLAN_CAP = 12 << 30      # s1fold F6: the plan (warm + (a) + (b)) is capped at 12 GiB in consumption order
PPM = 12.0               # the run's windows are 10 ppm
BLOCK_A, BLOCK_B = 32, 25
N_EDIT = 66              # signed edit deltas at GEN_VERSION 2: 32 groups x (+, -) and +-H2
FEAT_KEYS = ['n_sid', 'n_pmid', 'n_syn', 'n_patent', 'n_cid', 'in_pc', 'in_coc', 'in_tr', 'tr_nspec', 'tr_nlib', 'tr_e180',
             'np_likeness', 'coc_annot', 'n_org', 'n_coll']                                     # featurize.FEAT_KEYS (score_shortlist)
DBPAR_DBF = ['n_sid', 'n_pmid', 'in_pc', 'in_coc', 'in_tr', 'tr_nlib', 'np_likeness', 'coc_annot', 'n_org']   # genpool._DBPAR_DBF
FILES_A = ['mono', 'off', 'blob', 'maccs', 'ik14'] + ['f_' + k for k in FEAT_KEYS] + ['f_formula_id', 'npl']
FILES_B = ['f_' + k for k in DBPAR_DBF] + ['ik14', 'maccs', 'blob', 'off', 'mono']
FNAME = {'mono': 'mono.npy', 'off': 'smiles_off.npy', 'blob': 'smiles.bin', 'maccs': 'f_maccs.npy', 'ik14': 'ik14.npy', 'npl': 'f_npl.npy'}
ST = {'bytes': 0, 'kill_bytes': 0}
_LOG = threading.Lock()
np = None   # numpy, imported in main()


def log(msg):
    try:
        with _LOG:
            sys.stdout.write(f'[prefetchd {time.time() - T0:8.1f}s] {msg}\n')
            sys.stdout.flush()
    except Exception:
        pass


def _on_term(signum, frame):
    try:
        os.write(1, f'[prefetchd {time.time() - T0:8.1f}s] PREFETCH_TERM signal {signum} (the run ends or stopped it); bytes read '
                    f'{ST["bytes"]}\n'.encode())
    except Exception:
        pass
    os._exit(0)


def npy_layout(fd):
    """(data offset, bytes per row, rows, dtype) of an .npy file, from its header (read with os.pread)."""
    import numpy.lib.format as NF
    bio = io.BytesIO(os.pread(fd, 1 << 16, 0))
    ver = NF.read_magic(bio)
    if ver == (1, 0):
        shape, fortran, dt = NF.read_array_header_1_0(bio)
    elif ver == (2, 0):
        shape, fortran, dt = NF.read_array_header_2_0(bio)
    else:
        shape, fortran, dt = NF._read_array_header(bio, ver)
    assert not fortran and len(shape) >= 1, f'unexpected array layout {shape} fortran {fortran}'
    row = dt.itemsize * (int(np.prod(shape[1:], dtype=np.int64)) if len(shape) > 1 else 1)
    return bio.tell(), row, int(shape[0]), dt


class DBFile:
    """One database file: read-only fd, layout, and the bitmap of its pages already planned (read or queued)."""
    def __init__(self, name, path):
        self.name, self.path = name, path
        self.fd = os.open(path, os.O_RDONLY)
        self.size = os.fstat(self.fd).st_size
        if name == 'blob':
            self.hdr, self.row, self.n, self.dtype = 0, 1, self.size, np.dtype(np.uint8)
        else:
            self.hdr, self.row, self.n, self.dtype = npy_layout(self.fd)
        self.done = np.zeros((self.size + PAGE - 1) // PAGE, bool)

    def whole(self):
        return [(self, o, min(PIECE_PAGES * PAGE, self.size - o)) for o in range(0, self.size, PIECE_PAGES * PAGE)]


def open_files(D):
    F = {}
    for n in dict.fromkeys(FILES_A + FILES_B):
        p = os.path.join(D, FNAME.get(n, n + '.npy'))
        try:
            F[n] = DBFile(n, p)
        except Exception as e:
            log(f'PREFETCH_WARN {os.path.basename(p)} not prefetched: {type(e).__name__} {str(e)[:160]}')
    if 'mono' in F:   # every row array must have mono's rows (smiles_off one more); anything else is a layout this code does not know
        N = F['mono'].n
        for n in list(F):
            f = F[n]
            want = None if n == 'blob' else N + 1 if n == 'off' else N
            if want is not None and (f.n != want or f.hdr + f.n * f.row > f.size):
                log(f'PREFETCH_WARN {os.path.basename(f.path)} not prefetched: {f.n} rows of {f.row} bytes in a {f.size}-byte file '
                    f'(expected {want} rows; mono.npy has {N})')
                os.close(f.fd); del F[n]
    return F


def mem_files():
    """(usage file, limit file) of this process's cgroup and its ancestors (v2), or the v1 memory controller."""
    t = os.environ.get('CASMI_PREFETCH_TEST_CGDIR')
    if t:
        return [(os.path.join(t, 'memory.current'), os.path.join(t, 'memory.max'))]
    out = []
    try:
        lines = open('/proc/self/cgroup').read().splitlines()
    except Exception:
        lines = []
    for ln in lines:
        hid, ctrl, path = (ln.split(':', 2) + ['', ''])[:3]
        if hid == '0' and ctrl == '':
            d = os.path.normpath('/sys/fs/cgroup/' + path.lstrip('/'))
            while d.startswith('/sys/fs/cgroup'):
                if os.path.isfile(d + '/memory.current') and os.path.isfile(d + '/memory.max'):
                    out.append((d + '/memory.current', d + '/memory.max'))
                if d == '/sys/fs/cgroup':
                    break
                d = os.path.dirname(d)
        elif 'memory' in ctrl.split(','):
            for d in (os.path.normpath('/sys/fs/cgroup/memory/' + path.lstrip('/')), '/sys/fs/cgroup/memory'):
                if os.path.isfile(d + '/memory.usage_in_bytes') and os.path.isfile(d + '/memory.limit_in_bytes'):
                    out.append((d + '/memory.usage_in_bytes', d + '/memory.limit_in_bytes'))
                    break
    if not out and os.path.isfile('/sys/fs/cgroup/memory.current') and os.path.isfile('/sys/fs/cgroup/memory.max'):
        out.append(('/sys/fs/cgroup/memory.current', '/sys/fs/cgroup/memory.max'))
    return list(dict.fromkeys(out))


class Guard:
    """Memory guard: ok() returns once the anon headroom is >= 6 GiB (pausing 5 s at a time, logged), or False after 900 s of pauses.
    s1fold F6: headroom = memory.max - memory.stat anon (v1 total_rss), the smallest over the limited cgroups; page cache is not counted."""
    def __init__(self):
        self.force = os.environ.get('CASMI_PREFETCH_TEST_GUARD', '') == 'force'
        self.giveup = float(os.environ.get('CASMI_PREFETCH_TEST_GIVEUP_S', '900'))
        self.step = float(os.environ.get('CASMI_PREFETCH_TEST_PAUSE_S', '5'))
        self.files = mem_files()
        self.paused, self.pauses, self.gave_up, self.min_h, self.err = 0.0, 0, False, None, False
        self.noanon = set()

    @staticmethod
    def anon(cur):
        """memory.stat 'anon' (cgroup v2) or 'total_rss' (v1) of the cgroup whose usage file is cur, bytes; None when unavailable."""
        try:
            with open(os.path.join(os.path.dirname(cur), 'memory.stat')) as fh:
                kv = dict(ln.split()[:2] for ln in fh if len(ln.split()) >= 2)
            v = kv.get('anon', kv.get('total_rss'))
            return None if v is None else int(v)
        except Exception:
            return None

    def headroom(self):
        """Smallest (limit - anon) over the limited cgroups, bytes; None when no limit applies. A cgroup without a readable anon value
        counts its usage file instead (memory.current >= anon, so the headroom is underestimated: conservative), logged once per cgroup."""
        if self.force:
            return 0
        h = None
        for cur, mx in self.files:
            with open(mx) as fh:
                m = fh.read().strip()
            if m == 'max' or int(m) >= 1 << 60:
                continue
            a = self.anon(cur)
            if a is None:
                with open(cur) as fh:
                    a = int(fh.read().strip())
                d = os.path.dirname(cur)
                if d not in self.noanon:
                    self.noanon.add(d)
                    log(f'PREFETCH_WARN memory guard: no anon value in {d}/memory.stat: its usage file {os.path.basename(cur)} counts instead')
            h = int(m) - a if h is None else min(h, int(m) - a)
        return h

    def describe(self):
        try:
            h = self.headroom()
        except Exception as e:
            return f'unreadable ({type(e).__name__})'
        return (f'files {[os.path.dirname(c) for c, _ in self.files] or "-"}, anon headroom (memory.max - anon) ' +
                ('unlimited' if h is None else f'{h / 2**30:.2f} GiB') + f', pause below {GUARD_MIN / 2**30:g} GiB' +
                (' (TEST: forced to 0)' if self.force else '') + self.stat())

    def stat(self):
        """' cg_anon_GiB=.. cg_file_GiB=..' from the first cgroup's memory.stat (diagnostics only; since s1fold F6 the guard counts anon only)."""
        try:
            for cur, _ in self.files:
                p = os.path.join(os.path.dirname(cur), 'memory.stat')
                if os.path.isfile(p):
                    kv = dict(ln.split()[:2] for ln in open(p) if len(ln.split()) >= 2)
                    a, f = kv.get('anon', kv.get('total_rss')), kv.get('file', kv.get('total_cache'))
                    if a is not None and f is not None:
                        return f' cg_anon_GiB={int(a) / 2**30:.2f} cg_file_GiB={int(f) / 2**30:.2f}'
        except Exception:
            pass
        return ''

    def ok(self):
        if self.gave_up:
            return False
        while True:
            try:
                h = self.headroom()
            except Exception as e:   # an unreadable limit file disables the guard (logged once)
                if not self.err:
                    self.err = True
                    log(f'PREFETCH_WARN memory guard off: {type(e).__name__} {str(e)[:160]}')
                return True
            if h is not None:
                self.min_h = h if self.min_h is None else min(self.min_h, h)
            if h is None or h >= GUARD_MIN:
                return True
            if self.paused >= self.giveup:
                self.gave_up = True
                log(f'PREFETCH_GIVEUP memory guard: {self.paused:.0f} s of pauses in total (limit {self.giveup:.0f} s), anon headroom '
                    f'{h / 2**30:.2f} GiB: the rest of the plan is not read')
                return False
            self.pauses += 1
            log(f'memory guard pause {self.pauses}: anon headroom {h / 2**30:.2f} GiB < {GUARD_MIN / 2**30:g} GiB, sleeping {self.step:g} s '
                f'(paused {self.paused:.0f} s so far)')
            time.sleep(self.step)
            self.paused += self.step


class Reader:
    """Reads (file, offset, nbytes) pieces with THREADS threads (os.pread); the dispatcher consults the guard every GUARD_EVERY bytes."""
    def __init__(self, guard):
        self.guard, self.lock = guard, threading.Lock()
        self.bytes = self.reads = self.errors = self.short = 0
        self.prog = None

    def progress(self, total, label):
        self.prog = dict(total=total, label=label, next=1, b0=self.bytes, t0=time.time(), p0=self.guard.paused)

    def _tick(self):   # under self.lock
        p = self.prog
        if not p or p['total'] <= 0:
            return
        d = self.bytes - p['b0']
        while p['next'] <= 10 and d >= p['total'] * p['next'] / 10:
            el = time.time() - p['t0']; pz = self.guard.paused - p['p0']
            log(f"{p['label']} {p['next'] * 10}%: bytes={d} of {p['total']} s={el:.1f} MBps={d / 1e6 / max(el - pz, 1e-6):.1f} "
                f'paused_s={self.guard.paused:.0f}')
            p['next'] += 1

    def run(self, pieces, cb=None):
        """True when every piece was dispatched; False when the guard gave up first."""
        q = queue.Queue(maxsize=2 * THREADS)

        def work():
            while True:
                it = q.get()
                if it is None:
                    return
                f, off, n = it
                got, parts = 0, []
                try:
                    while got < n:
                        b = os.pread(f.fd, n - got, off + got)
                        if not b:
                            break
                        got += len(b)
                        if cb is not None:
                            parts.append(b)
                    if cb is not None and got:
                        cb(f, off, parts[0] if len(parts) == 1 else b''.join(parts))
                except Exception as e:
                    with self.lock:
                        self.errors += 1
                        ne = self.errors
                    if ne <= 5:
                        log(f'PREFETCH_WARN read {os.path.basename(f.path)} @{off}+{n}: {type(e).__name__} {str(e)[:160]}')
                with self.lock:
                    self.bytes += got; self.reads += 1; ST['bytes'] = self.bytes
                    if got < n:
                        self.short += 1
                    self._tick()
                    if ST['kill_bytes'] and self.bytes >= ST['kill_bytes']:   # test hook
                        log(f'TEST: SIGKILL to itself at {self.bytes} bytes read')
                        os.kill(os.getpid(), signal.SIGKILL)

        ths = [threading.Thread(target=work, daemon=True) for _ in range(THREADS)]
        for t in ths:
            t.start()
        ok, since = True, GUARD_EVERY   # the guard is consulted before the first piece
        for it in pieces:
            if since >= GUARD_EVERY:
                since = 0
                if not self.guard.ok():
                    ok = False
                    break
            q.put(it)
            since += it[2]
        for _ in ths:
            q.put(None)
        for t in ths:
            t.join()
        return ok


def plan_file(f, s, e, out):
    """Page runs [s, e) of one block in one file -> pieces of the pages not planned before. Runs are merged at a 256 KB gap; within a
    run, unread spans closer than 256 KB are read together; pieces are <= 8 MB and end at the file end."""
    if not len(s):
        return
    o = np.argsort(s, kind='stable')
    s, e = s[o], np.maximum.accumulate(e[o])
    brk = np.flatnonzero(s[1:] > e[:-1] + GAP_PAGES) + 1
    first = np.concatenate(([0], brk)).astype(np.int64)
    last = np.concatenate((brk - 1, [len(s) - 1])).astype(np.int64)
    for a, b in zip(s[first].tolist(), e[last].tolist()):
        b = min(b, len(f.done))
        if b <= a:
            continue
        u = np.flatnonzero(~f.done[a:b])
        if not len(u):
            continue   # every page of this run is planned already
        u = u + a
        cut = np.flatnonzero(np.diff(u) > GAP_PAGES + 1) + 1
        ps_ = u[np.concatenate(([0], cut)).astype(np.int64)].tolist()
        pe_ = (u[np.concatenate((cut - 1, [len(u) - 1])).astype(np.int64)] + 1).tolist()
        for ps, pe in zip(ps_, pe_):
            f.done[ps:pe] = True
            for q0 in range(ps, pe, PIECE_PAGES):
                q1 = min(pe, q0 + PIECE_PAGES)
                n = min(q1 * PAGE, f.size) - q0 * PAGE
                if n > 0:
                    out.append((f, q0 * PAGE, n))


def meter(f, n=64, conc=8):
    """Session meter: n random 4 KB preads at 1 MB-aligned offsets, conc at a time."""
    from concurrent.futures import ThreadPoolExecutor
    nu = f.size >> 20
    if nu < 1:
        log('SESSION_METER skipped: file smaller than 1 MB')
        return
    k = min(n, nu)
    units = np.random.default_rng().choice(nu, size=k, replace=False)

    def one(u):
        t = time.perf_counter()
        os.pread(f.fd, 4096, int(u) << 20)
        return time.perf_counter() - t
    with ThreadPoolExecutor(conc) as ex:
        lat = np.array(list(ex.map(one, units))) * 1e3
    log(f'SESSION_METER {os.path.basename(f.path)} random 4 KB preads n={k} at {conc} concurrent: median_ms={np.median(lat):.3f} '
        f'p90_ms={np.quantile(lat, .9):.3f} max_ms={lat.max():.3f}')


def edit_deltas(fjson):
    """GEN_* of the stage-B config into this process's environment, then transforms' signed deltas in dbpar_candidates order; None
    (parent-pool part skipped, logged) when the config has no database-edit generation or the count is not N_EDIT."""
    try:
        cfg = json.load(open(fjson))
        gen = cfg.get('gen') or {}
        for k, v in gen.items():
            os.environ[str(k)] = str(v)
        if str(gen.get('GEN_DBEDIT', '0')) != '1' or int(cfg.get('stageb_version', 1)) < 2 or cfg.get('no_gen'):
            log(f'PREFETCH_WARN parent-pool part skipped: no database-edit generation in the stage-B config (GEN_DBEDIT '
                f'{gen.get("GEN_DBEDIT")}, stageb_version {cfg.get("stageb_version")}, no_gen {cfg.get("no_gen")})')
            return None
        if CODE not in sys.path:
            sys.path.append(CODE)
        try:
            import transforms as TF
        except ImportError:   # -I leaves out the user site; RDKit may have been pip-installed there by ensure_rdkit
            import site
            if site.getusersitepackages() not in sys.path:
                sys.path.append(site.getusersitepackages())
            import transforms as TF
        dms = np.array([sg * d for d in TF.DELTA.values() for sg in (1, -1)] + [TF.DELTA_H2, -TF.DELTA_H2], np.float64)
        assert len(dms) == N_EDIT, f'{len(dms)} signed edit deltas, expected {N_EDIT} (GEN_VERSION {TF.GEN_VERSION})'
        log(f'edit windows: {len(dms)} signed deltas (GEN_VERSION {TF.GEN_VERSION}, {len(TF.DELTA)} groups + H2, {len(np.unique(dms))} distinct)')
        return dms
    except Exception as e:
        log(f'PREFETCH_WARN parent-pool part skipped: {type(e).__name__} {str(e)[:240]}')
        return None


def oom_victim():
    """s1fold F5 (work/kr_1106/verify/memo.md R3): oom_score_adj 1000 for this process (raising it needs no privilege), so a cgroup OOM
    kill takes the daemon, whose death changes nothing, before the run's main process. Never raises; returns the value read back."""
    try:
        with open('/proc/self/oom_score_adj', 'w') as fh:
            fh.write('1000')
    except Exception:
        pass
    try:
        with open('/proc/self/oom_score_adj') as fh:
            return fh.read().strip()
    except Exception as e:
        return f'unreadable ({type(e).__name__})'


def main(argv):
    global np
    import numpy
    np = numpy
    signal.signal(signal.SIGTERM, _on_term)
    oom = oom_victim()
    ks = os.environ.get('CASMI_PREFETCH_TEST_KILL_S')
    if ks:   # test hook: an abrupt death of the daemon (no PREFETCH_DONE, no cleanup)
        tk = threading.Timer(float(ks), lambda: os.kill(os.getpid(), signal.SIGKILL))
        tk.daemon = True
        tk.start()
        log(f'TEST: SIGKILL to itself in {float(ks):g} s')
    kb = os.environ.get('CASMI_PREFETCH_TEST_KILL_BYTES')
    if kb:
        ST['kill_bytes'] = int(float(kb))
        log(f'TEST: SIGKILL to itself once {ST["kill_bytes"]} bytes are read')
    if len(argv) < 3:
        log('PREFETCH_ERROR usage: prefetchd.py STRUCTDB prefetch_M.npy features.json')
        return 2
    D, mpath, fjson = argv[:3]
    log(f'start pid {os.getpid()} | structdb {D} | masses {mpath} | stage-B config {fjson} | python {sys.version.split()[0]} '
        f'numpy {np.__version__} | oom_score_adj {oom}')
    dms = edit_deltas(fjson)
    F = open_files(D)
    if 'mono' not in F or 'off' not in F:
        log('PREFETCH_ERROR mono.npy / smiles_off.npy unavailable: no window can be computed, nothing is read')
        return 1
    if 'blob' in F:
        meter(F['blob'])
    M = np.asarray(np.load(mpath), np.float64).ravel()
    idx = np.flatnonzero(np.isfinite(M) & (M > 0))
    guard = Guard()
    rd = Reader(guard)
    log(f'molecules {len(M)}, with a mass {len(idx)} | files {len(F)} | memory guard: {guard.describe()}')
    if not len(idx):
        log(f'PREFETCH_DONE bytes=0 planned=0 s={time.time() - T0:.1f} MBps=0 paused_s=0 gave_up=0 errors=0 (no molecule with a mass)')
        return 0
    fm, fo = F['mono'], F['off']
    warm = fm.size + fo.size
    st = {'planned': warm, 'cut': 0}

    def done(note=''):
        el = time.time() - T0
        try:
            import resource
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        except Exception:
            rss = -1
        mh = 'n/a' if guard.min_h is None else f'{guard.min_h / 2**30:.2f}'
        log(f'PREFETCH_DONE bytes={rd.bytes} planned={st["planned"]} s={el:.1f} MBps={rd.bytes / 1e6 / max(el - guard.paused, 1e-6):.1f} '
            f'paused_s={guard.paused:.0f} gave_up={int(guard.gave_up)} errors={rd.errors} short={rd.short} reads={rd.reads} '
            f'cut={st["cut"]} min_headroom_GiB={mh} maxrss_MB={rss:.0f}{guard.stat()}' + (f' | {note}' if note else ''))

    # 3. warm mono.npy into RAM, then the windows
    t = time.time()
    mono = np.empty(fm.n, fm.dtype)
    mb = mono.view(np.uint8)

    def cb_mono(f, off, data):
        a, b = max(off, f.hdr), min(off + len(data), f.hdr + f.n * f.row)
        if b > a:
            mb[a - f.hdr:b - f.hdr] = np.frombuffer(data, np.uint8, count=b - a, offset=a - off)
    if not rd.run(fm.whole(), cb=cb_mono):
        done('gave up while warming mono.npy: plan not computed')
        return 0
    fm.done[:] = True
    if rd.errors or rd.short:
        log('PREFETCH_ERROR mono.npy was not read completely: no window can be computed')
        done('mono.npy incomplete')
        return 1
    Ma = M[idx]
    wa_lo = np.searchsorted(mono, Ma * (1 - PPM * 1e-6), 'left').astype(np.int64)
    wa_hi = np.searchsorted(mono, Ma * (1 + PPM * 1e-6), 'right').astype(np.int64)
    wb_lo = wb_hi = None
    if dms is not None:
        tg = Ma[:, None] - dms[None, :]
        wb_lo = np.searchsorted(mono, (tg * (1 - PPM * 1e-6)).ravel(), 'left').astype(np.int64).reshape(tg.shape)
        wb_hi = np.searchsorted(mono, (tg * (1 + PPM * 1e-6)).ravel(), 'right').astype(np.int64).reshape(tg.shape)
    del mono, mb
    log(f'warm mono.npy: {fm.size} bytes in {time.time() - t:.1f} s | windows: stage A {int((wa_hi > wa_lo).sum())} of {len(idx)} '
        f'non-empty' + ('' if wb_lo is None else f', edit {int((wb_hi > wb_lo).sum())} of {wb_lo.size} non-empty'))
    # smiles_off.npy: read whole; the values at the window bounds are kept
    t = time.time()
    need = np.unique(np.concatenate([wa_lo, wa_hi] + ([] if wb_lo is None else [wb_lo.ravel(), wb_hi.ravel()])))
    offv = np.zeros(len(need), np.int64)
    got = np.zeros(len(need), bool)

    def cb_off(f, off, data):
        r0 = max(0, -(-(off - f.hdr) // f.row))
        r1 = min(f.n, (off + len(data) - f.hdr) // f.row)
        if r1 <= r0:
            return
        i0, i1 = np.searchsorted(need, r0, 'left'), np.searchsorted(need, r1, 'left')
        if i1 <= i0:
            return
        v = np.frombuffer(data, f.dtype, count=r1 - r0, offset=f.hdr + r0 * f.row - off)
        offv[i0:i1] = v[need[i0:i1] - r0]
        got[i0:i1] = True
    if not rd.run(fo.whole(), cb=cb_off):
        done('gave up while warming smiles_off.npy: plan not computed')
        return 0
    fo.done[:] = True
    for i in np.flatnonzero(~got):   # only if a piece failed or a row straddled two pieces
        offv[i] = int(np.frombuffer(os.pread(fo.fd, fo.row, fo.hdr + int(need[i]) * fo.row), fo.dtype)[0])
    log(f'warm smiles_off.npy: {fo.size} bytes in {time.time() - t:.1f} s | window bounds {len(need)}, filled by single reads {int((~got).sum())}')

    def ranges(f, lo, hi):
        if f.name == 'blob':
            b0, b1 = offv[np.searchsorted(need, lo)], offv[np.searchsorted(need, hi)]
        elif f.name == 'off':
            b0, b1 = f.hdr + lo * f.row, f.hdr + (hi + 1) * f.row
        else:
            b0, b1 = f.hdr + lo * f.row, f.hdr + hi * f.row
        m = b1 > b0
        return b0[m] // PAGE, (b1[m] + PAGE - 1) // PAGE

    # 4. the plan
    t = time.time()
    pa, pb = [], []
    fa = [F[n] for n in FILES_A if n in F]
    for b0 in range(0, len(idx), BLOCK_A):
        lo, hi = wa_lo[b0:b0 + BLOCK_A], wa_hi[b0:b0 + BLOCK_A]
        m = hi > lo
        for f in fa:
            plan_file(f, *ranges(f, lo[m], hi[m]), pa)
    if wb_lo is not None:
        fb = [F[n] for n in FILES_B if n in F]
        for b0 in range(0, len(idx), BLOCK_B):
            lo, hi = wb_lo[b0:b0 + BLOCK_B].ravel(), wb_hi[b0:b0 + BLOCK_B].ravel()
            m = hi > lo
            for f in fb:
                plan_file(f, *ranges(f, lo[m], hi[m]), pb)
    # s1fold F6: the plan, warm included, is capped at PLAN_CAP bytes in consumption order (warm, the (a) pieces, the (b) pieces): the first
    # piece that does not fit and every later piece are dropped and left to the run's own reads. The page sets are then rebuilt from the
    # kept pieces (done = warm + the pages of every planned piece), so the test plan dump shows the capped plan. Not binding: no change.
    try:
        cap = int(float(os.environ.get('CASMI_PREFETCH_TEST_CAP_BYTES', PLAN_CAP)))
    except ValueError:
        cap = PLAN_CAP
    na0, nb0, ba0, bb0 = len(pa), len(pb), sum(p[2] for p in pa), sum(p[2] for p in pb)
    room, ka, kb = cap - warm, 0, 0
    while ka < len(pa) and pa[ka][2] <= room:
        room -= pa[ka][2]; ka += 1
    if ka == len(pa):
        while kb < len(pb) and pb[kb][2] <= room:
            room -= pb[kb][2]; kb += 1
    if ka < len(pa) or kb < len(pb):
        pa, pb = pa[:ka], pb[:kb]
        for f in F.values():
            if f is not fm and f is not fo:
                f.done[:] = False
        for f, off, n in pa + pb:
            f.done[off // PAGE:(off + n + PAGE - 1) // PAGE] = True
    ba, bb = sum(p[2] for p in pa), sum(p[2] for p in pb)
    st['planned'] = warm + ba + bb
    st['cut'] = ba0 + bb0 - ba - bb
    capnote = (f'cap {cap / 2**30:.2f} GiB: not binding' if st['cut'] == 0 and ka == na0 and kb == nb0 else
               f'cap {cap / 2**30:.2f} GiB: BINDING, cut {na0 - ka} (a) and {nb0 - kb} (b) reads, {st["cut"]} bytes, in consumption order '
               f'(before the cap: (a) reads {na0}, bytes {ba0} | (b) reads {nb0}, bytes {bb0} | planned {warm + ba0 + bb0})')
    per = {}
    for f, _, n in pa + pb:
        per[f.name] = per.get(f.name, 0) + n
    log(f'PREFETCH_PLAN molecules {len(idx)} | (a) stage A: reads {len(pa)}, bytes {ba} | (b) parent pools: reads {len(pb)}, bytes {bb}'
        f'{" (skipped)" if wb_lo is None else ""} | warm {warm} | planned {st["planned"]} | {time.time() - t:.1f} s | MB per file '
        + ', '.join(f'{k} {v / 1e6:.0f}' for k, v in sorted(per.items(), key=lambda kv: -kv[1])) + f' | {capnote}')
    tp = os.environ.get('CASMI_PREFETCH_TEST_PLAN')
    if tp:   # tests only: the planned page sets and the windows
        try:
            np.savez_compressed(tp, idx=idx, M=M, wa_lo=wa_lo, wa_hi=wa_hi, dms=np.zeros(0) if dms is None else dms,
                                wb_lo=np.zeros((0, 0), np.int64) if wb_lo is None else wb_lo,
                                wb_hi=np.zeros((0, 0), np.int64) if wb_hi is None else wb_hi,
                                names=np.array(sorted(F)), **{'done_' + n: np.packbits(F[n].done) for n in F},
                                **{'npages_' + n: np.int64(len(F[n].done)) for n in F})
            log(f'TEST: plan written to {tp}')
        except Exception as e:
            log(f'PREFETCH_WARN plan dump failed: {type(e).__name__} {str(e)[:160]}')
    # 5. read the plan: (a) then (b)
    rd.progress(ba + bb, 'prefetch plan')
    t = time.time()
    if not rd.run(pa):
        done('gave up during the stage-A part')
        return 0
    log(f'stage-A part read: {ba} bytes in {time.time() - t:.1f} s')
    t = time.time()
    if not rd.run(pb):
        done('gave up during the parent-pool part')
        return 0
    log(f'parent-pool part read: {bb} bytes in {time.time() - t:.1f} s')
    done()
    return 0


if __name__ == '__main__':
    rc = 1
    try:
        rc = main(sys.argv[1:])
    except BaseException as e:   # never raise: the exit code is ignored by the run
        try:
            import traceback
            log(f'PREFETCH_ERROR {type(e).__name__}: {str(e)[:300]} | ' + traceback.format_exc()[-1200:].replace('\n', ' / '))
        except Exception:
            pass
    try:
        sys.stdout.flush()
    except Exception:
        pass
    os._exit(rc if isinstance(rc, int) else 1)
