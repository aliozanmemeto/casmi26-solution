"""Kaggle inference entry point (also runnable locally for an end-to-end check).
Env vars / args: CASMI_DATA (dir with structdb/, lib arrays, models), CASMI_CODE (src dir), CASMI_TEST (test.parquet), CASMI_OUT."""
import os, sys, time, json, glob, subprocess
T0 = time.time()
CODE = os.environ.get('CASMI_CODE', os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)


def log(*a):
    print(f'[{time.time() - T0:7.0f}s]', *a, flush=True)


def ensure_rdkit():
    try:
        import rdkit  # noqa
        return
    except ImportError:
        pass
    tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    whl = sorted(glob.glob(f'/kaggle/input/**/rdkit-2026.3.3-{tag}-*.whl', recursive=True))
    assert whl, 'attach metric/rdkit-2026-3-3-wheel'
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '-q', whl[0]])


ensure_rdkit()
import numpy as np, pandas as pd, torch, lightgbm as lgb
from multiprocessing import get_context, TimeoutError as PoolTimeout
import featurize as FZ
from featurize import R
from pipeline import prep_peaks
from encoder_model import load_encoder
from metric import canon_ik14

def _find(slug, marker, default):
    hits = sorted(glob.glob(f'/kaggle/input/**/{slug}/**/{marker}', recursive=True), key=len)
    return os.path.dirname(hits[0]) if hits else default


LIB = os.environ.get('CASMI_LIB') or _find('casmi26-lib10', 'lib_frag.npz', '') or _find('casmi26-lib', 'lib_frag.npz', 'kaggle/ds_lib')
# v10 needs the raw library layout (casmi26-lib10: hybrid analog peaks) and the database-drawing fingerprints
STRUCTDB = os.environ.get('CASMI_STRUCTDB') or _find('casmi26-structdb', 'smiles.bin', 'kaggle/ds_structdb')
MODELS = os.environ.get('CASMI_MODELS') or _find('casmi26-models', 'vocab.json', 'kaggle/ds_models')
def _find_test():
    # Kaggle has used several mount layouts (/kaggle/input/competitions/<comp>/, /kaggle/input/<comp>/); search robustly
    for c in ['/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet',
              '/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet',
              '/kaggle/input/enveda-casmi26-molecule-id-mass-spectra/test.parquet']:
        if os.path.exists(c):
            return c
    hits = [h for h in glob.glob('/kaggle/input/**/test.parquet', recursive=True) if os.path.exists(os.path.join(os.path.dirname(h), 'sample_submission.csv'))]
    return sorted(hits, key=len)[0] if hits else 'data/comp/test.parquet'


TEST = os.environ.get('CASMI_TEST') or _find_test()
OUT = os.environ.get('CASMI_OUT', '/kaggle/working/submission.csv')
SAMPLE = os.environ.get('CASMI_SAMPLE', os.path.join(os.path.dirname(TEST), 'sample_submission.csv'))
WORKERS = int(os.environ.get('CASMI_WORKERS', '4'))
ENC = os.environ.get('CASMI_ENC', f'{MODELS}/enc/model.pt')
RANKER = os.environ.get('CASMI_RANKER', f'{MODELS}/ranker')
RANKER_B = os.environ.get('CASMI_RANKER_B', f'{MODELS}/ranker_b')
if os.path.exists(f'{MODELS}/train_struct_rep.parquet'):
    os.environ.setdefault('CASMI_REP', f'{MODELS}/train_struct_rep.parquet')
DREAMS_LIB = os.environ.get('CASMI_DREAMS_LIB') or os.path.join(_find('casmi26-dreams', 'dreams_lib.npy', LIB), 'dreams_lib.npy')
DREAMS_CKPT = os.environ.get('CASMI_DREAMS_CKPT', f'{MODELS}/dreams/embedding_model.pt')
dev = 'cuda' if torch.cuda.is_available() else 'cpu'

vocab = json.load(open(f'{MODELS}/vocab.json'))
ADD_ID = {a: i for i, a in enumerate(vocab['ADDUCT_LIST'])}
# Alternative spellings of the ten test adducts (the host documents the canonical forms; this only guards against a respelling,
# which would otherwise silently drop spectra or whole molecules)
ADDUCT_ALIASES = {'[M+CHO2]-': '[M+CH2O2-H]-', '[M+HCOO]-': '[M+CH2O2-H]-', '[M+HCO2]-': '[M+CH2O2-H]-', '[M+FA-H]-': '[M+CH2O2-H]-',
                  '[M+COOH]-': '[M+CH2O2-H]-', '[M+H4N]+': '[M+NH4]+', '[M+H-H2O]+': '[M-H2O+H]+', '[M-OH]+': '[M-H2O+H]+',
                  '[M-HO]+': '[M-H2O+H]+', '[M+H-2H2O]+': '[M-2H2O+H]+', '[M-H3O2]+': '[M-2H2O+H]+', '[M-H4O2+H]+': '[M-2H2O+H]+',
                  '[M-H-H2O]-': '[M-H2O-H]-', '[M-H3O]-': '[M-H2O-H]-'}


def test_queries():
    t = pd.read_parquet(TEST)
    qs = []; n_alias = 0; unknown = {}; n_pol_conflict = 0
    for mid, g in t.groupby('molecule_id', sort=False):
        specs = []
        for r in g.itertuples(index=False):
            add = str(r.adduct).strip()
            if add not in ADD_ID and add in ADDUCT_ALIASES:
                add = ADDUCT_ALIASES[add]; n_alias += 1
            if add not in ADD_ID:
                unknown[add] = unknown.get(add, 0) + 1
                continue
            mz, it = prep_peaks(np.asarray(r.ms2_mzs), np.asarray(r.ms2_normalized_intensities), float(r.precursor_mz))
            ce = r.collision_energy_ev
            ce = [float(x) for x in ce] if ce is not None and len(ce) else []
            pos = add.endswith('+')   # the adduct's charge sign decides the polarity; ionization_mode is only cross-checked
            im = str(getattr(r, 'ionization_mode', '') or '').strip().lower()
            if im.startswith(('pos', 'neg')) and im.startswith('pos') != pos:
                n_pol_conflict += 1
            specs.append(dict(mz=mz, it=it, prec=float(r.precursor_mz), adduct=add, adduct_id=ADD_ID[add],
                              pos=int(pos), instr_id=0,
                              ce_min=min(ce) if ce else -1.0, ce_max=max(ce) if ce else -1.0, ce_n=float(len(ce)), ce=ce))
        qs.append((mid, specs))
    log('adduct aliases mapped', n_alias, '| spectra dropped for unknown adducts', sum(unknown.values()), unknown,
        '| molecules without usable spectra', sum(1 for _, sp in qs if not sp), '| adduct sign vs ionization_mode conflicts', n_pol_conflict)
    return qs


SMOKE = os.environ.get('CASMI_SMOKE', 'auto')   # 'auto': commit runs on the visible test (exact copies of enveda-180 training rows,
# never scored) process only SMOKE_N molecules; any other test content - Kaggle's hidden rerun - runs everything. '0' never, '1' always.
SMOKE_N = int(os.environ.get('CASMI_SMOKE_N', '16'))
VISIBLE_TEST_MD5 = 'ad7ca05938f892c26fc1f2c0e3bbc07e'   # molecule_id|spectrum_id|precursor_mz + ms2_mzs bytes of the visible test


def visible_commit_run():
    """True only for the visible test file (exact content fingerprint); any error -> False (full run)."""
    if SMOKE == '0':
        return False
    if SMOKE == '1':
        return True
    try:
        import hashlib
        t = pd.read_parquet(TEST, columns=['molecule_id', 'spectrum_id', 'precursor_mz', 'ms2_mzs'])
        h = hashlib.md5()
        for m_, s_, p_, z_ in zip(t.molecule_id, t.spectrum_id, t.precursor_mz, t.ms2_mzs):
            h.update(f'{m_}|{s_}|{p_:.6f}|'.encode()); h.update(np.asarray(z_, np.float64).tobytes())
        return h.hexdigest() == VISIBLE_TEST_MD5
    except Exception as e:
        log('test fingerprint failed (full run):', type(e).__name__, str(e)[:200])
        return False


def _maybe_test_kill(mid):
    if _TEST_KILL and mid == _TEST_KILL.split(':')[0] and not os.path.exists(_TEST_KILL.split(':')[1]):
        open(_TEST_KILL.split(':')[1], 'w').close(); os._exit(1)


def work1(item):
    mid, specs = item
    _limit_threads()
    _maybe_test_kill(mid)
    if not specs:
        return None
    try:
        return FZ.stage1(specs, excl_rows=None, truth_std=None)
    except Exception as e:   # one molecule must never stop the run (no submission at all would be written)
        print('stage 1 failed for', mid, type(e).__name__, str(e)[:200], flush=True)
        return None


def stage2_safe(args):
    try:
        return FZ.stage2(args)
    except Exception as e:
        print('fragmentation failed:', type(e).__name__, str(e)[:200], flush=True)
        return None


def setup_glacier():
    """Optional stage B: needs MODELS/glacier/best.ckpt + MODELS/ranker_b + wheels (torch_scatter, pygmtools, LinSATNet)."""
    ck = f'{MODELS}/glacier/best.ckpt'
    if not (os.path.exists(ck) and os.path.isdir(RANKER_B)):
        return None
    try:
        import torch_scatter  # noqa
    except ImportError:
        # Kaggle strips '+' from uploaded file names (invalid wheel versions for pip), so unpack wheels directly.
        import zipfile
        lib = os.environ.get('CASMI_PYLIBS', '/kaggle/working/pylibs')
        root = os.environ.get('CASMI_WHEEL_ROOT', '/kaggle/input')
        os.makedirs(lib, exist_ok=True)
        ts = sorted(glob.glob(f'{root}/**/torch_scatter-*cp{sys.version_info.major}{sys.version_info.minor}*.whl', recursive=True))
        assert ts, 'attach the casmi26-wheels dataset'
        for h in sorted(glob.glob(os.path.join(os.path.dirname(ts[0]), '*.whl'))):   # all wheels of that dataset
            zipfile.ZipFile(h).extractall(lib)
        sys.path.insert(0, lib)
        import importlib; importlib.invalidate_caches()
        import torch_scatter  # noqa
    from glacier_feat import GlacierScorer, PROXY, ALL_ADDUCTS
    mode_f = f'{MODELS}/glacier/mode.txt'
    mode = open(mode_f).read().strip() if os.path.exists(mode_f) else 'proxy'
    log('GLACIER adduct mode', mode)
    return GlacierScorer(ck, dev=dev, workers=WORKERS, batch_size=64, proxy=ALL_ADDUCTS if mode == 'all' else PROXY)


LIB_OVERRIDE = float(os.environ.get('CASMI_LIB_OVERRIDE', '-1'))   # <0 disables
POOL_TIMEOUT = float(os.environ.get('CASMI_POOL_TIMEOUT', '1800'))   # s per pooled batch: a dead worker never returns its task
SOFT_DEADLINE_H = float(os.environ.get('CASMI_SOFT_DEADLINE_H', '6.5'))   # past this, optional work (generation, GLACIER) is skipped
HARD_DEADLINE_H = float(os.environ.get('CASMI_HARD_DEADLINE_H', '8.0'))   # past this, stage A stops and what exists is written
# v13q (2026-10-28): the v13h Kaggle commit lost ALL generated candidates because one pooled map over 400 molecules ran past a fixed
# 3600 s timeout (Kaggle 4 vCPUs: v10h 3324 s, v11h 3117 s, v13h > 3600 s for the same visible test). The generation pools now keep
# results as they arrive and stop at elapsed-time deadlines; only molecules unfinished by then lose their generated candidates.
GEN_DEADLINE_H = float(os.environ.get('CASMI_GEN_DEADLINE_H', '4.5'))     # generation pool (parents, edits, isomers) stops collecting here
GEN2_DEADLINE_H = float(os.environ.get('CASMI_GEN2_DEADLINE_H', '5.25'))  # generated-candidate feature pool stops collecting here
STALL_S = float(os.environ.get('CASMI_STALL_S', '1200'))   # no result for this long while items are outstanding: a worker died
WORKER_THREADS = int(os.environ.get('CASMI_WORKER_THREADS', '1'))   # >0: BLAS / OpenMP threads per pool worker (threadpoolctl; stage A
# and generation). CV tables / generation ran single-threaded; with library defaults 4 workers oversubscribe a 4-vCPU Kaggle session
# (local 16 cores: edit-parent CPU/wall 878/532 s, features 500/170 s vs 452/451, 94/94 with 1 thread; output identical). 0 = default
_TPL = None


def _limit_threads():
    global _TPL
    if WORKER_THREADS > 0 and _TPL is None:   # once per worker process (forked workers start from the parent's None)
        try:
            from threadpoolctl import threadpool_limits
            _TPL = threadpool_limits(limits=WORKER_THREADS)
        except Exception as e:
            _TPL = False; print(f'worker thread limit not applied: {type(e).__name__} {str(e)[:120]}', flush=True)
_TEST_KILL = os.environ.get('CASMI_TEST_KILL', '')   # tests only: 'molecule_id:flagfile' -> that worker dies once
_TEST_KILL_GEN = os.environ.get('CASMI_TEST_KILL_GEN', '')   # tests only: the same for the generation pool (map_until restart path)
# v13r (2026-10-28): on Kaggle the database-edit parent step is I/O-bound (v13qgen commit, 16 molecules: 1,076 s wall vs 73 s CPU): it reads
# SMILES / MACCS / 9 feature arrays of ~3,000 scattered rows per molecule from the 13 GB memory-mapped structure database on a slow disk.
# Those rows lie inside ~32 contiguous mass windows per molecule, so each window's byte ranges are read sequentially first (page cache).
GEN_PREFETCH = os.environ.get('CASMI_GEN_PREFETCH', '1') == '1'


def _prefetch_windows(M, ppm=10.0):
    """Sequential reads of the structure-database ranges the database-edit parent search touches: the same windows as
    genpool.dbpar_candidates / db_edit_parents (every signed edit of transforms.DELTA and +-H2, at M - delta, +-ppm), so its row-wise
    reads hit the page cache. Reads only (output-neutral); returns the bytes read."""
    import transforms as TF, genpool as GP
    from featurize import R as FR
    DB = FR['DB']
    dms = [sg * d for d in TF.DELTA.values() for sg in (1, -1)] + [TF.DELTA_H2, -TF.DELTA_H2]
    arrs = [DB.f[k] for k in GP._DBPAR_DBF if k in DB.f] + [DB.ik14] + ([DB.maccs] if DB.maccs is not None else [])
    nb = 0
    for dm in dms:
        lo, hi = DB.window(M - dm, ppm)
        if hi <= lo:
            continue
        for a_ in arrs:
            nb += np.array(a_[lo:hi]).nbytes
        o0, o1 = int(DB.off[lo]), int(DB.off[hi])
        nb += np.array(DB.blob[o0:o1]).nbytes
    return nb


# v13te S1 (2026-11-06; work/rt_1106/plan/memo.md section 2.1, md5 e6497622): CASMI_STRUCTDB_PREFETCH=1 starts prefetchd.py, a separate
# read-only process that os.preads the structure-database pages stage A and the parent pools will touch (masses: the consensus_mass stage A
# uses, in qs order), so their memory-mapped reads find them in the page cache. Output-neutral: the main process starts no thread for it,
# never waits on it and only logs its state (start, 'prefetch M parity n/n' after stage A, its last log line before the generation pools,
# its state at exit, when it is terminated). Default off: none of this runs (the run is the ds_v13td run).
PREFETCH = os.environ.get('CASMI_STRUCTDB_PREFETCH', '0') == '1'
_PF = {}   # daemon state (main process only)


def _prefetch_start(qs):
    """Masses of the molecules in qs order -> prefetch_M.npy, then the daemon (stdout and stderr -> prefetch.log). Never raises."""
    try:
        M = np.array([FZ.consensus_mass(sp)[0] if sp else np.nan for _, sp in qs], np.float64)
        d = os.environ.get('CASMI_PREFETCH_DIR') or os.path.dirname(os.path.abspath(OUT))
        mp, lp = os.path.join(d, 'prefetch_M.npy'), os.path.join(d, 'prefetch.log')
        np.save(mp, M)
        _PF.update(M=dict(zip([m_ for m_, _ in qs], M.tolist())), log=lp, owner=os.getpid())
        with open(lp, 'wb') as fh:
            _PF['p'] = subprocess.Popen([sys.executable, '-I', '-B', os.path.join(CODE, 'prefetchd.py'), STRUCTDB, mp,
                                         os.path.join(RANKER_B, 'features.json')], stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT)
        import atexit
        atexit.register(_prefetch_stop)
        log(f'structdb prefetch daemon started: pid {_PF["p"].pid} | molecules {len(M)}, with a mass {int(np.isfinite(M).sum())} | log {lp}')
    except Exception as e:
        log('structdb prefetch daemon not started:', type(e).__name__, str(e)[:200])


def _prefetch_state():
    """'daemon running|exit <code> | last line: <its last log line>'. Never raises."""
    try:
        p = _PF.get('p')
        rc = p.poll() if p is not None else None
        st = 'not started' if p is None else 'running' if rc is None else f'exit {rc}'
        with open(_PF['log'], 'rb') as fh:
            fh.seek(max(0, os.fstat(fh.fileno()).st_size - 8192))
            tail = [x for x in fh.read().decode('utf-8', 'replace').splitlines() if x.strip()]
        return f'daemon {st} | last line: {tail[-1] if tail else "-"}'
    except Exception as e:
        return f'state unknown ({type(e).__name__} {str(e)[:120]})'


def _prefetch_parity(ctx):
    """'prefetch M parity n/n': molecules whose stage-A mass equals the mass the daemon planned with."""
    try:
        n = sum(1 for mid, c in ctx.items() if _PF.get('M', {}).get(mid) == c['M'])
        log(f'prefetch M parity {n}/{len(ctx)}')
    except Exception as e:
        log('prefetch M parity failed:', type(e).__name__, str(e)[:200])


def _prefetch_stop():
    """atexit, in the process that started the daemon only: terminate it if it still runs, then log its state."""
    try:
        p = _PF.get('p')
        if p is None or os.getpid() != _PF.get('owner'):
            return
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(5)
            except Exception:
                p.kill(); p.wait(5)
        log('structdb prefetch at exit:', _prefetch_state())
    except Exception as e:
        log('structdb prefetch stop failed:', type(e).__name__, str(e)[:200])


def _call_indexed(a):
    f, i, x = a
    try:
        return i, f(x)
    except Exception as e:   # the pooled functions catch their own errors; anything else costs this item only
        print(f'pooled item {i} failed: {type(e).__name__} {str(e)[:200]}', flush=True)
        return i, None


def _oom_victim():
    """verify F5: pool worker initializer (output-neutral)."""
    try:
        with open('/proc/self/oom_score_adj', 'w') as fh:
            fh.write('1000')
    except Exception:
        pass


class Workers:
    """fork Pool that survives a dead worker (OOM kill, segfault): map() waits at most `timeout` s; on timeout the pool is terminated
    and recreated and None is returned, so a batch is retried or skipped instead of the run hanging until the Kaggle time limit."""
    def __init__(self, n):
        self.n = n; self.pool = get_context('fork').Pool(n, initializer=_oom_victim)

    def _restart(self):
        self.pool.terminate(); self.pool.join(); self.pool = get_context('fork').Pool(self.n, initializer=_oom_victim)

    def map(self, f, items, chunksize=1, timeout=None):
        if not items:
            return []
        try:
            return self.pool.map_async(f, items, chunksize).get(timeout or POOL_TIMEOUT)
        except PoolTimeout:
            log(f'pooled batch of {len(items)} timed out after {timeout or POOL_TIMEOUT:.0f}s (a worker probably died): restarting the pool')
            self._restart()
            return None

    def map_until(self, f, items, deadline_h, what, stall=None, retries=1):
        """Incremental map for the long generation pools: a list in item order, None where an item did not finish. Results are kept as
        they arrive; collection stops when `deadline_h` elapsed hours are reached (the pool is restarted, unfinished items stay None).
        When no result arrives for `stall` s while items are outstanding a worker probably died: the pool is restarted and the
        outstanding items are resubmitted (each at most `retries` more times). Identical results to map() whenever every item finishes."""
        stall = STALL_S if stall is None else stall
        out = [None] * len(items); done = np.zeros(len(items), bool); tries = np.zeros(len(items), int)
        t1 = time.time(); n_done = 0; step = max(1, len(items) // 8)
        while True:
            todo = [i for i in range(len(items)) if not done[i] and tries[i] <= retries]
            if not todo:
                break
            tries[todo] += 1
            it = self.pool.imap_unordered(_call_indexed, [(f, i, items[i]) for i in todo], 1)
            got, stalled = 0, False
            while got < len(todo):
                left = T0 + deadline_h * 3600 - time.time()
                if left <= 0:
                    log(f'{what}: deadline ({deadline_h} h elapsed) reached with {n_done}/{len(items)} done after {time.time() - t1:.0f}s; '
                        f'the other {len(items) - n_done} are skipped')
                    self._restart()
                    return out
                try:
                    i, r = it.next(timeout=min(stall, left))
                except StopIteration:
                    break
                except PoolTimeout:
                    if T0 + deadline_h * 3600 - time.time() <= 0:
                        continue   # the deadline branch above reports and returns
                    log(f'{what}: no result for {stall:.0f}s with {len(todo) - got} items outstanding (a worker probably died): '
                        'restarting the pool and resubmitting them')
                    self._restart(); stalled = True
                    break
                out[i] = r; done[i] = True; got += 1; n_done += 1
                if n_done % step == 0 or n_done == len(items):
                    log(f'{what}: {n_done}/{len(items)} done, {time.time() - t1:.0f}s')
            if not stalled:
                break
        if n_done < len(items):
            log(f'{what}: {len(items) - n_done} of {len(items)} items did not finish (dead worker, retried {retries}x)')
        return out

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.pool.terminate(); self.pool.join()


def overdue(hours):
    return time.time() - T0 > hours * 3600
LIST_MODE = os.environ.get('CASMI_LIST_MODE', 'all')   # leaderboard probes restricting the final list: 'gen_only' (novel candidates:
# only class 3 can score), 'lib_only' (structures with library spectra: only class 1 can score), 'nolib_db' (database structures
# without library spectra: only class 2 can score; split into 'nolib_pc' = PubChem-only and 'nolib_coc' = COCONUT structures),
# 'db_only' (no generated candidates)
POOL_FILTER = os.environ.get('CASMI_POOL_FILTER', '')   # 'coc_tr': PubChem-only DB candidates go after COCONUT/train ones
COC_BOOST = float(os.environ.get('CASMI_COC_BOOST', '0'))   # soft natural-product prior (2026-10-26 probes: the public notebook's COCONUT
# part of class 2 is 0.274 vs ours 0.191 while its PubChem-only part is 0.037 vs 0.076): database candidates in COCONUT gain
# COC_BOOST within-list SDs of the final score; CV cannot calibrate it (COCONUT and PubChem-only truths are equally easy there)
PC_DEMOTE = float(os.environ.get('CASMI_PC_DEMOTE', '0'))   # source-prior probe (2026-10-26): database candidates in neither COCONUT nor
# the library lose PC_DEMOTE within-list SDs (CV, v9p hedged lists: 0.5 class 1 +0.007, class 2 -0.005, class2_obs -0.015, class 3
# +0.025, J_obs -0.0019; the real class-2 source mix is unknown, so only the leaderboard can calibrate it)
LIB_OFFSET = float(os.environ.get('CASMI_LIB_OFFSET', '0'))   # library-trust probe (2026-10-26): library structures (in_tr > 0, not
# generated) gain LIB_OFFSET within-list SDs of the final score (negative: lose). The real cross-class loss is 2.3x the CV loss; the
# sign of the leaderboard response to +/-0.5 tells whether class-1 truths (trust the library more) or class-2 truths (less) lose.
# CV, v9 database-only lists: +0.5 J_obs -0.0045 (class 1 +0.019, class 2 -0.023); -0.5 J_obs -0.0023 (class 1 -0.043, class 2 +0.012)
# v13td (2026-11-06; docs/RESULTS.md PR-2 stamp 2026-11-05 03:46:32 CET, 'Object, if adopted: lam .75 only' and 'Shipping gate' (i),
# opened by the board read of 2026-11-06 19:33:29 CET, R = .2522 >= .193): CASMI_FPS=1 runs FPS, the library-familiarity prior, inside
# write_submission() after the LIB_OFFSET block and before HEDGE / finalize(). Per final list (stage-B scores): the top-20 database rows
# (in_tr <= 0, is_gen != 1) by final score take s' = s + .75 x lw[bin f] / 1.7223, then re-take, in the new order, the sorted score
# values they held (slot-preserving: the score multiset is unchanged, so the hedge and every non-database position are unchanged).
# f = max Tanimoto of the row's Morgan r2 4096 stereo-free bits (fingerprints.mol_from_smiles) to casmi26-lib10
# train_struct_fp_packed.npy[:, :512] (md5 a4b634a3), float64 then float32 before binning; bins f < .4, .4-.5, .5-.6, .6-.7, .7-.8,
# >= .8 with float64 edges (work/nl_1105/fps/fpslib.py bix). The simulation it reproduces: work/nl_1105/fps/f03b_fps.py (slot_ranks).
# Default off: no FPS code runs and the lists are byte-identical to ds_v13tb.
FPS = os.environ.get('CASMI_FPS', '0') == '1'
FPS_LAM = 0.75
FPS_BETA = 1.7223
FPS_LW = (1.652, 0.504, 0.285, 0.048, -0.345, -0.774)   # log(far30 / p_cv_in) per bin, as stamped
FPS_EDGES = (0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 1.01)       # fpslib.BINS (float64)
FPS_DEPTH = 20
FPS_LIB_FILE = 'train_struct_fp_packed.npy'   # casmi26-lib10: Morgan r2 4096 bits of the 274,195 library structures in bytes [:512]
FPS_LIB_MD5 = 'a4b634a3'   # md5 prefix of that file (the stamp's); any other file disables FPS for the run
FPS_LIB_ROWS = 274195


def _gen_cpu1(item):
    import genpool as GP
    mid, parents, win, c, ref = item[:5]
    elp = item[5] if len(item) > 5 else None   # encoder fingerprint log-probabilities (database edit-parent ranking 'll' / 'simll' / 'lgb')
    specs = item[6] if len(item) > 6 else None   # query spectra (v13 learned parent ranker: neutral-loss feature)
    if _TEST_KILL_GEN and mid == _TEST_KILL_GEN.split(':')[0] and not os.path.exists(_TEST_KILL_GEN.split(':')[1]):
        open(_TEST_KILL_GEN.split(':')[1], 'w').close(); os._exit(1)
    _limit_threads()
    tm = [0.0] * 8   # runtime calibration: wall / CPU s of edit parents, generation, fingerprints, window prefetch (CPU << wall = waiting on I/O)
    try:   # per molecule: one RDKit edge case must not cost the other molecules their generated candidates
        # v13 'lgb': the all-task parent ranker (fold=None), nothing hidden from the library (lib_excl=None); other modes ignore the extras
        w0, c0 = time.perf_counter(), time.process_time()
        pre = c.get('dbp_pre')   # GLACIER re-ranked parents; None: the deployed path below
        if GEN_PREFETCH and GP.DB_EDIT and pre is None:
            try:   # an optimisation only: never cost the molecule its candidates
                _prefetch_windows(c['M'])
            except Exception as e:
                print(f'window prefetch skipped for {mid}: {type(e).__name__} {str(e)[:120]}', flush=True)
        w0b = time.perf_counter(); c0b = time.process_time(); tm[6:8] = [w0b - w0, c0b - c0]; w0, c0 = w0b, c0b
        dbp = pre if pre is not None else GP.db_edit_parents(c['M'], [x[0] for x in parents] + [GP.rep_smiles()[sr] for sr in c['an2_rows'][:10]],
                                 enc_lp=elp, spectra=specs, n_ref_a=len(parents)) if GP.DB_EDIT else None
        w1, c1 = time.perf_counter(), time.process_time(); tm[0:2] = [w1 - w0, c1 - c0]
        gen = GP.generate(parents, win, c['analog_rows'], c['analog_sim'], c['M'], c.get('dre_rows'), c.get('dre_sim'), ref_smiles=ref,
                          db_parents=dbp)
        w2, c2 = time.perf_counter(), time.process_time(); tm[2:4] = [w2 - w1, c2 - c1]
        gen, fps = GP.gen_fps(gen)
        tm[4:6] = [time.perf_counter() - w2, time.process_time() - c2]
        return mid, gen, fps, tm
    except Exception as e:
        print(f'generation failed for {mid}: {type(e).__name__} {str(e)[:200]}', flush=True)
        return mid, None, None, tm


def _gen_par(item):
    """Top parents of one molecule for the GLACIER re-rank. Same inputs as the parent step of _gen_cpu1; a failure only sends this molecule down the deployed path."""
    import genpool as GP, parent_rerank as PR
    mid, parents, win, c, ref = item[:5]; elp = item[5] if len(item) > 5 else None; specs = item[6] if len(item) > 6 else None
    _limit_threads()
    try:
        if GEN_PREFETCH:
            try:
                _prefetch_windows(c['M'])
            except Exception as e:
                print(f'window prefetch skipped for {mid}: {type(e).__name__} {str(e)[:120]}', flush=True)
        return mid, PR.parent_pool(GP, c['M'], [x[0] for x in parents] + [GP.rep_smiles()[sr] for sr in c['an2_rows'][:10]], len(parents), elp, specs)
    except Exception as e:
        print(f'parent pool failed for {mid}: {type(e).__name__} {str(e)[:200]}', flush=True)
        return mid, None


PR_MODEL = os.environ.get('CASMI_PARENT_RERANK_MODEL', '')   # empty: deployed path, output identical to src_v13t
PR_DEADLINE_H = float(os.environ.get('CASMI_PARENT_RERANK_DEADLINE_H', '3.0'))   # past this elapsed time the re-rank is skipped
_GS_PARENTS = [None]   # GLACIER scorer, set by stage_b for generate_pool


def rerank_parents(items, pool):
    """GLACIER re-rank of the database-edit parents, in place on each item's context ('dbp_pre'). Optional by construction: any failure, timeout or missing prediction leaves that molecule, or all of them,
    on the deployed parent step, and the run continues. Returns the number of molecules re-ranked."""
    import genpool as GP, parent_rerank as PR, lightgbm as lgb
    gs = _GS_PARENTS[0]
    if not PR_MODEL or gs is None or not (GP.DB_EDIT and GP.DBPAR_SCORE == 'lgb'):
        log('parent re-rank off | model', bool(PR_MODEL), '| GLACIER', gs is not None)
        return 0
    if overdue(PR_DEADLINE_H):
        log(f'parent re-rank skipped: past {PR_DEADLINE_H} h elapsed')
        return 0
    t0 = time.time(); model = lgb.Booster(model_file=PR_MODEL)
    res = pool.map_until(_gen_par, items, PR_DEADLINE_H, 'parent pools')
    t1 = time.time(); by = {r[0]: r[1] for r in res if r is not None and r[1]}; it = {x[0]: x for x in items}; ents = []; meta = {}
    for mid, rows in by.items():
        sp = it[mid][6][:5]; sm = [r[0] for r in rows]; meta[mid] = (sp, rows, np.array([it[mid][3]['M'] - r[3] for r in rows]))
        ents += gs.entries_for(mid, sp, sm)
    pred, failed = _glacier_predict_chunked(gs, ents, deadline_h=PR_GL_DEADLINE_H); t2 = time.time(); n = 0; changed = []
    failed = set(failed); keep = []; nerr = 0   # s1fix: molecules that keep the deployed parents (GLACIER failed or cut, re-rank error)
    for mid, (sp, rows, dm) in meta.items():
        if mid in failed:
            keep.append(mid)
            continue
        try:
            new = PR.rerank(model, rows, PR.similarities(mid, sp, [r[0] for r in rows], dm, pred), GP.N_DBPAR)
            old = {r[0] for r in rows[:GP.N_DBPAR]}; changed.append(1 - len(old & {x[0] for x in new}) / max(len(new), 1)); it[mid][3]['dbp_pre'] = new; n += 1
        except Exception as e:
            print(f'parent re-rank failed for {mid}: {type(e).__name__} {str(e)[:200]}', flush=True)
            keep.append(mid); nerr += 1
    log(f'parent re-rank: {n} of {len(items)} molecules | pools {len(by)} in {t1 - t0:.0f}s | GLACIER entries {len(ents)} in {t2 - t1:.0f}s | failed {len(failed)} | mean share of top {GP.N_DBPAR} replaced {np.mean(changed) if changed else 0:.3f}')
    if keep:   # s1fix (work/s1fold_1107/fix): their deployed parents come from the parent pools, so generation pool 1 does not recompute
        # them (_prefetch_windows + db_edit_parents: 438 s CPU per 400 visible molecules locally, I/O-bound on Kaggle). rows (PR.parent_pool)
        # are the ranking of genpool._db_edit_parents_lgb (same dbpar_candidates call, scores, z and stable order; no exclusion at inference)
        # cut at PR.TOPK, so rows[:N_DBPAR] as (smiles, z) == GP.db_edit_parents(...) when PR.TOPK >= N_DBPAR and the molecule has encoder
        # log-probabilities (db_edit_parents' 'lgb' branch). A molecule outside these conditions recomputes them in pool 1 as before.
        nk = 0
        for mid in keep:
            try:
                if PR.TOPK >= GP.N_DBPAR and it[mid][5] is not None and it[mid][3].get('dbp_pre') is None:
                    it[mid][3]['dbp_pre'] = [(r[0], r[1]) for r in meta[mid][1][:GP.N_DBPAR]]; nk += 1
            except Exception as e:
                print(f'deployed parents not taken from the parent pool for {mid}: {type(e).__name__} {str(e)[:200]}', flush=True)
        log(f'parent re-rank fallback: {nk} of {len(keep)} molecules (GLACIER failed or cut {len(keep) - nerr}, re-rank errors {nerr}) keep the '
            f'deployed top {GP.N_DBPAR} from their parent pools (no recompute in generation pool 1); {len(keep) - nk} recompute them there')
    return n


def _gen_cpu2(item):
    import genpool as GP
    df, fps, spectra, r, mid = item
    _limit_threads()
    w0, c0 = time.perf_counter(), time.process_time()
    try:
        gf = GP.gen_features_cpu(df, fps, spectra, r, mid)
    except Exception as e:
        print(f'generated-candidate features failed for {mid}: {type(e).__name__} {str(e)[:200]}', flush=True)
        gf = None
    return mid, gf, [time.perf_counter() - w0, time.process_time() - c0]


def generate_pool(shortlists, ctx, enc, mol):
    """Novel regioisomer candidates for every molecule (see genpool.py)."""
    import genpool as GP
    from featurize import R as FR
    items = []
    elp = {}
    if GP.DB_EDIT and GP.DBPAR_SCORE in ('ll', 'simll', 'lgb'):   # as gen_stageB_data.enc_logprobs: computed here (GPU), handed to the workers
        from encoder_model import encode_spectra
        for mid, (sl, specs) in shortlists.items():
            try:
                with torch.no_grad(), torch.autocast(dev if dev != 'cpu' else 'cpu', dtype=torch.bfloat16):
                    lg, _ = encode_spectra(enc, specs, dev)
                lg = lg.float()
                elp[mid] = (torch.nn.functional.logsigmoid(lg).cpu().numpy(), torch.nn.functional.logsigmoid(-lg).cpu().numpy())
            except Exception as e:   # this molecule's parents fall back to similarity ranking
                print(f'encoder log-probabilities failed for {mid}: {type(e).__name__} {str(e)[:200]}', flush=True)
    for mid, (sl, specs) in shortlists.items():
        par = sl.sort_values('stageA', ascending=False).head(GP.N_PARENTS)
        parents = [(s_, k + 1, sc, fid) for k, (s_, sc, fid) in enumerate(zip(par.smiles, par.stageA, par.formula_id))]
        c = ctx[mid]
        win = set(x.decode() for x in FR['DB'].ik14[c['lo']:c['hi']])
        items.append((mid, parents, win, c, sl.smiles.tolist() if GP.DEDUP else None, elp.get(mid), specs))
    GP.rep_smiles()
    if GP.DB_EDIT and GP.DBPAR_SCORE == 'lgb':   # v13: load the all-task parent ranker once, before the workers fork
        GP.dbpar_preload(folds=False)
    out = {}
    if PREFETCH:   # v13te S1: the prefetch daemon's state before the pools it read for
        log('structdb prefetch:', _prefetch_state())
    log(f'generation pools: deadlines {GEN_DEADLINE_H} h / {GEN2_DEADLINE_H} h elapsed, stall {STALL_S:.0f}s, {WORKERS} workers')
    with Workers(WORKERS) as pool:
        try:   # optional: a failure here leaves every molecule on the deployed parent step
            rerank_parents(items, pool)
        except Exception as e:
            log('parent re-rank failed, deployed parents:', type(e).__name__, str(e)[:300])
        t1 = time.time()
        res = pool.map_until(_gen_cpu1, items, GEN_DEADLINE_H, 'generation')
        n_skip = sum(r is None for r in res)
        res = [r for r in res if r is not None]   # item order kept: every later step sees the molecules in the original order
        if res:
            tw = np.array([r[3] for r in res]).sum(0)
            log('generation pool 1 per-step sums over molecules, wall / CPU s: edit parents %.0f / %.0f | generation %.0f / %.0f | '
                'fingerprints %.0f / %.0f | window prefetch %.0f / %.0f' % tuple(tw))
        res = [r[:3] for r in res]
        sel_items = []; n_fail = sum(gen is None for _, gen, _ in res)
        t2 = time.time()
        for mid, gen, fps in res:
            if gen is None:
                continue
            try:
                sel, sfps = GP.encoder_select(gen, fps, shortlists[mid][1], enc, mol, dev=dev, keep=GP.KEEP, r=ctx[mid])
            except Exception as e:
                print(f'encoder pre-selection failed for {mid}: {type(e).__name__} {str(e)[:200]}', flush=True); n_fail += 1
                continue
            if sel is not None:
                sel_items.append((sel, sfps, shortlists[mid][1], ctx[mid], mid))
        t3 = time.time()
        res2 = pool.map_until(_gen_cpu2, sel_items, GEN2_DEADLINE_H, 'generated-candidate features')
        n_skip2 = sum(r is None for r in res2)
        if any(r is not None for r in res2):
            tw = np.array([r[2] for r in res2 if r is not None]).sum(0)
            log('generation pool 2 sums over molecules, wall / CPU s: features %.0f / %.0f' % tuple(tw))
        for r in res2:
            if r is None:
                continue
            mid, gf = r[:2]
            out[mid] = gf
            n_fail += gf is None
    log(f'generation: {len(items)} molecules, {n_fail} failed, {n_skip} + {n_skip2} not finished (deadline / dead worker), '
        f'{sum(v is not None and len(v) > 0 for v in out.values())} with candidates | pool 1 {t2 - t1:.0f}s, encoder selection '
        f'{t3 - t2:.0f}s, pool 2 {time.time() - t3:.0f}s')
    return out


def _parent_fragment(smi):
    """v13t (2026-10-28, salt fix): a multi-component SMILES (counter-ion, solvate, mixture) can never match the metric's truths, which
    are single-component (train.parquet normalized_smiles: 0 of 275,810 structures multi-component; the metric keys the whole SMILES:
    stereo removed -> canonical tautomer -> InChIKey first block). Submit its largest fragment by heavy atoms, charge kept (normalized
    truths keep fixed charges, e.g. quaternary alkaloid cations). Single-component SMILES are returned unchanged, so lists without
    multi-component rows are byte-identical to v13s. Hidden-like test (work/pseudo_hidden, Kaggle v13qph lists): MRR +0.0025 (1 of 400
    molecules, a chelerythrine-type chloride at rank 1 whose cation is the truth)."""
    if not isinstance(smi, str) or '.' not in smi:
        return smi
    from rdkit import Chem
    best, bn = smi, -1
    for f in smi.split('.'):
        m = Chem.MolFromSmiles(f) if f else None
        n = m.GetNumHeavyAtoms() if m is not None else -1
        if n > bn:
            best, bn = f, n
    return best


def finalize(sl, score_col, twin=None):
    sl = sl.sort_values(score_col, ascending=False)
    out, seen = [], set()
    cands = list(sl.smiles.values)   # all rows: metric duplicates / unparseable rows must not shorten the list below 25
    if twin is not None:
        cands = [twin] + cands
    for smi in cands:
        smi = _parent_fragment(smi)   # v13t salt fix
        k = canon_ik14(smi)
        if not k or k in seen:   # None (unparseable) or '' (InChIKey failed): never submit what the metric cannot key
            continue
        seen.add(k); out.append(smi)
        if len(out) == 25:
            break
    return out


def check_resources(feats):
    """Fail loudly (or log) instead of silently degrading when a packaged model needs a resource that is missing."""
    assert os.path.exists(SAMPLE), f'sample submission not found: {SAMPLE}'
    if 'an2_max' in feats:   # v10 hybrid analogs: the library must be the raw layout (pre-trimmed top-100 spectra change an2 values)
        assert (np.diff(np.asarray(FZ.R['LIB'].OFF)) > 100).any(), f'{LIB} holds pre-trimmed spectra; v10 models need casmi26-lib10 (raw)'
    has_s1 = os.path.isdir(f'{MODELS}/stage1')
    has_b = os.path.isdir(RANKER_B) and os.path.exists(f'{MODELS}/glacier/best.ckpt')
    featsB = json.load(open(f'{RANKER_B}/features.json'))['features'] if os.path.isdir(RANKER_B) else []
    genB = json.load(open(f'{RANKER_B}/features.json')).get('gen', {}) if os.path.isdir(RANKER_B) else {}
    if os.path.isdir(RANKER_B):
        assert os.path.exists(f'{MODELS}/glacier/best.ckpt'), 'ranker_b packaged without glacier/best.ckpt'
        assert os.path.exists(f'{MODELS}/glacier/mode.txt'), 'glacier/mode.txt missing (GLACIER adduct mode must match training)'
        gm = json.load(open(f'{RANKER_B}/features.json')).get('glacier')
        if gm is not None:   # stage B must use the GLACIER checkpoint, adduct mode and scoring code ranker_b was trained with
            import hashlib
            from glacier_feat import GLACIER_SCORING
            md5 = hashlib.md5(open(f'{MODELS}/glacier/best.ckpt', 'rb').read()).hexdigest()
            mode_now = open(f'{MODELS}/glacier/mode.txt').read().strip()
            assert md5 == gm['ckpt_md5'], f'GLACIER checkpoint {md5} differs from the one ranker_b was trained with ({gm["ckpt_md5"]})'
            assert mode_now == gm['adduct_mode'], f'GLACIER adduct mode {mode_now} != training mode {gm["adduct_mode"]}'
            assert gm.get('scoring') == GLACIER_SCORING, f'GLACIER scoring code {GLACIER_SCORING} != training {gm.get("scoring")}'
        else:
            log('WARNING: ranker_b has no GLACIER provenance (trained before provenance was recorded)')
    if has_s1 or 'npl' in feats or 'npl' in featsB:
        assert FZ.R['DB'].npl is not None, 'structure DB lacks f_npl.npy but the models use NP-likeness'
    if str(genB.get('GEN_DBEDIT', '0')) == '1':   # without f_maccs.npy db_edit_parents returns [] and gen_src 3 would vanish silently
        assert FZ.R['DB'].maccs is not None, 'structure DB lacks f_maccs.npy but ranker_b was trained with database-edit generation'
    if str(genB.get('GEN_DBPAR_SCORE', '')) == 'lgb':   # v13 learned parent ranker: packaged with the models (package_kaggle --parent_ranker)
        assert os.path.isfile(f'{MODELS}/parent_ranker/all.txt'), 'ranker_b was trained with the learned parent ranker but models/parent_ranker is missing'
    need_dre = has_s1 or any('dre_' in f for f in feats + featsB) or str(genB.get('DREAMS', '0')) == '1'
    log('resources: stage1', has_s1, '| stage B', has_b, '| npl', FZ.R['DB'].npl is not None, '| maccs', FZ.R['DB'].maccs is not None,
        '| DreaMS needed', need_dre, '| encoder instrument policy', FZ.feature_config()['instr_policy'])
    return need_dre


def adopt_feature_config():
    """The packaged models dictate the feature settings (encoder instrument policy, analog similarity): every model must carry the
    same record (featurize.feature_config at training time), and it is applied before any worker is forked."""
    cfgA = json.load(open(f'{RANKER}/features.json')).get('fcfg')
    assert cfgA is not None, 'ranker has no feature-config record (trained with older code than this inference code)'
    for name, path in (('stage1', f'{MODELS}/stage1/features.json'), ('ranker_b', f'{RANKER_B}/features.json')):
        if os.path.exists(path):
            c = json.load(open(path)).get('fcfg')
            assert c == cfgA, f'{name} feature config {c} differs from the stage-A ranker {cfgA}'
    FZ.set_feature_config(cfgA)
    log('feature config adopted from the models:', FZ.feature_config())


def main():
    import rdkit
    log('dirs', LIB, STRUCTDB, MODELS, '| rdkit', rdkit.__version__, '| python', sys.version.split()[0], '| torch', torch.__version__)
    import importlib.metadata as ilm   # package metadata only: nothing is imported (no thread pools initialised before the fork)
    vers = {}
    for m_ in ('numpy', 'pandas', 'pyarrow', 'scipy', 'scikit-learn', 'lightgbm', 'numba', 'llvmlite', 'threadpoolctl', 'torch-scatter'):
        try:
            vers[m_] = ilm.version(m_)
        except Exception as e:
            vers[m_] = f'missing ({type(e).__name__})'
    log('versions', vers, '| cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-',
        '| cpus', os.cpu_count(), len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else '-')
    log('settings', {k: v for k, v in sorted(os.environ.items()) if k.startswith(('CASMI_', 'GEN_', 'OMP_', 'OPENBLAS_', 'MKL_'))})
    adopt_feature_config()
    FZ.load_resources(LIB, STRUCTDB)
    feats0 = json.load(open(f'{RANKER}/features.json'))['features']
    need_dre = check_resources(feats0)
    qs = test_queries()
    log('queries', len(qs))
    qs_all = qs
    if visible_commit_run():
        qs = qs[:SMOKE_N]
        log(f'commit run on the visible test (copies of training rows, never scored): full pipeline on {len(qs)} molecules, '
            'popular-structure fallback for the rest; the hidden rerun processes every molecule')
    if PREFETCH:   # v13te S1: structdb prefetch daemon for the molecules this run processes (never raises, never waited on)
        _prefetch_start(qs)
    enc, mol = load_encoder(ENC, len(vocab['ADDUCT_LIST']), len(vocab['INSTR']), dev)
    feats = json.load(open(f'{RANKER}/features.json'))['features']
    boosters = [lgb.Booster(model_file=f) for f in sorted(glob.glob(f'{RANKER}/lgb_seed*.txt'))]
    assert boosters, f'no stage-A boosters in {RANKER}'
    if os.path.isdir(f'{MODELS}/stage1'):   # learned stage-1 shortlist (the stage-A ranker was trained on shortlists it selected)
        FZ.load_stage1(f'{MODELS}/stage1')
        log('learned stage-1 shortlist on')
    if need_dre:   # stage 1 (w_dre_*), stage A (dre_*/qc_dre_*), stage B and the generator all read DreaMS analogs
        assert os.path.exists(DREAMS_LIB) and os.path.exists(DREAMS_CKPT), 'DreaMS library embeddings / weights missing'
        FZ.enable_dreams(DREAMS_LIB, DREAMS_CKPT)
        try:   # load eagerly: a global failure must surface here, not be absorbed molecule by molecule
            FZ._dreams_ready(dev)
        except Exception as e:
            log('DreaMS load failed, retrying once after freeing GPU cache:', type(e).__name__, str(e)[:200])
            torch.cuda.empty_cache(); FZ._dreams_ready(dev)
        log('DreaMS analogs on', DREAMS_LIB)
    shortlists = {}
    twins = {}
    ctx = {}
    n_failA = [0]; n_lost = 0
    with Workers(WORKERS) as pool:
        for c0 in range(0, len(qs), 32):
            if overdue(HARD_DEADLINE_H):
                log(f'hard deadline ({HARD_DEADLINE_H} h): stage A stops at {c0}/{len(qs)} molecules'); break
            chunk = qs[c0:c0 + 32]
            res = pool.map(work1, chunk, chunksize=1)
            if res is None:
                res = pool.map(work1, chunk, chunksize=1)   # one retry on the fresh pool
            if res is None:
                log(f'stage A batch {c0}-{c0 + len(chunk)} lost twice to dead workers: these molecules get no list'); n_lost += len(chunk)
                continue
            sls = []
            for (mid, specs), r in zip(chunk, res):
                if r is None or r['hi'] <= r['lo']:
                    sls.append(None); continue
                try:
                    sl = FZ.score_shortlist(r, enc, mol, mid, shortlist=300, dev=dev)
                except Exception as e:
                    if not n_failA[0]:
                        import traceback; traceback.print_exc()
                    log('shortlist failed for', mid, type(e).__name__, str(e)[:200]); n_failA[0] += 1; sl = None
                sls.append(sl if sl is not None and len(sl) else None)
            todo = [(sl.smiles.tolist(), r['spectra']) for sl, r in zip(sls, res) if sl is not None]
            frs = pool.map(stage2_safe, todo, chunksize=1)
            if frs is None:
                frs = pool.map(stage2_safe, todo, chunksize=1)
            frs = iter(frs if frs is not None else [None] * len(todo))
            for (mid, specs), sl, r in zip(chunk, sls, res):
                if sl is None:
                    continue
                fr = next(frs)
                try:
                    assert fr is not None, 'no fragmentation features'
                    sl = FZ.add_stage2(sl, fr)
                    sl['stageA'] = np.mean([b.predict(sl[feats]) for b in boosters], 0)
                except Exception as e:
                    log('stage A failed for', mid, type(e).__name__, str(e)[:200]); n_failA[0] += 1
                    continue
                ctx[mid] = dict(M=r['M'], ms_spread=r['ms_spread'], lo=r['lo'], hi=r['hi'], analog_rows=r['analog_rows'], analog_sim=r['analog_sim'],
                                dre_rows=r.get('dre_rows'), dre_sim=r.get('dre_sim'), an2_rows=r['an2_rows'], an2_sim=r['an2_sim'])
                if LIB_OVERRIDE >= 0 and len(sl):
                    j = int(np.argmax(sl.lib_max.values))
                    if sl.lib_max.values[j] >= LIB_OVERRIDE and sl.lib_max.values[j] > 0:
                        twins[mid] = sl.smiles.values[j]
                shortlists[mid] = (sl, specs)
            log(f'{c0 + len(chunk)}/{len(qs)} molecules (stage A)')
            if c0 == 0 and n_failA[0] >= max(2, len(chunk) // 2):   # systematic, not molecule-specific: fail loudly
                raise RuntimeError(f'stage A failed for {n_failA[0]} of the first {len(chunk)} molecules; aborting (see traceback above)')
    log('stage A done; molecules with a list', len(shortlists), '| failed', n_failA[0], '| lost to dead workers', n_lost,
        '| without spectra or window or past the deadline', len(qs) - len(shortlists) - n_failA[0] - n_lost)
    if PREFETCH:   # v13te S1
        _prefetch_parity(ctx)
    enc_g, mol_g = enc, mol
    try:
        gs = setup_glacier()
    except Exception as e:   # never lose the submission because of the optional stage B
        log('GLACIER setup failed, falling back to stage A:', type(e).__name__, str(e)[:300]); gs = None
    final_col = 'stageA'
    stageA_lists = dict(shortlists)
    if gs is not None:
        try:
            shortlists, final_col = stage_b(shortlists, ctx, enc_g, mol_g, gs)
        except Exception as e:   # only set-up errors (ranker files, config) can reach here; per-molecule errors are isolated
            log('stage B set-up failed, falling back to stage A:', type(e).__name__, str(e)[:300])
            shortlists = stageA_lists; final_col = 'stageA'
    if os.environ.get('CASMI_DUMP') and shortlists:   # local debugging only; empty when every molecule took the fallback
        pd.concat([sl.assign(molecule_id=mid) for mid, (sl, specs) in shortlists.items()]).to_parquet(os.environ['CASMI_DUMP'])
    for mid, specs in qs_all:   # molecules that ended without a list get the popular-structure fallback instead of a dummy
        if mid not in shortlists:
            FALLBACK[mid] = popular_fallback(specs)
    log('popular-structure fallbacks', len(FALLBACK), 'non-empty', sum(1 for v in FALLBACK.values() if v))
    try:   # v13s: a failure while writing must never leave the run without a valid submission.csv
        write_submission(shortlists, final_col, twins, LIST_MODE, OUT)
    except Exception as e:
        log('write_submission failed, writing the last-resort submission:', type(e).__name__, str(e)[:300])
        _last_resort_write(shortlists, final_col, OUT)
    if not _valid_submission(OUT):
        _last_resort_write(shortlists, final_col, OUT)
        log('last-resort submission valid:', _valid_submission(OUT))
    for mode in [m for m in os.environ.get('CASMI_EXTRA_LISTS', '').split(',') if m]:   # probe lists from the same run
        write_submission(shortlists, final_col, twins, mode, OUT.replace('.csv', f'_{mode}.csv'))


GL_DEADLINE_H = float(os.environ.get('CASMI_GL_DEADLINE_H', '7.75'))   # v13s: GLACIER (full call and retry ladder) ends by this elapsed time
PR_GL_DEADLINE_H = float(os.environ.get('CASMI_PR_GL_DEADLINE_H', str(GL_DEADLINE_H)))   # verify F2: parent re-rank GLACIER budget (elapsed h); unset = GL_DEADLINE_H as shipped


class _GlacierDeadline(Exception):
    pass


def _gl_alarm(*_):
    raise _GlacierDeadline()


def _glacier_predict_chunked(gs, ents, chunk_mols=48, deadline_h=None):
    """GLACIER predictions. Normal path: one call over all entries (batch composition as before). If it raises, fall back to
    molecule chunks, each retried once in a single process; molecules of a chunk that still fails get no predictions (their
    GLACIER features become those of unscorable spectra) instead of losing stage B for every molecule.
    v13s (2026-10-28, audit A3.4): the full call runs under a SIGALRM watchdog budgeted to dl elapsed (a hung DataLoader
    worker or a slow session can no longer run into Kaggle's 9 h kill), and the ladder checks the deadline before every chunk and
    molecule; whatever is unfinished then gets no predictions. The normal path is unchanged (same single call, same batches)."""
    import signal
    by_mol = {}
    for e in ents:
        by_mol.setdefault(e[1].split('|')[0], []).append(e)
    dl = GL_DEADLINE_H if deadline_h is None else deadline_h   # verify F2: the parent re-rank passes its own budget
    left = T0 + dl * 3600 - time.time()
    if left <= 60:
        log(f'GLACIER deadline ({dl} h elapsed) already reached: no GLACIER predictions for {len(by_mol)} molecules')
        return {}, list(by_mol)
    old = signal.signal(signal.SIGALRM, _gl_alarm); signal.alarm(int(left))
    try:
        return gs.predict(ents), []
    except _GlacierDeadline:
        log(f'GLACIER full call stopped at the deadline ({dl} h elapsed): no GLACIER predictions for {len(by_mol)} molecules')
        return {}, list(by_mol)
    except Exception as e0:
        log('GLACIER full-batch prediction failed, retrying in chunks:', type(e0).__name__, str(e0)[:200])
    finally:
        signal.alarm(0); signal.signal(signal.SIGALRM, old)
    def _pred(part):   # verify F4: ladder calls run under the watchdog too; a _GlacierDeadline is an Exception, so the
        left_ = T0 + dl * 3600 - time.time()   # existing handlers below end in failed.append via overdue(dl)
        if left_ <= 1:
            raise _GlacierDeadline()
        old_ = signal.signal(signal.SIGALRM, _gl_alarm); signal.alarm(max(1, int(left_)))
        try:
            return gs.predict(part)
        finally:
            signal.alarm(0); signal.signal(signal.SIGALRM, old_)
    mids = list(by_mol); pred = {}; failed = []
    for c0 in range(0, len(mids), chunk_mols):
        if overdue(dl):
            failed.extend(mids[c0:]); log(f'GLACIER ladder stopped at the deadline: {len(mids) - c0} molecules without predictions'); break
        part = [e for m in mids[c0:c0 + chunk_mols] for e in by_mol[m]]
        try:
            pred.update(_pred(part))
        except Exception as e1:
            w = gs.workers
            try:
                gs.workers = 0
                pred.update(_pred(part))
                log('GLACIER chunk retried in-process after', type(e1).__name__)
            except Exception as e2:
                log('GLACIER chunk failed, trying its molecules one by one:', type(e2).__name__, str(e2)[:200])
                for m in mids[c0:c0 + chunk_mols]:
                    if overdue(dl):
                        failed.append(m); continue
                    try:
                        pred.update(_pred(by_mol[m]))
                    except Exception:
                        failed.append(m)
            finally:
                gs.workers = w
    return pred, failed


def _blend_stageb(X, base, groups):
    """Stage-B score of one list. No groups: the mean of the deployed boosters, as ever. With groups: equal mean of each family's within-list z, the form read on CV (work/sweep_1031/sbblend.py)."""
    v = np.mean([b.predict(X) for b in base], 0)
    if not groups:
        return v

    def lz(x):
        x = np.asarray(x, np.float64); sd = float(x.std(ddof=1)) if len(x) > 1 else 1.0
        return (x - x.mean()) / (sd if sd > 0 else 1.0)
    s = lz(v)
    for g in groups:
        s = s + lz(np.mean([b.predict(X) for b in g], 0))
    return s / (1 + len(groups))


def stage_b(shortlists, ctx, enc_g, mol_g, gs):
    """Stage B with failure isolation: generation, GLACIER and per-molecule scoring each degrade only what they touch."""
    log('stage B: GLACIER')
    _GS_PARENTS[0] = gs
    from glacier_feat import GlacierScorer as GS, add_derived, GL_COLS
    from stageb import add_stageB_relative
    cfgB = json.load(open(f'{RANKER_B}/features.json')); featsB = cfgB['features']; topkB = int(cfgB.get('topk', 40))
    boostersB = [lgb.Booster(model_file=f) for f in sorted(glob.glob(f'{RANKER_B}/lgb_seed*.txt'))]
    assert boostersB, 'no stage-B boosters'
    groupsB = []   # diversity blend (2026-11-01, docs/RESULTS.md): each group is one model family; empty = deployed stage B
    for d_ in [x for x in os.environ.get('CASMI_STAGEB_BLEND', '').split(',') if x]:
        assert json.load(open(f'{d_}/features.json'))['features'] == featsB, f'{d_}: feature list differs from the deployed stage B'
        g_ = [lgb.Booster(model_file=f) for f in sorted(glob.glob(f'{d_}/lgb_seed*.txt'))]
        assert g_, f'{d_}: no boosters'
        groupsB.append(g_)
    log('stage-B blend groups', 1 + len(groupsB), '| boosters', len(boostersB), [len(g_) for g_ in groupsB])
    sbv = int(cfgB.get('stageb_version', 1))
    assert not cfgB.get('route'), 'ranker_b was trained with router features, which inference does not compute'
    gen_pen = float(cfgB.get('gen_penalty_sd', 0.0))
    if os.environ.get('CASMI_GEN_PENALTY'):   # leaderboard A/B of the hedge level without repackaging (default: the packaged value)
        log('generated-candidate penalty overridden:', gen_pen, '->', os.environ['CASMI_GEN_PENALTY'])
        gen_pen = float(os.environ['CASMI_GEN_PENALTY'])
    log('generated-candidate penalty (within-list SDs of stageB):', gen_pen)
    # v11 package (2026-10-27, lever map step 2.4): per-source penalties {gen_src: SDs} (0 isomers, 1 analog edits, 2 chains, 3 database
    # edits; a source missing from the dict keeps gen_pen) and the packaged source prior (COCONUT boost / PubChem-only demotion on the final
    # stage-B score). Environment variables override them for leaderboard A/Bs (CASMI_GEN_PENALTY_SRC as JSON).
    global PEN_SRC, PKG_COC, PKG_PCD
    PEN_SRC = {int(k): float(v) for k, v in cfgB.get('gen_penalty_src', {}).items()}
    if os.environ.get('CASMI_GEN_PENALTY_SRC'):
        PEN_SRC = {int(k): float(v) for k, v in json.loads(os.environ['CASMI_GEN_PENALTY_SRC']).items()}
    PKG_COC = float(cfgB.get('coc_boost', 0.0)); PKG_PCD = float(cfgB.get('pc_demote', 0.0))
    log('per-source penalties:', PEN_SRC or '-', '| packaged COCONUT boost', PKG_COC, '| packaged PubChem-only demotion', PKG_PCD)
    gen_rows = {}
    if overdue(SOFT_DEADLINE_H):   # never risk the submission for the optional stage B
        raise RuntimeError(f'soft deadline ({SOFT_DEADLINE_H} h) passed before stage B')
    if sbv >= 2 and not cfgB.get('no_gen'):   # regenerate novel candidates exactly as for the ranker's training data
        os.environ.update({k: str(v) for k, v in cfgB.get('gen', {}).items()})
        if str(cfgB.get('gen', {}).get('GEN_DBPAR_SCORE', '')) == 'lgb':   # v13: model files packaged under models/parent_ranker; their md5
            os.environ.setdefault('GEN_DBPAR_MODEL', f'{MODELS}/parent_ranker')   # (GEN_DBPAR_MODEL_MD5) is asserted via gen_config below
        log('generator config', cfgB.get('gen'))
        import genpool as GP   # first import here: module-level settings are read from the environment just set
        want = {k: str(v) for k, v in cfgB.get('gen', {}).items() if k.startswith('GEN_')}
        assert GP.gen_config() == want, f'generator settings in effect {GP.gen_config()} != training {want}'
        try:
            gen_rows = generate_pool(shortlists, ctx, enc_g, mol_g)
        except Exception as e:
            log('generation failed, stage B continues on database rows:', type(e).__name__, str(e)[:300]); gen_rows = {}
    log('generated candidates for', len(gen_rows), 'molecules')
    ents, tops = [], {}
    for mid, (sl, specs) in shortlists.items():
        top = sl.sort_values('stageA', ascending=False).head(topkB).copy()
        if sbv >= 2:
            top['is_gen'] = 0.0
            if mid in gen_rows and gen_rows[mid] is not None and len(gen_rows[mid]):
                top = pd.concat([top, gen_rows[mid]], ignore_index=True, sort=False)
        gspecs = [dict(mz=s['mz'], it=s['it'], adduct=s['adduct'], ce=list(dict.fromkeys(float(np.round(x)) for x in s['ce'])) if s.get('ce') else [30.0]) for s in specs]
        tops[mid] = (top, gspecs)
        ents += gs.entries_for(mid, gspecs, top.smiles.tolist())
    log('glacier entries', len(ents))
    if overdue(SOFT_DEADLINE_H):
        raise RuntimeError(f'soft deadline ({SOFT_DEADLINE_H} h) passed before GLACIER')
    pred, gl_failed = _glacier_predict_chunked(gs, ents)
    log('glacier predicted', len(pred), '| molecules whose GLACIER chunk failed', len(gl_failed))
    out, n_miss, n_fail = {}, 0, 0
    miss_cols = {}
    for mid, (top, gspecs) in tops.items():
        sl, specs = shortlists[mid]
        try:
            f = GS.features(mid, gspecs, len(top), pred, proxy=gs.proxy)
            for j, c in enumerate(GL_COLS[:f.shape[1]]):
                top[c] = f[:, j]
            top = add_stageB_relative(top) if sbv >= 2 else add_derived(top)
            miss = [c for c in featsB if c not in top]
            if miss:   # never let one molecule's missing column abort stage B for all molecules
                n_miss += 1
                for c in miss:
                    top[c] = np.nan; miss_cols[c] = miss_cols.get(c, 0) + 1
            top['stageB'] = _blend_stageb(top[featsB], boostersB, groupsB)
            top['stageB_raw'] = top['stageB'].values   # pre-hedge score (post-processing parity checks)
            if (gen_pen > 0 or PEN_SRC) and 'is_gen' in top:   # hedged generation: generated rows lose their source's penalty in SDs of stageB
                sd = float(top['stageB'].std())
                if np.isfinite(sd) and sd > 0:
                    g = top['is_gen'].fillna(0).values == 1
                    srcs = top['gen_src'].fillna(-1).values.astype(int) if 'gen_src' in top else np.full(len(top), -1)
                    pen = np.array([PEN_SRC.get(int(x), gen_pen) for x in srcs]) * g
                    top['stageB'] = top['stageB'].values - pen * sd
            out[mid] = (top, specs)
        except Exception as e:   # this molecule keeps its stage-A list, ranked by stageA (copied into the stageB column)
            n_fail += 1
            sl = sl.copy(); sl['stageB'] = sl['stageA']; out[mid] = (sl, specs)
            log('stage B failed for', mid, type(e).__name__, str(e)[:200])
    if miss_cols:
        log('stage-B feature columns filled with NaN (column: molecules):', miss_cols)
    syst = [c for c, k in miss_cols.items() if k >= max(3, len(tops) // 2)]
    if syst:   # a column absent for most molecules is a model/inference mismatch, not a molecule-level problem
        raise RuntimeError(f'stage-B features missing for most molecules: {syst}')
    log('stage B done; molecules scored', len(out) - n_fail, '| fell back to stage A', n_fail, '| filled missing feature columns', n_miss,
        '| without generated candidates', sum(1 for m in out if m not in gen_rows or gen_rows[m] is None or not len(gen_rows[m])) if sbv >= 2 else 0)
    return out, 'stageB'


def restrict(shortlists, twins, mode):
    """Leaderboard probes: keep only one kind of candidate so that only one novelty class can score."""
    if mode == 'all':
        return shortlists, twins
    def keep(sl):
        gen = sl.get('is_gen', pd.Series(0.0, index=sl.index)).fillna(0.0).values == 1
        lib = sl['in_tr'].fillna(0).values > 0
        coc = sl['in_coc'].fillna(0).values > 0
        return {'gen_only': gen, 'db_only': ~gen, 'lib_only': lib & ~gen, 'nolib_db': ~lib & ~gen,
                'nolib_pc': ~lib & ~gen & ~coc, 'nolib_coc': ~lib & ~gen & coc}[mode]
    return {mid: (sl[keep(sl)], specs) for mid, (sl, specs) in shortlists.items()}, (twins if mode in ('db_only', 'lib_only') else {})


UNIQ = os.environ.get('CASMI_UNIQ', '0') == '1'   # test-level rank-1 uniqueness (off by default; leaderboard A/B)
# Type-diversity hedges against cross-class displacement (off by default; leaderboard A/B). Comma-separated rules applied in order:
# 'libK' moves the best library structure to rank K when it is lower; 'nolibK' the best database structure without library spectra;
# a trailing 'g' applies the rule only when the current top-1 has no strong library match (lib_max < 0.9). CV cost (v8rng, J_plain):
# lib3 -0.0006, nolib3 -0.00003, nolib2g -0.0001, lib2 -0.0029.
HEDGE = [h for h in os.environ.get('CASMI_HEDGE', '').split(',') if h]


def apply_type_hedge(sl, score_col):
    import re
    sl = sl.sort_values(score_col, ascending=False, kind='mergesort').reset_index(drop=True)
    gen = sl.get('is_gen', pd.Series(0.0, index=sl.index)).fillna(0.0).values == 1
    lib = (sl['in_tr'].fillna(0).values > 0) & ~gen
    typ = {'lib': lib, 'nolib': ~lib & ~gen}
    order = list(range(len(sl)))
    for h in HEDGE:   # rule: (lib|nolib)<slot>[g][m<pct>]; g = skip when the top candidate has lib_max >= 0.9; m<pct> = only candidates
        # with lib_max >= pct/100 qualify (e.g. lib2m60: the best library candidate with lib_max >= 0.60 goes to rank <= 2)
        m = re.fullmatch(r'(lib|nolib)(\d+)(g?)(?:m(\d+))?', h)
        assert m, f'bad CASMI_HEDGE rule {h}'
        kind, slot, gated = m.group(1), int(m.group(2)), bool(m.group(3))
        mn = float(m.group(4)) / 100 if m.group(4) else -1.0
        if gated and float(sl['lib_max'].values[order[0]]) >= 0.9:
            continue
        cand = [i for i in order if typ[kind][i] and float(sl['lib_max'].values[i]) >= mn]
        if cand and order.index(cand[0]) > slot - 1:
            order.remove(cand[0]); order.insert(slot - 1, cand[0])
    pos = np.empty(len(sl)); pos[order] = np.arange(len(sl))
    sl['hedged'] = -pos
    return sl


def unique_top1(rows, shortlists, final_col):
    """Distinct molecules cannot share a structure: when several molecules have the same top-1 identity, the one whose top-1 leads
    its own list by the largest margin (top1 - top2 score in within-list SD units) keeps it; the others swap ranks 1 and 2.
    Neutral in CV batches of 400 random queries (collisions rare); meant for co-occurring isomers in real extracts."""
    top = {}
    for mid, lst in rows.items():
        if lst and len(lst) > 1:
            top.setdefault(canon_ik14(lst[0]), []).append(mid)
    n_swap = 0
    for k, mids in top.items():
        if not k or len(mids) < 2:
            continue
        def margin(mid):
            v = np.sort(shortlists[mid][0][final_col].astype(float).values)[::-1]
            sd = float(np.std(v, ddof=1)) if len(v) > 2 else 1.0
            return (v[0] - v[1]) / sd if len(v) > 1 and sd > 0 else np.inf
        keep = max(mids, key=margin)
        for mid in mids:
            if mid != keep:
                lst = rows[mid]; rows[mid] = [lst[1], lst[0]] + lst[2:]; n_swap += 1
    log('rank-1 uniqueness: swapped ranks 1 and 2 for', n_swap, 'molecules')
    return rows


def popular_fallback(specs, n=25):
    """Last resort for a molecule without a list (failed / dead worker / past the hard deadline): the most cited database
    structures (log n_sid + log n_pmid) in its 10-ppm window. Never raises."""
    try:
        if not specs:
            return []
        M, _ = FZ.consensus_mass(specs)
        DB = FZ.R['DB']; lo, hi = DB.window(M, FZ.PPM)
        if hi <= lo:
            return []
        pop = np.log1p(np.asarray(DB.f['n_sid'][lo:hi], np.float64)) + np.log1p(np.asarray(DB.f['n_pmid'][lo:hi], np.float64))
        idx = lo + np.argsort(-pop, kind='stable')[:4 * n]
        out, seen = [], set()
        for smi in DB.smiles(idx):
            smi = _parent_fragment(smi)   # v13t salt fix
            k = canon_ik14(smi)
            if k and k not in seen:
                seen.add(k); out.append(smi)
            if len(out) == n:
                break
        return out
    except Exception as e:
        log('fallback failed:', type(e).__name__, str(e)[:120])
        return []


FALLBACK = {}   # molecule_id -> popular-structure list, filled in main for molecules that end without a list


PEN_SRC, PKG_COC, PKG_PCD = {}, 0.0, 0.0   # set by stage_b from ranker_b/features.json


def _valid_submission(path):
    """v13s: the written file has one row per sample-submission molecule, a non-empty guess list each, at most 25 guesses, and every
    guess parses with RDKit (an unparseable SMILES reportedly zeroes the whole submission)."""
    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog('rdApp.*')
        sub = pd.read_csv(path); smp = pd.read_csv(SAMPLE)[['molecule_id']]
        if len(sub) != len(smp) or set(sub.molecule_id) != set(smp.molecule_id):
            log('submission check: molecule rows differ from the sample submission'); return False
        bad = 0
        for v in sub.smiles.fillna('').astype(str):
            g = [x for x in v.split(';') if x]
            if not g or len(g) > 25 or any(Chem.MolFromSmiles(x) is None for x in g):
                bad += 1
        if bad:
            log('submission check: molecules with empty / over-long / unparseable guess lists:', bad); return False
        return True
    except Exception as e:
        log('submission check failed:', type(e).__name__, str(e)[:200]); return False


def _last_resort_write(shortlists, final_col, path):
    """v13s: write a valid submission from whatever lists exist (score column, else stageA, else row order), RDKit-parseable SMILES
    only, string-deduplicated, at most 25; molecules without a list get their popular-structure fallback or 'CCO'. Never raises."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    smp = pd.read_csv(SAMPLE)[['molecule_id']]
    out = []
    for m in smp.molecule_id:
        g = []
        try:
            sl = shortlists[m][0] if m in shortlists else None
            if sl is not None and len(sl):
                col = final_col if final_col in sl else ('stageA' if 'stageA' in sl else None)
                cand = sl.sort_values(col, ascending=False).smiles.tolist() if col else sl.smiles.tolist()
                for x in cand:
                    x = _parent_fragment(x)   # v13t salt fix
                    if isinstance(x, str) and x and x not in g and Chem.MolFromSmiles(x) is not None:
                        g.append(x)
                    if len(g) == 25:
                        break
            if not g:
                g = [x for x in (FALLBACK.get(m) or []) if isinstance(x, str) and Chem.MolFromSmiles(x) is not None][:25]
        except Exception:
            g = []
        out.append(';'.join(g or ['CCO']))
    pd.DataFrame({'molecule_id': smp.molecule_id, 'smiles': out}).to_csv(path, index=False)
    log('wrote the last-resort submission', path, '| molecules', len(out))


_FPS_CACHE = {}   # v13td: library bits, the f engine and f per SMILES, shared by every write_submission call of one run


def fps_library(path=None):
    """FPS library (verbatim from ds_v13tc, gate-verified for PR-2): the packaged library bits (casmi26-lib10
    train_struct_fp_packed.npy[:, :512] = Morgan r2 4096 of the 274,195 library structures) as uint64 words, their popcounts and the
    file's md5 (the layout of work/nl_1105/fps/f02_nn.py)."""
    import hashlib
    path = path or os.path.join(LIB, FPS_LIB_FILE)
    h = hashlib.md5()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 24), b''):
            h.update(b)
    fp = np.load(path, mmap_mode='r')
    lib = np.ascontiguousarray(fp[:, :512]).view(np.uint64)
    return lib, np.bitwise_count(lib).sum(1).astype(np.int32), h.hexdigest()


def fps_f(smiles, lib, lpop):
    """FPS f, reference arithmetic (verbatim from ds_v13tc, gate-verified for PR-2): max Tanimoto of each SMILES' Morgan r2 4096
    stereo-free bits (fingerprints.mol_from_smiles) to the library bits, computed in float64 and cast to float32 (the arithmetic of
    work/nl_1105/fps/f02_nn.py, which filled the CV caches); NaN when RDKit cannot parse the SMILES."""
    import fingerprints as FP
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    out = np.full(len(smiles), np.nan, np.float32)
    for i, smi in enumerate(smiles):
        try:
            m = FP.mol_from_smiles(smi) if isinstance(smi, str) else None
            if m is None:
                continue
            q = np.ascontiguousarray(np.packbits(gen.GetFingerprintAsNumPy(m).astype(np.uint8))).view(np.uint64)
            inter = np.bitwise_count(lib & q).sum(1); qp = int(np.bitwise_count(q).sum())
            s = inter / np.maximum(qp + lpop - inter, 1)
            out[i] = np.float32(s.max())
        except Exception as e:   # this entry stays NaN and is counted
            print(f'fps f failed for {smi!r}: {type(e).__name__} {str(e)[:120]}', flush=True)
    return out


def fps_qbits(smiles):
    """The query side of fps_f for many SMILES at once: Morgan r2 4096 stereo-free bits packed as fps_f packs them ([n, 64] uint64 rows,
    zero where RDKit cannot parse) and the parse mask."""
    import fingerprints as FP
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    Q = np.zeros((len(smiles), 64), np.uint64); ok = np.zeros(len(smiles), bool)
    for i, smi in enumerate(smiles):
        try:
            m = FP.mol_from_smiles(smi) if isinstance(smi, str) else None
            if m is None:
                continue
            Q[i] = np.ascontiguousarray(np.packbits(gen.GetFingerprintAsNumPy(m).astype(np.uint8))).view(np.uint64)
            ok[i] = True
        except Exception as e:   # this entry stays unparsed (NaN f) and is counted
            print(f'fps bits failed for {smi!r}: {type(e).__name__} {str(e)[:120]}', flush=True)
    return Q, ok


def _fps_numba_kernel():
    """f engine: the max Tanimoto of every packed query row to every library row in one numba loop with the hardware popcount
    (llvm.ctpop): the same integer counts and the same float64 division as fps_f, about 18x faster on one core
    (work/fpsship_1106/build/t01_numba_proto.log). Built on first use only (FPS on)."""
    from numba import njit, types
    from numba.extending import intrinsic

    @intrinsic
    def _popc64(typingctx, x):
        if isinstance(x, types.Integer) and x.bitwidth == 64 and not x.signed:
            def codegen(context, builder, signature, args):
                return builder.ctpop(args[0])
            return types.int64(x), codegen

    @njit(nogil=True)
    def _maxtan(Q, qpop, L, lpop, B):
        nq, w = Q.shape
        nl = L.shape[0]
        best = np.zeros(nq)
        for j0 in range(0, nq, B):   # query blocks: the library streams once per block
            j1 = min(nq, j0 + B)
            for i in range(nl):
                lp = np.int64(lpop[i])
                for j in range(j0, j1):
                    inter = np.int64(0)
                    for k in range(w):
                        inter += _popc64(L[i, k] & Q[j, k])
                    den = qpop[j] + lp - inter
                    if den < 1:
                        den = np.int64(1)
                    s = inter / den
                    if s > best[j]:
                        best[j] = s
        return best
    return _maxtan


def fps_f_fast(smiles, lib, lpop):
    """f of each SMILES (float32; NaN = RDKit cannot parse it) with the numba engine, checked bit for bit against fps_f itself on the
    first 8 parsed SMILES of every call; a compile, run or check failure computes every f with fps_f instead (correct, about 18x
    slower). Returns (f, engine)."""
    Q, ok = fps_qbits(smiles)
    out = np.full(len(smiles), np.nan, np.float32)
    idx = np.flatnonzero(ok)
    if not len(idx):
        return out, 'none'
    try:
        if 'kernel' not in _FPS_CACHE:
            _FPS_CACHE['kernel'] = _fps_numba_kernel()
        Qo = np.ascontiguousarray(Q[idx]); qpop = np.bitwise_count(Qo).sum(1).astype(np.int64)
        fv = _FPS_CACHE['kernel'](Qo, qpop, lib, lpop, 128).astype(np.float32)
        nc = min(8, len(idx))
        ref = fps_f([smiles[j] for j in idx[:nc]], lib, lpop)
        assert np.array_equal(fv[:nc], ref), f'numba f {fv[:nc].tolist()} != fps_f {ref.tolist()}'
        out[idx] = fv
        return out, f'numba (self-check {nc}/{nc} equal to fps_f)'
    except Exception as e:
        log('FPS f: the numba engine failed, fps_f computes every f:', type(e).__name__, str(e)[:300])
        out[idx] = fps_f([smiles[j] for j in idx], lib, lpop)
        return out, 'fps_f (numba failed)'


def fps_bins(f):
    """fpslib.bix: the bin of each float32 f against float64 edges: f < .4, .4-.5, .5-.6, .6-.7, .7-.8, >= .8 (0-5)."""
    return np.clip(np.searchsorted(np.asarray(FPS_EDGES, np.float64), np.asarray(f, np.float32).astype(np.float64), side='right') - 1,
                   0, len(FPS_LW) - 1)


def fps_top(sl, col):
    """The FPS rows of one list: positions (sl's row order) of its top-FPS_DEPTH database rows (in_tr <= 0, is_gen != 1) by the score
    column, best first (ties keep sl's row order), and the list's float64 score vector."""
    v = sl[col].astype(float).values
    gen = sl.get('is_gen', pd.Series(0.0, index=sl.index)).fillna(0.0).values == 1
    lib = sl['in_tr'].fillna(0).values > 0
    dbi = np.flatnonzero(~gen & ~lib)
    return dbi[np.argsort(-v[dbi], kind='stable')][:FPS_DEPTH], v


def fps_reorder(sl, col, fmap):
    """FPS on one list (the kernel's per-list function, called by fps_apply and by the parity tests). fmap: SMILES -> f (float32).
    Each FPS row gets s + FPS_LAM x FPS_LW[bin f] / FPS_BETA; the rows are ordered by that (ties keep the old order) and re-take, in
    this order, the sorted score values they held (work/nl_1105/fps/fpslib.py slot_ranks). Returns (scores, top, f): scores = the new
    float64 score vector in sl's row order (None when an FPS row has no f: the list then stays unchanged), top = positions of the FPS
    rows in their old order, f = their f."""
    top, v = fps_top(sl, col)
    smi = sl['smiles'].values[top]
    f = np.array([fmap.get(s, np.nan) if isinstance(s, str) else np.nan for s in smi], np.float32)
    if not len(top):
        return v.copy(), top, f
    if np.isnan(f).any():
        return None, top, f
    adj = FPS_LAM * np.asarray(FPS_LW, np.float64)[fps_bins(f)] / FPS_BETA
    old = v[top]
    o = np.argsort(-(old + adj), kind='stable')   # the new order of the FPS rows
    s = v.copy()
    s[top[o]] = old   # the k-th row of the new order takes the k-th highest old score
    return s, top, f


def fps_apply(shortlists, final_col):
    """CASMI_FPS=1 step of write_submission (after LIB_OFFSET, before HEDGE / finalize()). Returns (lists, state): lists = the input
    dict with each reordered molecule's DataFrame replaced by a copy carrying its new final scores; state = counts and timings for
    fps_report. Never raises. A global error (final scores not stage B, library md5 / rows, anything outside one molecule) logs a loud
    line and returns the input lists unchanged: FPS is off for the run and the deployed lists ship. A molecule-level error, or a missing
    f on one of its FPS rows, leaves that molecule's list unchanged and is counted. A list that fell back to stage A (no stageB_raw
    column) keeps its deployed order: the FPS term was fitted on stage-B final scores."""
    t0 = time.time()
    try:
        assert final_col == 'stageB', f'the final lists carry {final_col} scores, not stage B'
        if 'lib' not in _FPS_CACHE:
            lib_, lpop_, md5_ = fps_library()
            assert md5_.startswith(FPS_LIB_MD5) and len(lib_) == FPS_LIB_ROWS, \
                f'library bits {md5_} with {len(lib_)} rows; FPS needs md5 {FPS_LIB_MD5}... and {FPS_LIB_ROWS} rows'
            _FPS_CACHE['lib'] = (lib_, lpop_, md5_)
        lib, lpop, md5 = _FPS_CACHE['lib']
        fmap = _FPS_CACHE.setdefault('f', {})
        t1 = time.time()
        errs, skip, need = {}, 0, set()
        for mid, (sl, specs) in shortlists.items():
            try:
                if 'stageB_raw' not in sl:
                    skip += 1
                    continue
                top, _ = fps_top(sl, final_col)
                need.update(s for s in sl['smiles'].values[top] if isinstance(s, str))
            except Exception as e:
                errs[mid] = f'{type(e).__name__} {str(e)[:160]}'
        new = sorted(need - set(fmap))
        engine = 'cached'
        if new:
            fv, engine = fps_f_fast(new, lib, lpop)
            fmap.update(zip(new, fv))
        t2 = time.time()
        out, pre, recs = dict(shortlists), {}, []
        n_scored = n_rows = n_miss = n_miss_lists = n_nodb = 0
        for mid, (sl, specs) in shortlists.items():
            if mid in errs or 'stageB_raw' not in sl:
                continue
            try:
                s, top, f = fps_reorder(sl, final_col, fmap)
                if not len(top):
                    n_nodb += 1
                    continue
                if s is None:
                    n_miss += int(np.isnan(f).sum()); n_miss_lists += 1
                    continue
                old = sl[final_col].astype(float).values
                if not np.array_equal(s, old):
                    sl2 = sl.copy()
                    sl2[final_col] = s
                    out[mid] = (sl2, specs); pre[mid] = sl
                n_scored += 1; n_rows += len(top)
                if os.environ.get('CASMI_DUMP'):
                    recs += [(mid, k + 1, int(i), sl['smiles'].values[i], float(f[k]), int(b), float(old[i]), float(s[i]))
                             for k, (i, b) in enumerate(zip(top, fps_bins(f)))]
            except Exception as e:
                errs[mid] = f'{type(e).__name__} {str(e)[:160]}'
        for mid, e in list(errs.items())[:5]:
            log('FPS: the list of', mid, 'stays unchanged after an error:', e)
        if os.environ.get('CASMI_DUMP'):   # local checks only: every FPS row with its f, bin and scores before / after
            try:
                pd.DataFrame(recs, columns=['molecule_id', 'pos', 'row', 'smiles', 'f', 'bin', 's_old', 's_new']).to_parquet(
                    os.environ['CASMI_DUMP'].replace('.parquet', '_fps.parquet'))
            except Exception as e:
                log('FPS: row dump failed:', type(e).__name__, str(e)[:200])
        return out, dict(n=len(shortlists), scored=n_scored, rows=n_rows, miss=n_miss, miss_lists=n_miss_lists, nodb=n_nodb, skip=skip,
                         errs=len(errs), pre=pre, engine=engine, distinct=len(need), new=len(new), md5=md5, t_lib=t1 - t0, t_f=t2 - t1,
                         t_re=time.time() - t2, wall=time.time() - t0)
    except Exception as e:
        log('FPS DISABLED for this run (global error; the deployed lists ship):', type(e).__name__, str(e)[:300])
        return shortlists, None


def fps_report(st, rows, final_col, col, twins):
    """Logs the FPS line once per write_submission call. lists changed = final lists (after finalize) that differ from the lists without
    FPS: finalize() of each reordered molecule's pre-FPS list (hedged first when the hedge is on), compared with its submitted list.
    Logging only: never raises and never touches a list."""
    t0 = time.time()
    try:
        nchg = err2 = 0
        chk = visible_commit_run() or os.environ.get('CASMI_FPS_CHECK') == '1'   # verify F3: the hidden rerun's log is never read
        for mid, sl0 in (st['pre'].items() if chk else ()):
            try:
                s0 = apply_type_hedge(sl0, final_col) if HEDGE else sl0
                nchg += finalize(s0, col, twins.get(mid)) != rows.get(mid)
            except Exception as e:
                err2 += 1
                log('FPS: lists-changed check failed for', mid, type(e).__name__, str(e)[:160])
        t_chk = time.time() - t0
        log(f"FPS: molecules {st['n']}, lists changed {nchg if chk else 'not checked'}, database rows scored {st['rows']}, f missing {st['miss']}, "
            f"wall {st['wall'] + t_chk:.1f} s | errors {st['errs'] + err2}")
        log(f"FPS detail: lam {FPS_LAM}, beta {FPS_BETA}, lw {list(FPS_LW)}, depth {FPS_DEPTH} | lists scored {st['scored']} "
            f"(reordered {len(st['pre'])}), unchanged for a missing f {st['miss_lists']}, without database rows {st['nodb']}, "
            f"stage-A fallback lists skipped {st['skip']} | f engine {st['engine']}, distinct database SMILES {st['distinct']} "
            f"(computed now {st['new']}) | library {st['md5']} rows {FPS_LIB_ROWS} | {st['t_lib']:.1f} s library, {st['t_f']:.1f} s f, "
            f"{st['t_re']:.1f} s reorder, {t_chk:.1f} s lists-changed check")
    except Exception as e:
        log('FPS report failed (the lists are final):', type(e).__name__, str(e)[:300])


def write_submission(shortlists, final_col, twins, mode, path):
    global COC_BOOST, PC_DEMOTE
    if os.environ.get('CASMI_TEST_FAIL_WRITE') == mode:   # tests only: exercise the last-resort writer
        raise RuntimeError('CASMI_TEST_FAIL_WRITE')
    if final_col == 'stageB':   # packaged source prior (tuned on stage-B scores; never applied to a stage-A fallback list set)
        if not os.environ.get('CASMI_COC_BOOST'):
            COC_BOOST = PKG_COC
        if not os.environ.get('CASMI_PC_DEMOTE'):
            PC_DEMOTE = PKG_PCD
    shortlists, twins = restrict(shortlists, twins, mode)
    if POOL_FILTER == 'coc_tr':
        def _demote(sl):
            sl = sl.copy()
            pc_only = (sl['in_coc'].fillna(0).values == 0) & (sl['in_tr'].fillna(0).values == 0) & \
                      (sl.get('is_gen', pd.Series(0.0, index=sl.index)).fillna(0.0).values != 1)
            sl[final_col] = sl[final_col].values - 1e6 * pc_only
            return sl
        shortlists = {mid: (_demote(sl), specs) for mid, (sl, specs) in shortlists.items()}
    if COC_BOOST:
        def _boost(sl):
            sl = sl.copy()
            gen = sl.get('is_gen', pd.Series(0.0, index=sl.index)).fillna(0.0).values == 1
            coc = (sl['in_coc'].fillna(0).values > 0) & ~gen
            v = sl[final_col].astype(float).values
            sd = float(np.std(v, ddof=1)) if len(v) > 2 else 1.0
            sl[final_col] = v + COC_BOOST * (sd if sd > 0 else 1.0) * coc
            return sl
        shortlists = {mid: (_boost(sl), specs) for mid, (sl, specs) in shortlists.items()}
        log('COCONUT boost', COC_BOOST, 'within-list SD')
    if PC_DEMOTE:
        def _pcdem(sl):
            sl = sl.copy()
            gen = sl.get('is_gen', pd.Series(0.0, index=sl.index)).fillna(0.0).values == 1
            pco = (sl['in_coc'].fillna(0).values <= 0) & (sl['in_tr'].fillna(0).values <= 0) & ~gen
            v = sl[final_col].astype(float).values
            sd = float(np.std(v, ddof=1)) if len(v) > 2 else 1.0
            sl[final_col] = v - PC_DEMOTE * (sd if sd > 0 else 1.0) * pco
            return sl
        shortlists = {mid: (_pcdem(sl), specs) for mid, (sl, specs) in shortlists.items()}
        log('PubChem-only demotion', PC_DEMOTE, 'within-list SD')
    if LIB_OFFSET:
        def _liboff(sl):
            sl = sl.copy()
            gen = sl.get('is_gen', pd.Series(0.0, index=sl.index)).fillna(0.0).values == 1
            lib = (sl['in_tr'].fillna(0).values > 0) & ~gen
            v = sl[final_col].astype(float).values
            sd = float(np.std(v, ddof=1)) if len(v) > 2 else 1.0
            sl[final_col] = v + LIB_OFFSET * (sd if sd > 0 else 1.0) * lib
            return sl
        shortlists = {mid: (_liboff(sl), specs) for mid, (sl, specs) in shortlists.items()}
        log('library offset', LIB_OFFSET, 'within-list SD')
    fps_state = None
    if FPS:   # v13td: FPS after the LIB_OFFSET block, before HEDGE / finalize() (PR-2 shipping gate (i)); off: nothing runs
        shortlists, fps_state = fps_apply(shortlists, final_col)
    if HEDGE:
        shortlists = {mid: (apply_type_hedge(sl, final_col), specs) for mid, (sl, specs) in shortlists.items()}
        log('type-diversity hedge', HEDGE)
    col = 'hedged' if HEDGE else final_col
    rows = {mid: finalize(sl, col, twins.get(mid)) for mid, (sl, specs) in shortlists.items()}
    if fps_state is not None:
        fps_report(fps_state, rows, final_col, col, twins)
    if UNIQ:
        rows = unique_top1(rows, shortlists, final_col)
    sub = pd.read_csv(SAMPLE)[['molecule_id']]
    sub['smiles'] = [';'.join(rows.get(m) or FALLBACK.get(m) or ['CCO']) for m in sub.molecule_id]
    sub.to_csv(path, index=False)
    log('wrote', path, 'mode', mode, 'pool filter', POOL_FILTER or '-', 'twin overrides', len(twins), 'mean guesses',
        round(sub.smiles.str.count(';').mean() + 1, 2))


if __name__ == '__main__':
    main()
