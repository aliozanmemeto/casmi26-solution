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
from multiprocessing import get_context
import featurize as FZ
from featurize import R
from pipeline import prep_peaks
from encoder_model import load_encoder
from metric import canon_ik14

def _find(slug, marker, default):
    hits = sorted(glob.glob(f'/kaggle/input/**/{slug}/**/{marker}', recursive=True), key=len)
    return os.path.dirname(hits[0]) if hits else default


LIB = os.environ.get('CASMI_LIB') or _find('casmi26-lib', 'lib_frag.npz', 'kaggle/ds_lib')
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


def test_queries():
    t = pd.read_parquet(TEST)
    qs = []
    for mid, g in t.groupby('molecule_id', sort=False):
        specs = []
        for r in g.itertuples(index=False):
            if r.adduct not in ADD_ID:
                continue
            mz, it = prep_peaks(np.asarray(r.ms2_mzs), np.asarray(r.ms2_normalized_intensities), float(r.precursor_mz))
            ce = r.collision_energy_ev
            ce = [float(x) for x in ce] if ce is not None and len(ce) else []
            specs.append(dict(mz=mz, it=it, prec=float(r.precursor_mz), adduct=r.adduct, adduct_id=ADD_ID[r.adduct],
                              pos=int(r.ionization_mode == 'positive'), instr_id=0,
                              ce_min=min(ce) if ce else -1.0, ce_max=max(ce) if ce else -1.0, ce_n=float(len(ce)), ce=ce))
        qs.append((mid, specs))
    return qs


def work1(item):
    mid, specs = item
    if not specs:
        return None
    return FZ.stage1(specs, excl_rows=None, truth_std=None)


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
        ts = sorted(glob.glob(f'{root}/**/torch_scatter-*cp313*.whl', recursive=True))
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
LIST_MODE = os.environ.get('CASMI_LIST_MODE', 'all')   # leaderboard probes restricting the final list: 'gen_only' (novel candidates:
# only class 3 can score), 'lib_only' (structures with library spectra: only class 1 can score), 'nolib_db' (database structures
# without library spectra: only class 2 can score), 'db_only' (no generated candidates)
POOL_FILTER = os.environ.get('CASMI_POOL_FILTER', '')   # 'coc_tr': PubChem-only DB candidates go after COCONUT/train ones


def _gen_cpu1(item):
    import genpool as GP
    mid, parents, win, c, ref = item
    gen = GP.generate(parents, win, c['analog_rows'], c['analog_sim'], c['M'], c.get('dre_rows'), c.get('dre_sim'), ref_smiles=ref)
    gen, fps = GP.gen_fps(gen)
    return mid, gen, fps


def _gen_cpu2(item):
    import genpool as GP
    df, fps, spectra, r, mid = item
    return mid, GP.gen_features_cpu(df, fps, spectra, r, mid)


def generate_pool(shortlists, ctx, enc, mol):
    """Novel regioisomer candidates for every molecule (see genpool.py)."""
    import genpool as GP
    from featurize import R as FR
    items = []
    for mid, (sl, specs) in shortlists.items():
        par = sl.sort_values('stageA', ascending=False).head(GP.N_PARENTS)
        parents = [(s_, k + 1, sc, fid) for k, (s_, sc, fid) in enumerate(zip(par.smiles, par.stageA, par.formula_id))]
        c = ctx[mid]
        win = set(x.decode() for x in FR['DB'].ik14[c['lo']:c['hi']])
        items.append((mid, parents, win, c, sl.smiles.tolist() if GP.DEDUP else None))
    GP.rep_smiles()
    out = {}
    with get_context('fork').Pool(WORKERS) as pool:
        res = pool.map(_gen_cpu1, items, chunksize=4)
        sel_items = []
        for mid, gen, fps in res:
            sel, sfps = GP.encoder_select(gen, fps, shortlists[mid][1], enc, mol, dev=dev, keep=GP.KEEP, r=ctx[mid])
            if sel is not None:
                sel_items.append((sel, sfps, shortlists[mid][1], ctx[mid], mid))
        for mid, gf in pool.map(_gen_cpu2, sel_items, chunksize=4):
            out[mid] = gf
    return out


def finalize(sl, score_col, twin=None):
    sl = sl.sort_values(score_col, ascending=False)
    out, seen = [], set()
    cands = list(sl.smiles.values[:60])
    if twin is not None:
        cands = [twin] + cands
    for smi in cands:
        k = canon_ik14(smi)
        if k is None or k in seen:
            continue
        seen.add(k); out.append(smi)
        if len(out) == 25:
            break
    return out


def main():
    log('dirs', LIB, STRUCTDB, MODELS)
    FZ.load_resources(LIB, STRUCTDB)
    qs = test_queries()
    log('queries', len(qs))
    enc, mol = load_encoder(ENC, len(vocab['ADDUCT_LIST']), len(vocab['INSTR']), dev)
    feats = json.load(open(f'{RANKER}/features.json'))['features']
    boosters = [lgb.Booster(model_file=f) for f in sorted(glob.glob(f'{RANKER}/lgb_seed*.txt'))]
    if os.path.isdir(f'{MODELS}/stage1'):   # learned stage-1 shortlist (the stage-A ranker was trained on shortlists it selected)
        FZ.load_stage1(f'{MODELS}/stage1')
        log('learned stage-1 shortlist on')
    if any(f.startswith('dre_') or f.startswith('qc_dre_') for f in feats):   # ranker trained with DreaMS-analog features
        assert os.path.exists(DREAMS_LIB) and os.path.exists(DREAMS_CKPT), 'DreaMS library embeddings / weights missing'
        FZ.enable_dreams(DREAMS_LIB, DREAMS_CKPT)
        log('DreaMS analogs on', DREAMS_LIB)
    shortlists = {}
    twins = {}
    ctx = {}
    with get_context('fork').Pool(WORKERS) as pool:
        for c0 in range(0, len(qs), 32):
            chunk = qs[c0:c0 + 32]
            res = pool.map(work1, chunk, chunksize=1)
            sls = []
            for (mid, specs), r in zip(chunk, res):
                if r is None or r['hi'] <= r['lo']:
                    sls.append(None); continue
                sl = FZ.score_shortlist(r, enc, mol, mid, shortlist=300, dev=dev)
                sls.append(sl if sl is not None and len(sl) else None)
            todo = [(sl.smiles.tolist(), r['spectra']) for sl, r in zip(sls, res) if sl is not None]
            frs = iter(pool.map(FZ.stage2, todo, chunksize=1))
            for (mid, specs), sl, r in zip(chunk, sls, res):
                if sl is None:
                    continue
                sl = FZ.add_stage2(sl, next(frs))
                sl['stageA'] = np.mean([b.predict(sl[feats]) for b in boosters], 0)
                ctx[mid] = dict(M=r['M'], ms_spread=r['ms_spread'], lo=r['lo'], hi=r['hi'], analog_rows=r['analog_rows'], analog_sim=r['analog_sim'],
                                dre_rows=r.get('dre_rows'), dre_sim=r.get('dre_sim'))
                if LIB_OVERRIDE >= 0 and len(sl):
                    j = int(np.argmax(sl.lib_max.values))
                    if sl.lib_max.values[j] >= LIB_OVERRIDE and sl.lib_max.values[j] > 0:
                        twins[mid] = sl.smiles.values[j]
                shortlists[mid] = (sl, specs)
            log(f'{c0 + len(chunk)}/{len(qs)} molecules (stage A)')
    enc_g, mol_g = enc, mol
    try:
        gs = setup_glacier()
    except Exception as e:   # never lose the submission because of the optional stage B
        log('GLACIER setup failed, falling back to stage A:', type(e).__name__, str(e)[:300]); gs = None
    final_col = 'stageA'
    stageA_lists = dict(shortlists)
    if gs is not None:
      try:
        log('stage B: GLACIER')
        from glacier_feat import GlacierScorer as GS, add_derived
        cfgB = json.load(open(f'{RANKER_B}/features.json')); featsB = cfgB['features']; topkB = int(cfgB.get('topk', 40))
        boostersB = [lgb.Booster(model_file=f) for f in sorted(glob.glob(f'{RANKER_B}/lgb_seed*.txt'))]
        sbv = int(cfgB.get('stageb_version', 1))
        if sbv >= 2:   # regenerate novel candidates exactly as for the ranker's training data (env read when genpool loads)
            os.environ.update({k: str(v) for k, v in cfgB.get('gen', {}).items()})
            log('generator config', cfgB.get('gen'))
        gen_rows = generate_pool(shortlists, ctx, enc_g, mol_g) if (sbv >= 2 and not cfgB.get('no_gen')) else {}
        log('generated candidates for', len(gen_rows), 'molecules')
        ents, tops, n_miss = [], {}, [0]
        for mid, (sl, specs) in shortlists.items():
            top = sl.sort_values('stageA', ascending=False).head(topkB).copy()
            if sbv >= 2:
                top['is_gen'] = 0.0
                if mid in gen_rows and gen_rows[mid] is not None and len(gen_rows[mid]):
                    top = pd.concat([top, gen_rows[mid]], ignore_index=True, sort=False)
            gspecs = [dict(mz=s['mz'], it=s['it'], adduct=s['adduct'], ce=[float(np.round(np.mean(s['ce'])))] if s.get('ce') else [30.0]) for s in specs]
            tops[mid] = (top, gspecs)
            ents += gs.entries_for(mid, gspecs, top.smiles.tolist())
        log('glacier entries', len(ents))
        pred = gs.predict(ents)
        log('glacier predicted', len(pred))
        for mid, (top, gspecs) in tops.items():
            f = GS.features(mid, gspecs, len(top), pred, proxy=gs.proxy)
            from glacier_feat import GL_COLS
            for j, c in enumerate(GL_COLS[:f.shape[1]]):
                top[c] = f[:, j]
            if sbv >= 2:
                from stageb import add_stageB_relative
                top = add_stageB_relative(top)
            else:
                top = add_derived(top)
            miss = [c for c in featsB if c not in top]
            if miss:   # never let one molecule's missing column abort stage B for all molecules
                n_miss[0] += 1
                for c in miss:
                    top[c] = np.nan
            top['stageB'] = np.mean([b.predict(top[featsB]) for b in boostersB], 0)
            sl, specs = shortlists[mid]
            shortlists[mid] = (top, specs)
        final_col = 'stageB'
        log('stage B done; molecules with filled missing feature columns:', n_miss[0], '| without generated candidates:',
            sum(1 for m in shortlists if m not in gen_rows or gen_rows[m] is None or not len(gen_rows[m])) if sbv >= 2 else 0)
      except Exception as e:
        log('stage B failed, falling back to stage A:', type(e).__name__, str(e)[:300])
        shortlists = stageA_lists; final_col = 'stageA'
    if os.environ.get('CASMI_DUMP'):
        pd.concat([sl.assign(molecule_id=mid) for mid, (sl, specs) in shortlists.items()]).to_parquet(os.environ['CASMI_DUMP'])
    write_submission(shortlists, final_col, twins, LIST_MODE, OUT)
    for mode in [m for m in os.environ.get('CASMI_EXTRA_LISTS', '').split(',') if m]:   # probe lists from the same run
        write_submission(shortlists, final_col, twins, mode, OUT.replace('.csv', f'_{mode}.csv'))


def restrict(shortlists, twins, mode):
    """Leaderboard probes: keep only one kind of candidate so that only one novelty class can score."""
    if mode == 'all':
        return shortlists, twins
    def keep(sl):
        gen = sl.get('is_gen', pd.Series(0.0, index=sl.index)).fillna(0.0).values == 1
        lib = sl['in_tr'].fillna(0).values > 0
        return {'gen_only': gen, 'db_only': ~gen, 'lib_only': lib & ~gen, 'nolib_db': ~lib & ~gen}[mode]
    return {mid: (sl[keep(sl)], specs) for mid, (sl, specs) in shortlists.items()}, (twins if mode in ('db_only', 'lib_only') else {})


def write_submission(shortlists, final_col, twins, mode, path):
    shortlists, twins = restrict(shortlists, twins, mode)
    if POOL_FILTER == 'coc_tr':
        def _demote(sl):
            sl = sl.copy()
            pc_only = (sl['in_coc'].fillna(0).values == 0) & (sl['in_tr'].fillna(0).values == 0) & \
                      (sl.get('is_gen', pd.Series(0.0, index=sl.index)).fillna(0.0).values != 1)
            sl[final_col] = sl[final_col].values - 1e6 * pc_only
            return sl
        shortlists = {mid: (_demote(sl), specs) for mid, (sl, specs) in shortlists.items()}
    rows = {mid: finalize(sl, final_col, twins.get(mid)) for mid, (sl, specs) in shortlists.items()}
    sub = pd.read_csv(SAMPLE)[['molecule_id']]
    sub['smiles'] = [';'.join(rows.get(m) or ['CCO']) for m in sub.molecule_id]
    sub.to_csv(path, index=False)
    log('wrote', path, 'mode', mode, 'pool filter', POOL_FILTER or '-', 'twin overrides', len(twins), 'mean guesses',
        round(sub.smiles.str.count(';').mean() + 1, 2))


if __name__ == '__main__':
    main()
