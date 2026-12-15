"""Build Kaggle dataset directories:
  kaggle/ds_structdb/structdb/...         (big, rarely changes)
  kaggle/ds_lib/                           (library spectra + analog matrices + train fps + vocab)
  kaggle/ds_models/{enc,ranker}/ + code/  (small, changes often)"""
import os, shutil, sys, json, argparse
import numpy as np, pandas as pd
p = argparse.ArgumentParser()
p.add_argument('--what', default='lib,models')
p.add_argument('--enc', default='work/enc_v1/model.pt')
p.add_argument('--ranker', default='work/ranker_v1')
p.add_argument('--ranker_b', default='')
p.add_argument('--glacier', default='', help='GLACIER checkpoint the stage-B ranker was trained with (required with --ranker_b)')
p.add_argument('--glacier_mode', default='all', choices=['all', 'proxy'], help='adduct mapping the GLACIER checkpoint expects')
p.add_argument('--models_dir', default='kaggle/ds_models')
p.add_argument('--dreams_ckpt', default='', help='slim DreaMS embedding checkpoint (when the rankers use dre_* features)')
p.add_argument('--stage1', default='', help='learned stage-1 shortlist model dir (when the tables were built with it)')
p.add_argument('--variants', default='', help='name:path,... copied to models/variants/<name>')
p.add_argument('--src', default='src', help='code directory to package')
p.add_argument('--gen_penalty_sd', type=float, default=None, help='hedged generation: written into ranker_b/features.json')
p.add_argument('--gen_penalty_src', default=None, help='per-source penalties as JSON {gen_src: SDs}: written into ranker_b/features.json')
p.add_argument('--coc_boost', type=float, default=None, help='packaged COCONUT boost (SDs of the final stage-B score)')
p.add_argument('--pc_demote', type=float, default=None, help='packaged PubChem-only demotion (SDs of the final stage-B score)')
p.add_argument('--parent_ranker', default='', help='v13 learned database-edit parent ranker directory (parent_ranker_train.py); required\n'
               'when ranker_b was trained on candidates generated with GEN_DBPAR_SCORE=lgb (copied to models/parent_ranker, md5 checked)')
a = p.parse_args()


def dbpar_model_md5(d):
    """= genpool.dbpar_model_md5: md5 over features.json, fold*.txt and all.txt (names and bytes, sorted by name)."""
    import hashlib
    h = hashlib.md5()
    for f in sorted(os.listdir(d)):
        if f == 'features.json' or (f.endswith('.txt') and (f.startswith('fold') or f == 'all.txt')):
            h.update(f.encode()); h.update(open(os.path.join(d, f), 'rb').read())
    return h.hexdigest()


assert not a.ranker_b or a.glacier, '--ranker_b needs the explicit --glacier checkpoint it was trained with'
W = 'work'; K = 'kaggle'
what = a.what.split(',')
if 'structdb' in what:
    d = f'{K}/ds_structdb/structdb'; os.makedirs(d, exist_ok=True)
    for f in os.listdir(f'{W}/structdb'):
        if f in ('feat.parquet', 'formula.parquet'):
            continue
        src, dst = f'{W}/structdb/{f}', f'{d}/{f}'
        if not os.path.exists(dst):
            os.link(src, dst)
    print('structdb ready', sum(os.path.getsize(f'{d}/{f}') for f in os.listdir(d)) / 1e9, 'GB')
if 'lib' in what:
    d = f'{K}/ds_lib'; os.makedirs(d, exist_ok=True)
    ds = pd.read_parquet(f'{W}/train_ds.parquet', columns=['spec_idx', 'struct_row', 'adduct_id', 'pos', 'prec_mz', 'lib', 'ik14', 'instr_id', 'ce_min', 'ce_max', 'ce_n'])
    meta = pd.read_parquet(f'{W}/train_meta2.parquet', columns=['inchikey14'])
    MZ = np.load(f'{W}/spec_mz.npy', mmap_mode='r'); IT = np.load(f'{W}/spec_int.npy', mmap_mode='r'); OFF = np.load(f'{W}/spec_off.npy')
    mzs, its, off = [], [], [0]
    for i in ds.spec_idx.values:
        a_, b_ = OFF[i], OFF[i + 1]
        mz, it = np.asarray(MZ[a_:b_]), np.asarray(IT[a_:b_])
        m = it >= 0.002; mz, it = mz[m], it[m]
        if len(mz) > 100:
            idx = np.sort(np.argpartition(-it, 99)[:100]); mz, it = mz[idx], it[idx]
        mzs.append(mz); its.append(it); off.append(off[-1] + len(mz))
    np.save(f'{d}/spec_mz.npy', np.concatenate(mzs)); np.save(f'{d}/spec_int.npy', np.concatenate(its).astype(np.float32))
    np.save(f'{d}/spec_off.npy', np.asarray(off, dtype=np.int64))
    std = meta.inchikey14.values[ds.spec_idx.values]
    ds2 = ds.copy(); ds2['spec_idx'] = np.arange(len(ds2))
    ds2.to_parquet(f'{d}/train_ds.parquet')
    pd.DataFrame({'inchikey14': std}).to_parquet(f'{d}/train_meta2.parquet')
    for f in ['lib_frag.npz', 'lib_nl.npz', 'train_struct_fp_packed.npy', 'vocab.json']:
        shutil.copy(f'{W}/{f}', f'{d}/{f}')
    print('lib ready', sum(os.path.getsize(f'{d}/{f}') for f in os.listdir(d)) / 1e9, 'GB')
if 'lib10' in what:   # v10: RAW library spectra (Library.spec applies the 0.002 floor / top-100 at match time, as in CV; the hybrid
    # analog peaks are cut below the precursor BEFORE the top-100, so pre-trimmed spectra would differ for the 16% with >100 peaks)
    d = f'{K}/ds_lib10'; os.makedirs(d, exist_ok=True)
    for f in ['spec_mz.npy', 'spec_int.npy', 'spec_off.npy', 'train_ds.parquet', 'train_meta2.parquet', 'lib_frag.npz', 'lib_nl.npz',
              'train_struct_fp_packed.npy', 'train_struct_fp_db_packed.npy', 'vocab.json']:
        dst = f'{d}/{f}'
        if os.path.exists(dst):
            os.remove(dst)
        os.link(f'{W}/{f}', dst)
    print('lib10 ready (raw layout)', sum(os.path.getsize(f'{d}/{f}') for f in os.listdir(d) if not f.endswith('.json')) / 1e9, 'GB')
if 'models' in what:
    d = a.models_dir; os.makedirs(f'{d}/enc', exist_ok=True); os.makedirs(f'{d}/code', exist_ok=True)
    import torch
    ck = torch.load(a.enc, map_location='cpu', weights_only=False)
    torch.save({k: ck[k] for k in ('enc', 'mol', 'args', 'n_ins') if k in ck}, f'{d}/enc/model.pt')
    if os.path.exists(f'{d}/ranker'):
        shutil.rmtree(f'{d}/ranker')
    shutil.copytree(a.ranker, f'{d}/ranker')
    for f in ['chem_utils.py', 'metric.py', 'specsim.py', 'fingerprints.py', 'fragtool.py', 'libindex.py', 'structdb.py',
              'pipeline.py', 'encoder_model.py', 'featurize.py', 'kaggle_infer.py', 'glacier_feat.py', 'genpool.py', 'regio.py', 'stageb.py', 'transforms.py', 'dreams_lite.py', 'dreams_ckpt.py']:
        shutil.copy(f'{a.src}/{f}', f'{d}/code/{f}')
    shutil.copy(f'{W}/train_struct_rep.parquet', f'{d}/train_struct_rep.parquet')   # analog-edit parents (genpool)
    if os.path.exists(f'{d}/stage1'):
        shutil.rmtree(f'{d}/stage1')
    if a.stage1:
        shutil.copytree(a.stage1, f'{d}/stage1')
    if a.dreams_ckpt:
        os.makedirs(f'{d}/dreams', exist_ok=True); shutil.copy(a.dreams_ckpt, f'{d}/dreams/embedding_model.pt')
        open(f'{d}/dreams/ATTRIBUTION.txt', 'w').write(
            'DreaMS embedding model weights: Bushuiev et al., Nat. Biotechnol. 2025, Zenodo record 10997887, CC BY 4.0\n'
            '(embedding_model.ckpt with training-only heads removed). Inference port: code/dreams_lite.py (original code MIT).\n')
    if a.ranker_b:
        if os.path.exists(f'{d}/ranker_b'):
            shutil.rmtree(f'{d}/ranker_b')
        shutil.copytree(a.ranker_b, f'{d}/ranker_b')
        if a.gen_penalty_sd is not None or a.gen_penalty_src or a.coc_boost is not None or a.pc_demote is not None:
            # post-processing chosen by CV (src_v13/postproc_grid.py); kaggle_infer reads it
            fj = f'{d}/ranker_b/features.json'; cfg = json.load(open(fj))
            if a.gen_penalty_sd is not None:
                cfg['gen_penalty_sd'] = a.gen_penalty_sd
            if a.gen_penalty_src:
                cfg['gen_penalty_src'] = {str(int(k)): float(v) for k, v in json.loads(a.gen_penalty_src).items()}
            if a.coc_boost is not None:
                cfg['coc_boost'] = a.coc_boost
            if a.pc_demote is not None:
                cfg['pc_demote'] = a.pc_demote
            json.dump(cfg, open(fj, 'w'))
        genb = json.load(open(f'{d}/ranker_b/features.json')).get('gen') or {}
        if os.path.exists(f'{d}/parent_ranker'):
            shutil.rmtree(f'{d}/parent_ranker')
        if str(genb.get('GEN_DBPAR_SCORE', '')) == 'lgb':   # v13: kaggle_infer loads models/parent_ranker/all.txt, asserts this md5
            assert a.parent_ranker, 'ranker_b was trained with the learned parent ranker (GEN_DBPAR_SCORE=lgb): pass --parent_ranker'
            md5 = dbpar_model_md5(a.parent_ranker)
            assert md5 == genb.get('GEN_DBPAR_MODEL_MD5'), f'--parent_ranker md5 {md5} != ranker_b generator config {genb.get("GEN_DBPAR_MODEL_MD5")}'
            os.makedirs(f'{d}/parent_ranker')
            for f in sorted(os.listdir(a.parent_ranker)):
                if f == 'features.json' or (f.endswith('.txt') and (f.startswith('fold') or f == 'all.txt')):
                    shutil.copy(f'{a.parent_ranker}/{f}', f'{d}/parent_ranker/{f}')
            assert dbpar_model_md5(f'{d}/parent_ranker') == md5
        else:
            assert not a.parent_ranker, '--parent_ranker given but ranker_b does not use the learned parent ranker'
        os.makedirs(f'{d}/glacier', exist_ok=True); shutil.copy(a.glacier, f'{d}/glacier/best.ckpt')
        open(f'{d}/glacier/mode.txt', 'w').write(a.glacier_mode)
        for src_dir, name in [('ext/ms-pred/src/ms_pred', 'ms_pred'), ('ext/dgl_stub/dgl', 'dgl')]:
            if os.path.exists(f'{d}/code/{name}'):
                shutil.rmtree(f'{d}/code/{name}')
            shutil.copytree(src_dir, f'{d}/code/{name}', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        shutil.copy('ext/ms-pred/LICENSE', f'{d}/code/ms_pred/LICENSE_ms-pred_MIT')
    shutil.copy(f'{W}/vocab.json', f'{d}/vocab.json')
    for item in [x for x in a.variants.split(',') if x]:
        name, path = item.split(':')
        dst = f'{d}/variants/{name}'
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(path, dst)
    print('models ready')
