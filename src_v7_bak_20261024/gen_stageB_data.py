"""Build stage-B training rows: top-K DB candidates (by OOF stage A) + generated regioisomers of the top parents.
C2 tables additionally yield a C3 variant (truth removed from the DB part and from the novelty filter).
Usage: python gen_stageB_data.py --feats a.parquet,b.parquet --oof oofA.parquet --queries q1.parquet,q2.parquet --out work/sb_gen.parquet"""
import sys, os, argparse, time, json
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd, torch
from multiprocessing import get_context
import featurize as FZ
from featurize import R, tanimoto_rows
from pipeline import prep_peaks, consensus_mass, formula_feats, FORMULA_COLS, PPM, cand_fps
from encoder_model import load_encoder
import genpool as GP
from fragtool import frag_features
from metric import canon_ik14

p = argparse.ArgumentParser()
p.add_argument('--feats', required=True)
p.add_argument('--oof', required=True)
p.add_argument('--queries', required=True)
p.add_argument('--out', required=True)
p.add_argument('--enc', default='work/enc_v2/model.pt')
p.add_argument('--topk', type=int, default=40)
p.add_argument('--workers', type=int, default=12)
p.add_argument('--chunk', type=int, default=96)
p.add_argument('--limit', type=int, default=0)
p.add_argument('--sample', type=int, default=0, help='random subset of this many queries (seeded), instead of all')
p.add_argument('--diag_only', action='store_true', help='only report truth coverage of the generated pool (no features)')
p.add_argument('--dreams', action='store_true', help='DreaMS analogs: union edit parents + dre_* features for generated rows')
p.add_argument('--c3s', action='store_true', help='also a strict class-3 variant (C3S, evaluation only): every structure with Morgan\n'
               'Tanimoto >= 0.7 to the truth is removed from the database candidates and from the library')
args = p.parse_args()
W = 'work'
FZ.load_resources(W, os.environ.get('CASMI_STRUCTDB', f'{W}/structdb'))
DS = pd.read_parquet(f'{W}/train_ds.parquet', columns=['spec_idx', 'adduct_id', 'pos', 'ce_min', 'ce_max', 'ce_n', 'prec_mz', 'lib'])
META_STD = pd.read_parquet(f'{W}/train_meta2.parquet', columns=['inchikey14']).inchikey14.values
MZ = np.load(f'{W}/spec_mz.npy', mmap_mode='r'); IT = np.load(f'{W}/spec_int.npy', mmap_mode='r'); OFF = np.load(f'{W}/spec_off.npy', mmap_mode='r')
_rep = pd.read_parquet(f'{W}/train_struct_rep.parquet', columns=['ik14_metric', 'molecular_formula'])
TFORM = dict(zip(_rep.ik14_metric, _rep.molecular_formula))   # truth formula by metric IK14 (= qid prefix)


def query_spectra(rows):
    out = []
    for r in rows:
        i = DS.spec_idx.values[r]; a, b = OFF[i], OFF[i + 1]
        prec = DS.prec_mz.values[r]
        mz, it = prep_peaks(np.asarray(MZ[a:b]), np.asarray(IT[a:b]), prec)
        out.append(dict(mz=mz, it=it, prec=prec, adduct=R['ADD'][DS.adduct_id.values[r]], adduct_id=int(DS.adduct_id.values[r]),
                        pos=int(DS.pos.values[r]), instr_id=0, ce_min=float(np.nan_to_num(DS.ce_min.values[r], nan=-1)),
                        ce_max=float(np.nan_to_num(DS.ce_max.values[r], nan=-1)), ce_n=float(DS.ce_n.values[r])))
    return out


DS_MET = pd.read_parquet(f'{W}/train_ds.parquet', columns=['ik14']).ik14.values
BY_MET = pd.Series(np.arange(len(DS_MET))).groupby(DS_MET).indices


def excl_rows_for(q, cond, truth_std, truth_met=None):
    excl = R['LIB'].by_ik.get(truth_std, np.zeros(0, int))
    if truth_met is not None:
        excl = np.union1d(excl, BY_MET.get(truth_met, np.zeros(0, int)))
    if cond == 'C1':
        excl = excl[DS.lib.values[excl] == q['src_lib']]
    elif cond == 'C1s':
        excl = np.zeros(0, int)
    return np.union1d(excl, np.asarray(q['rows']))


def task_excl(task):
    """Library rows hidden from the analog searches of this task (the table's condition; C3/C3S hide the truth like C2, C3S also
    hides every structure similar to the truth: task[8])."""
    qid, cond, variant, rows, src_lib = task[:5]
    truth_std = META_STD[DS.spec_idx.values[rows[0]]]
    excl = excl_rows_for({'rows': rows, 'src_lib': src_lib}, cond if variant not in ('C3', 'C3S') else 'C2', truth_std,
                         qid.rsplit('_', 1)[0] if variant in ('C2', 'C3', 'C3S') else None)
    return np.union1d(excl, task[8]) if len(task) > 8 and task[8] is not None else excl


_FPK = None


def similar_struct_rows(truth_sr, thr=0.7):
    """Training-structure rows with Morgan (4096) Tanimoto >= thr to the truth's structure row."""
    global _FPK
    if _FPK is None:
        _FPK = np.load(f'{W}/train_struct_fp_packed.npy', mmap_mode='r')[:, :512]
    pc = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)
    A = np.asarray(_FPK); t = A[truth_sr]
    inter = pc[A & t].sum(1); union = pc[A | t].sum(1)
    return np.flatnonzero(inter >= thr * np.maximum(union, 1))


def cpu_part(task):
    """task: (qid, cond, variant, rows, src_lib, parents, pos_keys, dre) -> generated candidates + context (no encoder)."""
    qid, cond, variant, rows, src_lib, parents, pos_keys, dre = task[:8]
    spectra = query_spectra(rows)
    truth_std = META_STD[DS.spec_idx.values[rows[0]]]
    M, ms = consensus_mass(spectra)
    lo, hi = R['DB'].window(M, PPM)
    win = set(x.decode() for x in R['DB'].ik14[lo:hi])
    if variant in ('C3', 'C3S'):   # the truth and its tautomer copies (C3S: and all similar structures) are absent from the database
        win.discard(truth_std); win.difference_update(pos_keys)
    arows, asim = FZ.analog_search(spectra, task_excl(task))
    drows, dsim = dre if dre is not None else (None, None)
    gen = GP.generate(parents, win, arows, asim, M, drows, dsim, ref_smiles=task[9] if len(task) > 9 else None)
    gen, gfps = GP.gen_fps(gen)
    r = dict(M=M, ms_spread=float(np.ptp(ms) / M * 1e6) if len(ms) > 1 else 0.0, lo=lo, hi=hi, analog_rows=arows, analog_sim=asim,
             dre_rows=drows, dre_sim=dsim)
    return qid, cond, variant, spectra, truth_std, gen, gfps, r


def cpu_part2(item):
    """Features of the selected generated candidates; label = metric identity with the truth (canon_ik14 on same-formula rows)."""
    df, fps, spectra, r, qid = item
    gf = GP.gen_features_cpu(df, fps, spectra, r, qid)
    truth_met = qid.rsplit('_', 1)[0]
    tfid = R['FID'].get(TFORM.get(truth_met, ''), -10**9)
    same = gf.formula_id.values == tfid
    lab = np.zeros(len(gf), bool)
    lab[same] = [canon_ik14(x) == truth_met for x in gf.smiles.values[same]]
    gf['label'] = lab
    return gf


def main():
    d = pd.concat([pd.read_parquet(f) for f in args.feats.split(',')], ignore_index=True)
    d = d.merge(pd.read_parquet(args.oof), on=['qid', 'cond', 'db_idx'], how='inner')
    if args.sample:
        qs_all = d.qid.unique(); keep_q = set(np.random.default_rng(0).choice(qs_all, min(args.sample, len(qs_all)), replace=False))
        d = d[d.qid.isin(keep_q)]
    qs = pd.concat([pd.read_parquet(f) for f in args.queries.split(',')]).drop_duplicates('qid').set_index('qid')
    GP.rep_smiles()
    R['FID'] = {f: i for i, f in enumerate(R['DB'].formulas)}   # built once before forking
    if args.dreams:
        FZ.enable_dreams(f'{W}/dreams_lib.npy', 'ext/weights/dreams/embedding_model.ckpt')
        FZ._dreams_ready('cuda')
    vocab = json.load(open(f'{W}/vocab.json'))
    enc, mol = load_encoder(args.enc, len(vocab['ADDUCT_LIST']), len(vocab['INSTR']))
    tasks, db_parts = [], []
    if args.c3s:
        from fingerprints import _morgan, mol_from_smiles
        STRUCT_ROW = pd.read_parquet(f'{W}/train_ds.parquet', columns=['struct_row']).struct_row.values
        lib_rows_of = pd.Series(np.arange(len(STRUCT_ROW))).groupby(STRUCT_ROW).indices
    for (qid, cond), g in d.groupby(['qid', 'cond'], sort=False):
        variants = (['C2', 'C3'] + (['C3S'] if args.c3s else [])) if cond == 'C2' else [cond]
        q = qs.loc[qid]
        for v in variants:
            gg = g[~g.label] if v in ('C3', 'C3S') else g
            extra = None
            pos_keys = {x.decode() for x in R['DB'].ik14[g.db_idx.values[g.label.values]]}
            if v == 'C3S':
                tsr = int(STRUCT_ROW[np.asarray(q['rows'])[0]])
                tb = np.unpackbits(np.load(f'{W}/train_struct_fp_packed.npy', mmap_mode='r')[tsr, :512]).astype(bool)
                cb = np.stack([_morgan.GetFingerprintAsNumPy(mol_from_smiles(x)).astype(bool) if mol_from_smiles(x) is not None
                               else np.zeros(4096, bool) for x in gg.smiles])
                tan = (cb & tb).sum(1) / np.maximum((cb | tb).sum(1), 1)
                pos_keys |= {x.decode() for x in R['DB'].ik14[gg.db_idx.values[tan >= 0.7]]}
                gg = gg[tan < 0.7]
                sim = similar_struct_rows(tsr)
                extra = np.concatenate([lib_rows_of[x] for x in sim if x in lib_rows_of]) if len(sim) else np.zeros(0, int)
            gg = gg.sort_values('stageA', ascending=False)
            if v != 'C3S':
                top = gg.head(args.topk).copy()
                top['cond'] = v; top['is_gen'] = 0.0
                db_parts.append(top)
            par = gg.head(GP.N_PARENTS)
            parents = [(s, k + 1, sc, fid) for k, (s, sc, fid) in enumerate(zip(par.smiles, par.stageA, par.formula_id))]
            tasks.append((qid, cond, v, np.asarray(q['rows']), q['src_lib'], parents, pos_keys, None, extra,
                          gg.smiles.tolist() if GP.DEDUP else None))
    if args.limit:
        tasks = tasks[:args.limit]
    print('tasks', len(tasks), flush=True)
    gen_parts = []; diag = []; t0 = time.time()
    with get_context('fork').Pool(args.workers) as pool:
        for c0 in range(0, len(tasks), args.chunk):
            chunk = tasks[c0:c0 + args.chunk]
            if args.dreams:   # DreaMS analogs need the GPU: computed here, handed to the workers with the task
                chunk = [t[:7] + (FZ.dreams_analogs(query_spectra(t[3]), task_excl(t), 'cuda'),) + t[8:] for t in chunk]
            res = pool.map(cpu_part, chunk, chunksize=1)
            items, meta = [], []
            for qid, cond, v, spectra, truth_std, gen, gfps, r in res:
                sel, sfps = GP.encoder_select(gen, gfps, spectra, enc, mol, keep=0, r=r)
                if sel is None:
                    diag.append((qid, v, 0, -1, -1)); continue
                # truth position within the pre-selected pool (isomers + 2-edit chains, best first) and among single edits
                h0 = np.flatnonzero((sel.gen_ik14.values == truth_std) & (sel.gen_src.values != 1))
                h1 = np.flatnonzero((sel.gen_ik14.values == truth_std) & (sel.gen_src.values == 1))
                diag.append((qid, v, len(gen), int(h0[0]) if len(h0) else -1, int(h1[0]) if len(h1) else -1))
                if args.diag_only:
                    continue
                src = sel.gen_src.values   # encoder_select(keep=0): pre-selected pool (isomers + 2-edit chains, best first), then edits
                keep = np.flatnonzero(((src != 1) & (np.cumsum(src != 1) <= GP.KEEP)) | (src == 1))
                sel, sfps = sel.iloc[keep].reset_index(drop=True), sfps[keep]
                items.append((sel, sfps, spectra, r, qid)); meta.append((v, truth_std))
            outs = pool.map(cpu_part2, items, chunksize=1) if items else []
            for gf, (v, truth_std) in zip(outs, meta):
                gf['cond'] = v
                gen_parts.append(gf)
            torch.cuda.empty_cache()
            print(f'{c0 + len(res)}/{len(tasks)} tasks, {time.time()-t0:.0f}s', flush=True)
    if args.diag_only:
        dg = pd.DataFrame(diag, columns=['qid', 'cond', 'n_gen', 'truth_rank_iso', 'truth_edit'])
        dg.to_parquet(args.out.replace('.parquet', '_diag.parquet'))
        from train_ranker_utils import _split_map
        qm = _split_map(); dg['split'] = dg.qid.map(qm)
        for (c, sp), g in dg[dg['cond'].isin(['C3', 'C3S'])].groupby(['cond', 'split']):
            uni = {k: round(float((((g.truth_rank_iso >= 0) & (g.truth_rank_iso < k)) | (g.truth_edit >= 0)).mean()), 3) for k in (60, 100, 150, 200, 300, 10**9)}
            print(c, sp, 'tasks', len(g), 'mean n_gen', round(g.n_gen.mean(), 1), 'edit cov', round(float((g.truth_edit >= 0).mean()), 3), 'union@keep', uni)
        return
    gen_df = pd.concat(gen_parts, ignore_index=True) if gen_parts else pd.DataFrame()
    db_df = pd.concat(db_parts, ignore_index=True)
    out = pd.concat([db_df, gen_df], ignore_index=True, sort=False)
    out.to_parquet(args.out)
    json.dump(dict(GP.gen_config(), DREAMS='1' if args.dreams else '0', NPL='1' if R['DB'].npl is not None else '0'),
              open(args.out.replace('.parquet', '.gencfg.json'), 'w'))
    dg = pd.DataFrame(diag, columns=['qid', 'cond', 'n_gen', 'truth_rank_iso', 'truth_edit'])
    dg.to_parquet(args.out.replace('.parquet', '_diag.parquet'))
    for c, g in dg.groupby('cond'):
        cov = {k: round(float(((g.truth_rank_iso >= 0) & (g.truth_rank_iso < k)).mean()), 3) for k in (60, 100, 150, 200, 300, 10**9)}
        uni = {k: round(float((((g.truth_rank_iso >= 0) & (g.truth_rank_iso < k)) | (g.truth_edit >= 0)).mean()), 3) for k in (60, 100, 150, 200, 300, 10**9)}
        print(c, 'tasks', len(g), 'mean n_gen', round(g.n_gen.mean(), 1), 'pool coverage@keep', cov, 'edit coverage',
              round(float((g.truth_edit >= 0).mean()), 3), 'union@keep', uni)
    if len(gen_df):
        gq = gen_df.groupby(['qid', 'cond'])
        lab = gen_df.label.values; src = gen_df.gen_src.values
        cov = pd.DataFrame({'any': lab, 'iso': lab & (src == 0), 'edit': lab & (src == 1), 'edit2': lab & (src == 2),
                            'qid': gen_df.qid.values, 'cond': gen_df['cond'].values}).groupby(['qid', 'cond']).any().reset_index()
        print('metric-label coverage of kept generated candidates by cond:')
        print(cov.groupby('cond')[['any', 'iso', 'edit', 'edit2']].mean().round(3).to_string())
    print('rows', len(out), 'gen rows', len(gen_df))


if __name__ == '__main__':
    main()
