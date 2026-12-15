"""Score isomer panels with a GLACIER checkpoint (run inside .venv_msp with PYTHONPATH=ext/dgl_stub:ext/ms-pred/src).
For each panel: predict spectra for every candidate at the query's collision energies, merge multi-CE predictions,
compute cosine (0.01 Da tolerance, sqrt intensities) vs each query spectrum, average over spectra."""
import sys, pickle, time, math, argparse
import numpy as np, torch
from torch.utils.data import DataLoader
import ms_pred.common as common
from ms_pred.glacier import joint_model, dataset as gds
import ms_pred.glacier.predict_smis_joint as ps
sys.path.insert(0, 'src')
from glacier_feat import ALL_ADDUCTS, PROXY, MAX_HEAVY
from rdkit import Chem as _Chem

p = argparse.ArgumentParser()
p.add_argument('--panels', default='work/panels_MH.pkl')
p.add_argument('--ckpt', default='ext/weights/glacier_msg/best.ckpt')
p.add_argument('--out', default='work/panels_MH_glacier.pkl')
p.add_argument('--instrument', default='QTOF')
p.add_argument('--workers', type=int, default=12)
p.add_argument('--ce_mode', default='all')
p.add_argument('--map_all', action='store_true')
p.add_argument('--proxy', action='store_true')
args = p.parse_args()

model = joint_model.JointModel.load_from_checkpoint(args.ckpt, map_location='cpu')
model.eval(); model.freeze()
tp = gds.TreeProcessor(pe_embed_k=model.pe_embed_k, root_encode='graphormer', embed_elem_group=model.embed_elem_group,
                       multi_hop_max_dist=model.multi_hop_max_dist)
panels = pickle.load(open(args.panels, 'rb'))
entries = []
for pi, pnl in enumerate(panels):
    if args.ce_mode == 'mean':
        for s_ in pnl['specs']:
            s_['ce'] = [float(np.mean(s_['ce']))]
    ces = sorted(set(float(c) for s in pnl['specs'] for c in s['ce']))
    adducts = sorted(set(s['adduct'] for s in pnl['specs']))
    for ci, smi in enumerate(pnl['cands']):
        _m = _Chem.MolFromSmiles(smi)
        if _m is None or _m.GetNumAtoms() > MAX_HEAVY:
            continue
        for add in adducts:
            gadd = ALL_ADDUCTS.get(add) if args.map_all else (PROXY.get(add) if args.proxy else add)
            if gadd is None:
                continue
            for ce in ces:
                entries.append((smi, f'{pi}|{ci}|{add}|{ce}', ce, gadd, args.instrument, 'x'))
print('entries', len(entries), flush=True)
dsx = ps.GraphormerFeatDataset(entries, tree_processor=tp, sort_for_batching=True, feat_cache_size=128)
loader = DataLoader(dsx, batch_size=64, num_workers=args.workers, collate_fn=ps.collate_predict, shuffle=False,
                    multiprocessing_context='fork', prefetch_factor=4)
it_ = iter(loader)
dev = 'cuda'
model = model.to(dev)
pred = {}
t0 = time.time()
with torch.inference_mode():
    for batch in it_:
        batch = ps._batch_to_device(batch, dev)
        res = model.predict_inten_frag_batch_sparse(batch, 100)
        masses, intens, counts = res['masses'], res['intens'], res['counts']
        for i, nm in enumerate(batch['pred_names']):
            c = int(counts[i])
            m = np.asarray(masses[i, :c].cpu() if torch.is_tensor(masses) else masses[i, :c], dtype=np.float64)
            v = np.asarray(intens[i, :c].cpu() if torch.is_tensor(intens) else intens[i, :c], dtype=np.float64)
            pred[nm] = (m, v)
print('predicted', len(pred), f'{time.time()-t0:.0f}s', flush=True)


def cos_tol(mz1, w1, mz2, w2, tol=0.01):
    if len(mz1) == 0 or len(mz2) == 0:
        return 0.0
    o1 = np.argsort(mz1); mz1, w1 = mz1[o1], w1[o1]
    o2 = np.argsort(mz2); mz2, w2 = mz2[o2], w2[o2]
    pairs = []
    j0 = 0
    for i in range(len(mz1)):
        while j0 < len(mz2) and mz2[j0] < mz1[i] - tol:
            j0 += 1
        j = j0
        while j < len(mz2) and mz2[j] <= mz1[i] + tol:
            pairs.append((w1[i] * w2[j], i, j)); j += 1
    pairs.sort(reverse=True)
    u1 = set(); u2 = set(); s = 0.0
    for pr, i, j in pairs:
        if i not in u1 and j not in u2:
            u1.add(i); u2.add(j); s += pr
    return s / (np.linalg.norm(w1) * np.linalg.norm(w2) + 1e-12)


out = []
for pi, pnl in enumerate(panels):
    scores = np.zeros(len(pnl['cands']))
    for s in pnl['specs']:
        qmz = np.array(s['mz']); qit = np.array(s['it'])
        keep = qit >= 0.005
        qmz, qw = qmz[keep], np.sqrt(qit[keep])
        for ci in range(len(pnl['cands'])):
            mzs, ws = [], []
            for ce in s['ce']:
                key = f'{pi}|{ci}|{s["adduct"]}|{float(ce)}'
                if key in pred:
                    mzs.append(pred[key][0]); ws.append(pred[key][1])
            if not mzs:
                continue
            m = np.concatenate(mzs); w = np.concatenate(ws) / len(mzs)
            scores[ci] += cos_tol(qmz, qw, m, np.sqrt(np.clip(w, 0, None)))
    out.append(dict(split=pnl['split'], qid=pnl['qid'], scores=scores / max(len(pnl['specs']), 1)))
pickle.dump(out, open(args.out, 'wb'))
for split in ['H_e180', 'H_np', 'H_coc']:
    rk = np.array([1 + (o['scores'] > o['scores'][0]).sum() for o in out if o['split'] == split])
    print(f'{split}: n={len(rk)} GLACIER top1={np.mean(rk == 1):.3f} MRR={np.mean(1 / rk):.3f} median_rank={np.median(rk)}')
