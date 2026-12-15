"""Analog quality, binned similarity (featurize.analog_search) vs DreaMS cosine, under the class-2 condition (all spectra of the
truth removed): Tanimoto (Morgan r2, 2048) of the top analog structures to the truth, per holdout split."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
import featurize as FZ
from featurize import R
from pipeline import prep_peaks
from dreams_lite import load_dreams, preprocess
from train_ranker_utils import _split_map
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
RDLogger.DisableLog('rdApp.*')

W = 'work'
N_PER = int(sys.argv[1]) if len(sys.argv) > 1 else 200
FZ.load_resources(W, f'{W}/structdb')
DS = pd.read_parquet(f'{W}/train_ds.parquet', columns=['spec_idx', 'adduct_id', 'pos', 'prec_mz'])
META_STD = pd.read_parquet(f'{W}/train_meta2.parquet', columns=['inchikey14']).inchikey14.values
REP = pd.read_parquet(f'{W}/train_struct_rep.parquet', columns=['normalized_smiles']).normalized_smiles.values
MZ = np.load(f'{W}/spec_mz.npy', mmap_mode='r'); IT = np.load(f'{W}/spec_int.npy', mmap_mode='r'); OFF = np.load(f'{W}/spec_off.npy', mmap_mode='r')
E = torch.from_numpy(np.load(f'{W}/dreams_lib.npy')).cuda()           # (n_lib, 1024) float16, L2-normalised
POS = torch.from_numpy(DS.pos.values.astype(bool)).cuda()
DM = load_dreams('ext/weights/dreams/embedding_model.ckpt', 'cuda')
_fp = {}


def fp(sr):
    if sr not in _fp:
        _fp[sr] = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(REP[sr]), 2, 2048)
    return _fp[sr]


def analog_quality(rows_struct, truth_sr):
    t = [DataStructs.TanimotoSimilarity(fp(truth_sr), fp(s)) for s in rows_struct[:20]]
    return t[0], max(t[:5]), max(t[:20])


qm = _split_map()
q = pd.read_parquet(f'{W}/qH0.parquet'); q['split'] = q.qid.map(qm)
q = pd.concat([g.head(N_PER) for _, g in q.groupby('split')])
res = []; t0 = time.time()
for qid, rows, split in zip(q.qid, q.rows, q.split):
    rows = np.asarray(rows)
    spectra, X = [], []
    for r in rows:
        i = DS.spec_idx.values[r]; a, b = OFF[i], OFF[i + 1]; prec = DS.prec_mz.values[r]
        mz, it = prep_peaks(np.asarray(MZ[a:b]), np.asarray(IT[a:b]), prec)
        spectra.append(dict(mz=mz, it=it, prec=prec, adduct=R['ADD'][DS.adduct_id.values[r]], pos=int(DS.pos.values[r])))
        X.append(preprocess(mz, it, prec))
    truth = META_STD[DS.spec_idx.values[rows[0]]]
    excl = np.union1d(R['LIB'].by_ik.get(truth, np.zeros(0, int)), rows)
    truth_sr = R['STRUCT_ROW'][rows[0]]
    # binned similarity analogs (as in the pipeline)
    ar, asim = FZ.analog_search(spectra, excl)
    _, first = np.unique(ar, return_index=True); ar_b = ar[np.sort(first)]
    # DreaMS analogs: max cosine over the query's spectra, same polarity, truth spectra excluded
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        eq = torch.nn.functional.normalize(DM(torch.from_numpy(np.stack(X)).cuda()).float(), dim=-1).half()
    S = (eq @ E.T).float()                                           # (k, n_lib)
    for k, s in enumerate(spectra):
        S[k, POS != bool(s['pos'])] = -1
    S = S.max(0).values
    S[torch.from_numpy(excl).cuda()] = -1
    top = torch.topk(S, 50).indices.cpu().numpy()
    sr = R['STRUCT_ROW'][top]; _, first = np.unique(sr, return_index=True); ar_d = sr[np.sort(first)]
    res.append((qid, split) + analog_quality(ar_b, truth_sr) + analog_quality(ar_d, truth_sr))
r = pd.DataFrame(res, columns=['qid', 'split', 'bin_t1', 'bin_b5', 'bin_b20', 'dre_t1', 'dre_b5', 'dre_b20'])
print(f'{time.time() - t0:.0f}s')
agg = r.groupby('split')[['bin_t1', 'dre_t1', 'bin_b5', 'dre_b5', 'bin_b20', 'dre_b20']].median().round(3)
agg['bin_t1>0.7'] = r.groupby('split').bin_t1.apply(lambda x: (x > 0.7).mean()).round(3)
agg['dre_t1>0.7'] = r.groupby('split').dre_t1.apply(lambda x: (x > 0.7).mean()).round(3)
print(agg.to_string())
r.to_parquet(f'{W}/exp_dreams_analogs.parquet')
