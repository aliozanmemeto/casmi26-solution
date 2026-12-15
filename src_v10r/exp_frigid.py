"""De novo test (class-3 proxy): FRIGID decoder conditioned on (our encoder's predicted Morgan-4096 fp, formula).
Run in .venv_frigid. Reports exact-structure recovery among generated candidates and its rank under our encoder log-likelihood."""
import sys, os, json, time, argparse
sys.path.insert(0, 'ext/FRIGID/src'); sys.path.insert(0, 'src')
os.environ.setdefault('TORCH_DISABLE_NATIVE_JIT', '1')
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog('rdApp.*')
from dlm.sampler import Sampler
from encoder_model import load_encoder, batch_from_peaks
from pipeline import prep_peaks
from fingerprints import fp_bits, N_FP
from metric import canon_ik14

p = argparse.ArgumentParser()
p.add_argument('--n', type=int, default=30)
p.add_argument('--samples', type=int, default=64)
p.add_argument('--thr', type=float, default=0.25)
p.add_argument('--oracle_fp', action='store_true')
p.add_argument('--analog_fp', type=int, default=0, help='condition on fps of the top-N non-truth stage-A candidates')
p.add_argument('--temp', type=float, default=1.0)
p.add_argument('--rand', type=float, default=10.0)
p.add_argument('--enc', default='work/enc_v1/model.pt')
args = p.parse_args()
W = 'work'
vocab = json.load(open(f'{W}/vocab.json'))
enc, mol = load_encoder(args.enc, len(vocab['ADDUCT_LIST']), len(vocab['INSTR']))
DS = pd.read_parquet(f'{W}/train_ds.parquet', columns=['spec_idx', 'struct_row', 'adduct_id', 'pos', 'ce_min', 'ce_max', 'ce_n', 'prec_mz'])
rep = pd.read_parquet(f'{W}/train_struct_rep.parquet')
MZ = np.load(f'{W}/spec_mz.npy', mmap_mode='r'); IT = np.load(f'{W}/spec_int.npy', mmap_mode='r'); OFF = np.load(f'{W}/spec_off.npy', mmap_mode='r')
q = pd.read_parquet(f'{W}/qH0.parquet')
q = pd.concat([q[q.split == 'H_np'].head(args.n), q[q.split == 'H_coc'].head(args.n)])
if args.analog_fp:
    _f = pd.read_parquet(f'{W}/feat_H_C2.parquet', columns=['qid', 'db_idx', 'label', 'smiles'])
    _o = pd.read_parquet(f'{W}/oofA_v1b.parquet'); _o = _o[_o.cond == 'C2']
    _f = _f.merge(_o[['qid', 'db_idx', 'stageA']], on=['qid', 'db_idx'])
    ANALOGS = {qq: g[~g.label].sort_values('stageA', ascending=False).smiles.head(args.analog_fp).tolist() for qq, g in _f[_f.qid.isin(q.qid)].groupby('qid')}
sampler = Sampler('ext/weights/frigid/frigid_pretrained_checkpoints/DLM.ckpt')
import lightgbm as lgb
from frigid_lenmodel import feats as len_feats
LEN = {k: lgb.Booster(model_file=f'work/frigid_len/len_{k}.txt') for k in ['mean', 'q10', 'q90']}
def sample_lengths(formula, n):
    x = np.array([len_feats(formula)], dtype=np.float32)
    lo, hi = LEN['q10'].predict(x)[0], LEN['q90'].predict(x)[0]
    return [int(round(v)) for v in np.random.uniform(lo, hi, n)]
print('sampler loaded', flush=True)
res = []
t0 = time.time()
for _, r in q.iterrows():
    specs = []
    for x in r.rows:
        i = DS.spec_idx.values[x]; a, b = OFF[i], OFF[i + 1]
        mz, it = prep_peaks(np.asarray(MZ[a:b]), np.asarray(IT[a:b]), DS.prec_mz.values[x])
        specs.append(dict(mz=mz, it=it, prec=DS.prec_mz.values[x], adduct_id=int(DS.adduct_id.values[x]), pos=int(DS.pos.values[x]), instr_id=0,
                          ce_min=float(np.nan_to_num(DS.ce_min.values[x], nan=-1)), ce_max=float(np.nan_to_num(DS.ce_max.values[x], nan=-1)), ce_n=float(DS.ce_n.values[x])))
    with torch.no_grad():
        lg, z = enc(batch_from_peaks(specs))
    prob = torch.sigmoid(lg.float()).mean(0)
    lp = F.logsigmoid(lg.float()).mean(0); ln = F.logsigmoid(-lg.float()).mean(0)
    srow = DS.struct_row.values[r.rows[0]]
    true_smi = rep.normalized_smiles.values[srow]; formula = rep.molecular_formula.values[srow]
    true_ik = canon_ik14(true_smi)
    if args.oracle_fp:
        fps_list = [fp_bits(Chem.MolFromSmiles(true_smi))[:4096].astype(np.float32)]
    elif args.analog_fp:
        fps_list = [fp_bits(Chem.MolFromSmiles(s))[:4096].astype(np.float32) for s in ANALOGS.get(r.qid, [])]
    else:
        fps_list = [(prob[:4096] > args.thr).float().cpu().numpy()]
    fp = fps_list[0] if fps_list else np.zeros(4096, np.float32)
    gens = []
    per = max(1, args.samples // 16 // max(len(fps_list), 1))
    for fpc in fps_list:
        for _ in range(per):
            try:
                gens += sampler.formula_and_fingerprint_conditioned_generation(formula, fpc, num_samples=16, softmax_temp=args.temp, randomness=args.rand, sequence_lengths=sample_lengths(formula, 16), min_add_len=4)
            except Exception as e:
                print('gen error', type(e).__name__, str(e)[:100]); break
    uniq = {}
    for s in gens:
        m = Chem.MolFromSmiles(s) if s else None
        if m is None or rdMolDescriptors.CalcMolFormula(m) != formula:
            continue
        k = canon_ik14(s)
        if k and k not in uniq:
            uniq[k] = s
    # rank unique formula-matched generations by our encoder log-likelihood
    hit_rank = None
    if uniq:
        keys = list(uniq)
        fps = torch.tensor(np.stack([fp_bits(Chem.MolFromSmiles(uniq[k])) for k in keys]), dtype=torch.float32, device='cuda')
        ll = (fps @ lp + (1 - fps) @ ln).cpu().numpy()
        order = np.argsort(-ll)
        ranked = [keys[i] for i in order]
        if true_ik in ranked:
            hit_rank = ranked.index(true_ik) + 1
    res.append(dict(split=r.split, n_gen=len(gens), n_uniq=len(uniq), hit=true_ik in uniq, hit_rank=hit_rank, formula=formula, n_on=int(fp.sum())))
    print(r.split, formula, 'gen', len(gens), 'uniq-formula', len(uniq), 'hit', true_ik in uniq, 'rank', hit_rank, f'{time.time()-t0:.0f}s', flush=True)
df = pd.DataFrame(res)
print(df.groupby('split').agg(n=('hit', 'size'), hit=('hit', 'mean'), uniq=('n_uniq', 'mean'), on=('n_on', 'mean')))
rr = df.hit_rank.apply(lambda x: 1 / x if x and x <= 25 else 0.0)
print('MRR@25 (de novo, oracle formula):', df.assign(rr=rr).groupby('split').rr.mean().round(4).to_dict())
