"""Documentation-shift importance weights for class-2 training queries. Classifier on the truth's documentation counts
(log1p of n_sid, n_pmid, n_syn, n_patent, n_cid) separating CV query structures from the real class-2 population (COCONUT
structures without training spectra, 157-1159 Da); w = p/(1-p) * (n_cv / n_target), tempered by --temper, clipped and
normalised to mean 1 over CV structures. Writes work/docshift_w.parquet (struct, w). Usage: python build_docshift_w.py [--temper 0.5]"""
import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from structdb import StructDB
p = argparse.ArgumentParser()
p.add_argument('--temper', type=float, default=0.5)
p.add_argument('--n_target', type=int, default=60000)
p.add_argument('--out', default='work/docshift_w.parquet')
a = p.parse_args()
DOC = ['n_sid', 'n_pmid', 'n_syn', 'n_patent', 'n_cid']
td = pd.read_parquet('work/truth_doc.parquet')
DB = StructDB('work/structdb2')
coc = np.asarray(DB.f['in_coc']) > 0; tr = np.asarray(DB.f['in_tr']) > 0; mono = np.asarray(DB.mono)
cand = np.flatnonzero(coc & ~tr & (mono >= 157) & (mono <= 1159))
samp = np.sort(np.random.default_rng(7).choice(cand, a.n_target, replace=False))
Xa = np.log1p(td[DOC].values.astype(float))
Xb = np.log1p(np.stack([np.asarray(DB.f[c][samp]).astype(float) for c in DOC], 1))
X = np.r_[Xa, Xb]; y = np.r_[np.zeros(len(Xa)), np.ones(len(Xb))]
pr = np.zeros(len(X))
for trn, tst in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
    m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=100, verbose=-1)
    m.fit(X[trn], y[trn]); pr[tst] = m.predict_proba(X[tst])[:, 1]
print('AUC CV structures vs real class-2 (documentation counts only):', round(roc_auc_score(y, pr), 4))
pa = np.clip(pr[:len(Xa)], 1e-4, 1 - 1e-4)
w = (pa / (1 - pa) * (len(Xa) / len(Xb))) ** a.temper
w = np.clip(w / w.mean(), 0.05, 20.0); w = w / w.mean()
ess = w.sum() ** 2 / (w ** 2).sum()
out = pd.DataFrame({'struct': td.struct.values, 'w': w})
out.to_parquet(a.out, index=False)
print(f'temper {a.temper}: weights min {w.min():.3f} median {np.median(w):.3f} max {w.max():.2f} | ESS {ess:.0f} of {len(w)} | obscure mean w {w[td.obscure.values].mean():.2f} vs documented {w[~td.obscure.values].mean():.2f}')
