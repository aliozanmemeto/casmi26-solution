"""Out-of-fold stage-A scores of saved cv_ranker fold models on (possibly patched) feature tables, with cv_ranker's exact feature
preparation (training hygiene, query context, structure folds). Used to score old models on test-faithful inputs (e.g. the
reference-count patch) so models can be compared on identical inputs. Check: on the tables a model was trained on, the output equals
its cv_ranker OOF file.
Usage: python score_folds.py --feats a.parquet,... --rankerA work/rankerA_v9 --out work/oofA_x.parquet [--check work/oofA_v9.parquet]"""
import sys, os, argparse, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, lightgbm as lgb
from train_ranker_utils import training_hygiene, add_query_context_df, struct_fold

p = argparse.ArgumentParser()
p.add_argument('--feats', required=True)
p.add_argument('--rankerA', required=True)
p.add_argument('--out', required=True)
p.add_argument('--check', default='')
a = p.parse_args()
cfg = json.load(open(f'{a.rankerA}/features.json'))
feats = cfg['features']
B = [lgb.Booster(model_file=f'{a.rankerA}/lgb_seed{k}.txt') for k in range(cfg.get('folds', 5))]
d = pd.concat([pd.read_parquet(f) for f in a.feats.split(',')], ignore_index=True)
d = training_hygiene(d, drop_orphans=False, drop_c1_dups=True).reset_index(drop=True)
d['qkey'] = d.qid + '|' + d['cond'].astype(str)
d = add_query_context_df(d, 'qkey')
miss = [c for c in feats if c not in d]
assert not miss, f'features missing from the tables: {miss}'
d['struct'] = d.qid.str.rsplit('_', n=1).str[0]
structs = d.struct.unique()
fold_of = dict(zip(structs, struct_fold(structs, cfg.get('folds', 5), cfg.get('fold_seed', 0))))
fk = d.struct.map(fold_of).values
s = np.full(len(d), np.nan)
for k, b in enumerate(B):
    m = fk == k
    if m.any():
        s[m] = b.predict(d.loc[m, feats])
out = d[['qid', 'cond', 'db_idx']].assign(stageA=s)
out.to_parquet(a.out)
print('wrote', a.out, len(out))
if a.check:
    ref = pd.read_parquet(a.check)
    mm = out.merge(ref, on=['qid', 'cond', 'db_idx'], suffixes=('', '_ref'))
    dev = np.abs(mm.stageA - mm.stageA_ref)
    print(f'check vs {a.check}: rows {len(mm)} of {len(out)} | max |diff| {dev.max():.3g} | rows > 1e-6: {int((dev > 1e-6).sum())}')
