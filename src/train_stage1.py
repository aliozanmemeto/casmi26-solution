"""Learned stage-1 shortlist model: LightGBM LambdaRank on whole-window stage-1 features (run_features --dump_windows).
Reports recall@K of the truth (K = 100/300/600) for the fixed formula (s1) and the model (structure-grouped CV), then fits on all
windows and saves boosters (used by featurize.score_shortlist when loaded into R['S1']).
Usage: python train_stage1.py work/win_*.parquet --out work/stage1_model [--cv]"""
import sys, os, argparse, json, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, lightgbm as lgb
from featurize import W1_FEATS

p = argparse.ArgumentParser()
p.add_argument('files', nargs='+')
p.add_argument('--out', default='work/stage1_model')
p.add_argument('--cv', action='store_true')
p.add_argument('--neg_per_query', type=int, default=2000, help='subsample negatives per query for training (all positives kept)')
p.add_argument('--rounds', type=int, default=300)
a = p.parse_args()

d = pd.concat([pd.read_parquet(f) for f in a.files], ignore_index=True)
from train_ranker_utils import training_hygiene, read_fcfg
FCFG = read_fcfg(a.files)   # window dumps must share one feature configuration
d = training_hygiene(d, drop_orphans=False, drop_c1_dups=False).reset_index(drop=True)   # orphans kept, as for stage A
d['qkey'] = d.qid + '|' + d['cond'].astype(str)
d['struct'] = d.qid.str.rsplit('_', n=1).str[0]
print('rows', len(d), 'queries', d.qkey.nunique(), 'truth in window', round(d.groupby('qkey').label.any().mean(), 4), flush=True)


def recall_at(df, col, ks=(100, 300, 600)):
    g = df[df.groupby('qkey').label.transform('any')]
    rk = g.groupby('qkey')[col].rank(ascending=False, method='first')
    best = rk[g.label.values].groupby(g.qkey[g.label.values]).min()
    return {k: round(float((best <= k).mean()), 4) for k in ks}


def sample_train(df, seed):
    rng = np.random.default_rng(seed)
    keep = df.label.values.copy()
    for _, idx in df.groupby('qkey').indices.items():
        neg = idx[~df.label.values[idx]]
        if len(neg) > a.neg_per_query:
            neg = rng.choice(neg, a.neg_per_query, replace=False)
        keep[neg] = True
    return df[keep]


def fit(df, seed):
    """LambdaRank per query (one positive among thousands of candidates; a plain binary objective barely learns at ~1:3000)."""
    t = sample_train(df, seed)
    t = t[t.groupby('qkey').label.transform('any')].sort_values('qkey', kind='stable')
    m = lgb.LGBMRanker(objective='lambdarank', n_estimators=a.rounds, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=seed,
                       lambdarank_truncation_level=300, label_gain=[0, 1])
    m.fit(t[W1_FEATS].values.astype(np.float32), t.label.astype(int).values, group=t.groupby('qkey', sort=False).size().values)
    return m


if a.cv:
    from train_ranker_utils import struct_fold
    structs = d.struct.unique()
    sf = dict(zip(structs, struct_fold(structs, 5, 0)))   # same deterministic map as stage A and stage B
    fold = d.struct.map(sf).values
    d['s1_learned'] = np.nan
    os.makedirs(f'{a.out}/folds', exist_ok=True)
    for k in range(5):
        m = fit(d[fold != k], k)
        d.loc[fold == k, 's1_learned'] = m.predict(d.loc[fold == k, W1_FEATS].values.astype(np.float32))
        m.booster_.save_model(f'{a.out}/folds/lgb_fold{k}.txt')
    # cross-fitting: structures seen by the stage-1 training get their stage-1 score from the fold model that held them out
    json.dump({s: int(f) for s, f in sf.items()}, open(f'{a.out}/folds/struct_fold.json', 'w'))
    for cond, g in d.groupby('cond'):
        print(cond, 'formula s1 recall', recall_at(g, 's1'), '| learned', recall_at(g, 's1_learned'))
    print('all', 'formula s1 recall', recall_at(d, 's1'), '| learned', recall_at(d, 's1_learned'))
os.makedirs(a.out, exist_ok=True)
for seed in range(3):
    fit(d, seed).booster_.save_model(f'{a.out}/lgb_seed{seed}.txt')
json.dump({'features': W1_FEATS, 'fcfg': FCFG}, open(f'{a.out}/features.json', 'w'))
print('saved', a.out)
