"""Query-level router: P(the answer is a structure with library spectra), from evidence over the stage-B database candidates.
Shared feature code (query_feats) for training (this script: structure-grouped CV -> out-of-fold p_class1 + fold models) and
inference (kaggle_infer applies the averaged fold models). Usage: python route_model.py --sb work/sb_v7.parquet --gl work/glsb_v7.parquet --out work/route_v7"""
import sys, os, argparse, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd

QF = ['q_lib_top', 'q_lib_2nd', 'q_lib_gap', 'q_n_lib50', 'q_n_lib90', 'q_frac_lib', 'q_libsame_top', 'q_A_top', 'q_A_top_lib', 'q_A_top_nolib',
      'q_A_gap', 'q_A_rank_libtop', 'q_gl_top_lib', 'q_gl_top_nolib', 'q_gl_gap', 'q_dre_sim1', 'q_an_sim1', 'q_k', 'q_n_cand', 'q_ms_spread',
      'q_coc_top_nolib']


def query_feats(g):
    """g: database candidates of one query (stage-B top-K rows, no generated rows). Returns dict of QF."""
    lib = g['in_tr'].fillna(0).values > 0
    lm = g['lib_max'].fillna(0).values; A = g['stageA'].astype(float).fillna(-1e9).values; gl = g['gl_mean'].fillna(0).values
    s = np.sort(lm)[::-1]
    a_lib = A[lib].max() if lib.any() else -10.0; a_no = A[~lib].max() if (~lib).any() else -10.0
    order = np.argsort(-A)
    libtop = int(np.argmax(lm))
    return dict(q_lib_top=s[0], q_lib_2nd=s[1] if len(s) > 1 else 0.0, q_lib_gap=s[0] - (s[1] if len(s) > 1 else 0.0),
                q_n_lib50=float((lm > 0.5).sum()), q_n_lib90=float((lm > 0.9).sum()), q_frac_lib=float(lib.mean()),
                q_libsame_top=float(g['lib_same'].fillna(0).max()), q_A_top=float(A.max()), q_A_top_lib=float(a_lib), q_A_top_nolib=float(a_no),
                q_A_gap=float(a_lib - a_no), q_A_rank_libtop=float(np.flatnonzero(order == libtop)[0]) / len(A),
                q_gl_top_lib=float(gl[lib].max()) if lib.any() else 0.0, q_gl_top_nolib=float(gl[~lib].max()) if (~lib).any() else 0.0,
                q_gl_gap=(float(gl[lib].max()) if lib.any() else 0.0) - (float(gl[~lib].max()) if (~lib).any() else 0.0),
                q_dre_sim1=float(g['dre_sim1'].iloc[0]) if 'dre_sim1' in g else 0.0, q_an_sim1=float(g['an_sim1'].iloc[0]),
                q_k=float(g['k'].iloc[0]), q_n_cand=float(g['n_cand'].iloc[0]), q_ms_spread=float(g['ms_spread'].iloc[0]),
                q_coc_top_nolib=float(g['in_coc'].values[~lib][np.argmax(A[~lib])]) if (~lib).any() else 0.0)


def main():
    import lightgbm as lgb
    from train_ranker_utils import _split_map
    p = argparse.ArgumentParser()
    p.add_argument('--sb', required=True); p.add_argument('--gl', required=True); p.add_argument('--out', required=True)
    p.add_argument('--oof_override', default='')
    a = p.parse_args()
    sb = pd.read_parquet(a.sb)
    sb = sb[(sb.is_gen.fillna(0) != 1) & (sb['cond'] != 'C3')]
    gl = pd.read_parquet(a.gl, columns=['qid', 'smiles', 'gl_mean']).drop_duplicates(['qid', 'smiles'])
    sb = sb.drop(columns=[c for c in ['gl_mean'] if c in sb]).merge(gl, on=['qid', 'smiles'], how='left')
    if a.oof_override:
        ov = pd.read_parquet(a.oof_override).rename(columns={'stageA': 'sA'})
        sb = sb.merge(ov, on=['qid', 'cond', 'db_idx'], how='left'); sb['stageA'] = sb.sA.fillna(sb.stageA); sb = sb.drop(columns='sA')
    rows = []
    for (q, c), g in sb.groupby(['qid', 'cond'], sort=False):
        f = query_feats(g); f.update(qid=q, cond=c, has_truth=bool(g.label.any()),
                                     y=bool(g.label.any() and (g['in_tr'].fillna(0).values[g.label.values] > 0).any()))
        rows.append(f)
    Q = pd.DataFrame(rows)
    qm = _split_map(); Q['split'] = Q.qid.map(qm)
    Q['struct'] = Q.qid.str.rsplit('_', n=1).str[0]
    structs = Q.struct.unique(); rng = np.random.default_rng(0); rng.shuffle(structs)
    fold = Q.struct.map({s: i % 5 for i, s in enumerate(structs)}).values
    tr_mask = Q.has_truth.values
    Q['p_class1'] = np.nan
    os.makedirs(a.out, exist_ok=True)
    from sklearn.metrics import roc_auc_score
    for k in range(5):
        trn = tr_mask & (fold != k)
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=30, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, verbose=-1, random_state=k)
        m.fit(Q.loc[trn, QF].values, Q.loc[trn, 'y'].astype(int).values)
        Q.loc[fold == k, 'p_class1'] = m.predict_proba(Q.loc[fold == k, QF].values)[:, 1]
        m.booster_.save_model(f'{a.out}/lgb_fold{k}.txt')
    json.dump({'features': QF}, open(f'{a.out}/features.json', 'w'))
    ev = Q[tr_mask]
    print('queries', len(Q), 'with truth', int(tr_mask.sum()), '| class-1 rate', round(float(ev.y.mean()), 3),
          '| OOF AUC', round(roc_auc_score(ev.y, ev.p_class1), 4))
    for c, g in ev.groupby('cond'):
        print('  ', c, 'n', len(g), 'class-1 rate', round(float(g.y.mean()), 3), 'AUC', round(roc_auc_score(g.y, g.p_class1), 4) if g.y.nunique() > 1 else '-')
    Q[['qid', 'cond', 'p_class1']].to_parquet(f'{a.out}/oof_p_class1.parquet')
    print('saved', a.out)


if __name__ == '__main__':
    main()
