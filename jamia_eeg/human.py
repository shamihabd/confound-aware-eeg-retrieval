"""Earlier pilot's 15-query, 45-candidate human relevance analysis.

Reuses the original item-level numerical ratings and frozen cosine scores.
The code intentionally does not imply these ratings are from the 18-subject retraining.
"""
import numpy as np
import pandas as pd
from scipy import stats

RATERS=('rater_1','rater_2','rater_3')

def load_human(path):
    data=pd.read_csv(path)
    need={'unique_query_id','model_cosine','exact_gold_match',*RATERS}
    if not need.issubset(data): raise ValueError(f'Missing columns: {need-set(data)}')
    if len(data)!=45 or data.unique_query_id.nunique()!=15:
        raise ValueError('Expected original earlier pilot: 45 candidate pairs / 15 queries')
    if not data.groupby('unique_query_id').size().eq(3).all():
        raise ValueError('Every query must have exactly three candidate ratings')
    for c in RATERS:
        if not data[c].between(1,4).all():raise ValueError(f'Invalid relevance scale in {c}')
    data['mean_rating']=data[list(RATERS)].mean(axis=1)
    return data

def ndcg3(group):
    # Identical to the pilot: mean rater score -> exponential gain; rank by model cosine.
    scores=group.model_cosine.to_numpy(float)
    gains=2.0**group.mean_rating.to_numpy(float)-1
    discount=1/np.log2(np.arange(3)+2.)
    actual=np.dot(gains[np.argsort(-scores,kind='stable')],discount)
    optimal=np.dot(np.sort(gains)[::-1],discount)
    return float(actual/optimal)

def fleiss_kappa(data):
    ratings=data[list(RATERS)].to_numpy(int)
    counts=np.array([np.bincount(row,minlength=5)[1:] for row in ratings])
    agreement=((counts*(counts-1)).sum(axis=1)/6).mean()
    shares=counts.sum(axis=0)/counts.sum()
    chance=float(np.sum(shares**2))
    return float((agreement-chance)/(1-chance))

def summarize_human(df,bootstrap_repeats=25000,seed=2026):
    data=df.copy()
    query_ndcg=np.array([ndcg3(group) for _,group in data.groupby('unique_query_id',sort=False)])
    rng=np.random.default_rng(seed)
    boot=np.mean(rng.choice(query_ndcg,(bootstrap_repeats,len(query_ndcg)),replace=True),axis=1)
    non=data.loc[~data.exact_gold_match.astype(bool)]
    rho,p=stats.spearmanr(data.model_cosine,data.mean_rating)
    rho_non,p_non=stats.spearmanr(non.model_cosine,non.mean_rating)
    return dict(n_queries=int(data.unique_query_id.nunique()),n_pairs=int(len(data)),
        n_ratings=int(len(data)*len(RATERS)),n_exact=int(data.exact_gold_match.sum()),
        mean_relevance=float(data.mean_rating.mean()),
        nonexact_mean=float(non.mean_rating.mean()),
        ndcg_at_3=float(query_ndcg.mean()),
        ndcg_ci95=[float(x) for x in np.quantile(boot,[.025,.975])],
        fleiss_kappa=fleiss_kappa(data),
        spearman_rho_all=float(rho),spearman_p_all=float(p),
        spearman_rho_nonexact=float(rho_non),spearman_p_nonexact=float(p_non))
