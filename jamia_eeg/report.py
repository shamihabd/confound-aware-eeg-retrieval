"""Participant-level aggregation and comparison to reported manuscript results.

The independent units for confidence intervals are 18 participants (not 90 runs).
Input CSVs come from the completed Task 10/11/12/13 archives.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from .human import load_human,summarize_human

REPORTED={
    'within_top5_pct':16.15,
    'spectral_ridge_top5_pct':8.98,
    'raw_stat_ridge_top5_pct':8.46,
    'standardized_stat_ridge_top5_pct':4.14,
    'chance_top5_pct':4.03,
    'eegnet_minus_spectral_top5_pp':7.18,
    'confound_random_top1_pct':26.67,
    'confound_joint_top1_pct':26.52,
    'confound_joint_minus_random_top1_pp':-0.15,
    'loso_top5_pct':4.03,
    'within_minus_loso_top5_pp':12.12,
    'human_mean_relevance':2.43,
    'human_nonexact_mean_relevance':1.92,
    'human_ndcg_at_3':0.902,
    'human_fleiss_kappa':0.258,
    'human_exact_pairs':11,
}

def t_interval(values):
    v=np.asarray(values,float)
    if len(v)<2:raise ValueError('Need >=2 independent participants')
    half=student_t.ppf(.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
    return float(v.mean()),float(v.mean()-half),float(v.mean()+half)

def load_data(folder):
    root=Path(folder)
    names={'within':'task10_cohort_results_so_far.csv',
           'ridge':'task11_all_run_metrics.csv',
           'matching':'task12_all_run_summary.csv',
           'loso':'task13_matched_loso_by_run.csv',
           'human':'human_ratings_anonymized.csv'}
    return {k:(load_human(root/name) if k=='human' else pd.read_csv(root/name)) for k,name in names.items()}

def validate_balanced(df,groups,per_group):
    if not df.groupby(groups).size().eq(per_group).all():
        raise ValueError(f'Incomplete or duplicated runs for {groups}')

def calculate(folder):
    d=load_data(folder)
    w,r,c,l=d['within'],d['ridge'],d['matching'],d['loso']
    for name,df,n in [('within',w,90),('ridge',r,360),('matching',c,360),('loso',l,90)]:
        if len(df)!=n or df.subject.nunique()!=18:
            raise ValueError(f'{name}: expected {n} rows spanning 18 subjects, got {len(df)}')
    validate_balanced(w,['subject'],5)
    validate_balanced(r,['subject','model'],5)
    validate_balanced(c,['subject','condition'],5)
    validate_balanced(l,['subject'],5)
    if not w.train_test_sentence_overlap.eq(0).all():
        raise ValueError('Nonzero train/test sentence overlap in within runs')
    if not r.train_test_overlap.eq(0).all():raise ValueError('Ridge split sentence overlap')
    if not c.n_repeats.eq(200).all():raise ValueError('Not 200 candidate draws per query')
    if not (l.n_unique_candidates.between(86,133)).all():raise ValueError('Unexpected candidate bank size')
    # Aggregate seeds within subject, then subjects, not 90 pseudo-independent trials.
    rmeans=r.groupby(['subject','model'])[['top1','top5','mrr','chance_top5']].mean().reset_index()
    pivot=rmeans.pivot(index='subject',columns='model',values='top5')
    within=w.groupby('subject')[['trial_weighted_top5']].mean()
    loso=l.groupby('subject')[['within_top5','loso_same_bank_top5','chance_top5']].mean()
    conf=c.groupby(['subject','condition'])[['top1','top3','mrr']].mean().reset_index()
    cpivot=conf.pivot(index='subject',columns='condition',values='top1')
    wv=pivot['EEGNet_BN_saved'].to_numpy()
    ridgev=pivot['Ridge_bandpower'].to_numpy()
    losov=loso.loso_same_bank_top5.to_numpy()
    # Cross-check the two independent saved within summaries.
    paired=loso.within_top5.sort_index()
    if not np.allclose(within.trial_weighted_top5.sort_index(),paired,rtol=0,atol=1e-12):
        raise ValueError('Within Task10 and matched Task13 summaries disagree')
    if not np.allclose(pivot['EEGNet_BN_saved'].sort_index(),paired,rtol=0,atol=1e-12):
        raise ValueError('Ridge and LOSO task EEGNet values disagree')
    human=summarize_human(d['human'])
    return {
        'within_top5_pct':float(wv.mean()*100),
        'spectral_ridge_top5_pct':float(ridgev.mean()*100),
        'raw_stat_ridge_top5_pct':float(pivot['Ridge_raw_meanstd'].mean()*100),
        'standardized_stat_ridge_top5_pct':float(pivot['Ridge_perseg_meanstd'].mean()*100),
        'chance_top5_pct':float(rmeans.query('model == "EEGNet_BN_saved"').chance_top5.mean()*100),
        'eegnet_minus_spectral_top5_pp':float((pivot['EEGNet_BN_saved']-pivot['Ridge_bandpower']).mean()*100),
        'eegnet_minus_spectral_top5_pp_CI95':[x*100 for x in t_interval((pivot['EEGNet_BN_saved']-pivot['Ridge_bandpower']).to_numpy())[1:]],
        'confound_random_top1_pct':float(cpivot['random'].mean()*100),
        'confound_joint_top1_pct':float(cpivot['joint_matched'].mean()*100),
        'confound_joint_minus_random_top1_pp':float((cpivot['joint_matched']-cpivot['random']).mean()*100),
        'loso_top5_pct':float(losov.mean()*100),
        'within_minus_loso_top5_pp':float((loso.within_top5-loso.loso_same_bank_top5).mean()*100),
        'within_minus_loso_top5_pp_CI95':[x*100 for x in t_interval(loso.within_top5-loso.loso_same_bank_top5)[1:]],
        'human_mean_relevance':human['mean_relevance'],
        'human_nonexact_mean_relevance':human['nonexact_mean'],
        'human_ndcg_at_3':human['ndcg_at_3'],
        'human_fleiss_kappa':human['fleiss_kappa'],
        'human_exact_pairs':human['n_exact'],
        'human_queries':human['n_queries'],
        'human_pairs':human['n_pairs'],
        'human_ratings':human['n_ratings'],
        'human_ndcg_ci95':human['ndcg_ci95'],
    }

def verify(folder):
    actual=calculate(folder)
    errors=[]
    for key,target in REPORTED.items():
        value=actual[key]
        # Reported accuracy has 2 decimals, rating/ndcg/kappa has 2/3.
        tolerance=0.006 if key.endswith(('_pct','_pp')) else (0.006 if 'mean_relevance' in key else .0007)
        if key in ('human_exact_pairs',):tolerance=0
        if abs(value-target)>tolerance:errors.append((key,value,target,tolerance))
    return actual,errors
