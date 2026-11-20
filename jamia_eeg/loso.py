"""Matched-bank LOSO re-scoring, using existing 17-subject LOSO models.
Source: JAMIA_Task13_Equal_Bank_LOSO (1).ipynb.
This script does not train LOSO models.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

WITHIN=Path('outputs/within');PILOT=None; BASE=Path('outputs/loso_saved')
OUTPUT=Path('outputs/matched_loso'); DUPLICATE_SCORE_TOL=1e-5
SEEDS=[0,1,2,3,4]

def configure(within_root, pilot_dir, loso_root, out_root):
    global WITHIN,PILOT,BASE,OUTPUT
    WITHIN=Path(within_root).resolve()
    PILOT=Path(pilot_dir).resolve() if pilot_dir else None
    BASE=Path(loso_root).resolve()
    OUTPUT=Path(out_root).resolve(); OUTPUT.mkdir(parents=True,exist_ok=True)

def within_path(subject,seed):
    return PILOT if (subject=='YAC' and seed==0 and PILOT is not None and (PILOT/'pilot_metrics.json').exists()) else WITHIN/'runs'/subject/f'seed{seed}'


def loso_matrix_path(subject):
    tag=f'zuco2_sbert_eegnetbn_prof_loso_segment_{subject}'
    return BASE/tag/f'{tag}_cosine_matrix.npy'


def require_file(path):
    if not path.is_file(): raise FileNotFoundError(f'Missing saved file: {path}')
    return path


def stable_ranks(scores,gold_indices):
    scores=np.asarray(scores)
    gold_indices=np.asarray(gold_indices,dtype=int)
    assert scores.ndim==2 and len(gold_indices)==scores.shape[0]
    assert np.isfinite(scores).all(), 'Invalid similarity matrix values'
    assert (0<=gold_indices).all() and (gold_indices<scores.shape[1]).all()
    order=np.argsort(-scores,axis=1,kind='stable')
    return np.argmax(order==gold_indices[:,None],axis=1)+1


def scores_to_metrics(ranks,n_bank):
    r=np.asarray(ranks)
    return {'top1':float(np.mean(r==1)), 'top5':float(np.mean(r<=5)),
            'mrr':float(np.mean(1/r)), 'chance_top1':1/n_bank,
            'chance_top5':min(5/n_bank,1.),
            'chance_mrr':float(sum(1/i for i in range(1,n_bank+1))/n_bank)}


def read_metadata(subject):
    meta_path=within_path(subject,0)/'trial_metadata_and_splits.csv'
    meta=pd.read_csv(require_file(meta_path))
    assert len(meta)>10 and {'sentence_key','split'}.issubset(meta.columns)
    assert meta.sentence_key.notna().all()
    return meta


def check_loso_alignment(loso,meta,tol=DUPLICATE_SCORE_TOL):
    n=len(meta)
    assert loso.shape==(n,n), f'LOSO shape {loso.shape} != ({n},{n})'
    # Every repeated sentence label has the *same frozen SBERT embedding*;
    # LOSO cosine columns should thus agree numerically. This catches common
    # metadata-order mismatches before making matched-bank assertions.
    groups=meta.groupby('sentence_key',sort=False).indices
    repeated=[np.array(v,dtype=int) for v in groups.values() if len(v)>1]
    assert repeated, 'No duplicate labels to validate alignment: manual review needed'
    worst=0.
    for group in repeated:
        differences=np.abs(loso[:,group[1:]]-loso[:,group[0],None])
        if differences.size: worst=max(worst,float(differences.max()))
    assert worst<tol, (f'LOSO matrix and metadata appear misaligned; maximum'
                       f' repeated-label score difference = {worst:.6g}')
    return len(repeated),worst


def evaluate_subject(subject):
    src=loso_matrix_path(subject)
    require_file(src)
    meta=read_metadata(subject)
    loso=np.load(src,mmap_mode='r')
    nreps,maxdiff=check_loso_alignment(loso,meta)
    labels=meta.sentence_key.astype(str).to_numpy()
    n_all=len(labels)
    full_unique_keys=list(dict.fromkeys(labels.tolist()))
    key_to_full_idx={key:int(np.flatnonzero(labels==key)[0]) for key in full_unique_keys}
    full_candidate_idx=np.array([key_to_full_idx[k] for k in full_unique_keys],dtype=int)
    full_gold=np.array([full_unique_keys.index(k) for k in labels],dtype=int)
    # Full-bank *unique-sentence* LOSO is contextual; it is not the matched comparison.
    full_rank=stable_ranks(loso[:,full_candidate_idx],full_gold)
    full_metrics=scores_to_metrics(full_rank,len(full_unique_keys))
    full_info={'subject':subject, 'original_loso_trials':int(n_all),
               'original_loso_unique_sentence_bank':int(len(full_unique_keys)),
               'repeated_label_groups_checked':int(nreps),
               'max_duplicate_cosine_difference':float(maxdiff),
               **{f'full_unique_loso_{k}':v for k,v in full_metrics.items()}}
    runs=[]
    for seed in SEEDS:
        run_dir=within_path(subject,seed)
        # Original YAC seed0 pilot stores the same named files, but in PILOT.
        sim=np.load(require_file(run_dir/'cosine_matrix_queries_by_unique_candidates.npy'))
        test_i=np.load(require_file(run_dir/'test_indices.npy')).astype(int)
        assert test_i.ndim==1 and len(test_i)==sim.shape[0]
        assert len(np.unique(test_i))==len(test_i), 'Duplicate saved test trial indices'
        assert (test_i>=0).all() and (test_i<n_all).all()
        # Confirm that saved Task10 indices point exactly to the metadata-labeled test split.
        current=pd.read_csv(require_file(run_dir/'trial_metadata_and_splits.csv'))
        assert current.sentence_key.astype(str).tolist()==labels.tolist(), 'Metadata order differs between saved runs'
        assert set(np.flatnonzero(current.split.astype(str).to_numpy()=='test'))==set(test_i), 'Saved split indices disagree with labels'
        test_labels=labels[test_i]
        unique_keys=list(dict.fromkeys(test_labels.tolist()))
        B=len(unique_keys)
        assert sim.shape==(len(test_i),B),f'Saved within score bank shape mismatch in {subject} seed {seed}'
        gold_to_bank={k:i for i,k in enumerate(unique_keys)}
        gold=np.array([gold_to_bank[k] for k in test_labels],dtype=int)
        within_ranks=stable_ranks(sim,gold)
        qpath=require_file(run_dir/'per_query_results.csv')
        query=pd.read_csv(qpath)
        assert len(query)==len(test_i),f'Query list length disagrees: {subject} seed {seed}'
        if 'rank' in query.columns:
            assert np.array_equal(query['rank'].to_numpy().astype(int),within_ranks), 'Within ranks do not reproduce saved output'
        # Use precisely the same bank of sentence strings for LOSO;
        # duplicates in original LOSO sentence bank are collapsed by first occurrence.
        loso_bank_idx=np.array([key_to_full_idx[k] for k in unique_keys],dtype=int)
        loso_matched_scores=loso[np.ix_(test_i,loso_bank_idx)]
        loso_ranks=stable_ranks(loso_matched_scores,gold)
        w=scores_to_metrics(within_ranks,B)
        l=scores_to_metrics(loso_ranks,B)
        r={'subject':subject,'seed':seed,'n_queries':len(test_i),
           'n_unique_candidates':B,'duplicate_groups_checked':nreps,
           'max_duplicate_cosine_difference':maxdiff}
        for key in ('top1','top5','mrr'):
            r[f'within_{key}']=w[key]
            r[f'loso_same_bank_{key}']=l[key]
            r[f'difference_{key}']=w[key]-l[key]
        for key in ('chance_top1','chance_top5','chance_mrr'):
            r[key]=w[key]
        # Chance-subtracted scores; do not treat as calibrated probabilities.
        r['within_top5_above_chance']=w['top5']-w['chance_top5']
        r['loso_top5_above_chance']=l['top5']-w['chance_top5']
        runs.append(r)
    dest=OUTPUT/'runs'/subject
    dest.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(runs).to_csv(dest/'matched_loso_by_seed.csv',index=False)
    (dest/'original_full_loso_unique_bank.json').write_text(json.dumps(full_info,indent=2))
    (dest/'completed.json').write_text(json.dumps({'subject':subject,'seeds':SEEDS,'n_runs':len(runs)},indent=2))
    print(f'{subject}: {len(runs)} matched seed comparisons completed; full LOSO bank {len(full_unique_keys)} unique sentences')
    return runs

