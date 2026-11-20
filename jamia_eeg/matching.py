"""Length/duration candidate matching from the frozen EEGNet scores.
Source: JAMIA_Task12_Full_Cohort_Confound_Matching (1).ipynb.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

K=10; N_REPEATS=200; WORD_TOLERANCE=5; DURATION_TOLERANCE=500; BASE_SEED=20261023
CONDITIONS=['random','length_matched','duration_matched','joint_matched']
TASK10=Path('outputs/within');TASK07=None;OUT=Path('outputs/matching')

def configure(within_root,pilot_dir,out_root):
    global TASK10,TASK07,OUT
    TASK10=Path(within_root).resolve()
    TASK07=Path(pilot_dir).resolve() if pilot_dir else None
    OUT=Path(out_root).resolve(); OUT.mkdir(parents=True,exist_ok=True)

def source_dir(subject, seed):
    # YAC seed 0 was created in Task 07 and reused by Task 10.
    if subject == 'YAC' and seed == 0 and TASK07 is not None and (TASK07/'pilot_metrics.json').exists():
        return TASK07, 'pilot_metrics.json'
    return TASK10 / 'runs' / subject / f'seed{seed}', 'run_metrics.json'


def load_run(subject, seed):
    folder, json_name = source_dir(subject, seed)
    need = ['trial_metadata_and_splits.csv', 'per_query_results.csv',
            'cosine_matrix_queries_by_unique_candidates.npy', json_name]
    absent = [n for n in need if not (folder/n).is_file()]
    if absent:
        raise FileNotFoundError(f'{subject} seed{seed}: missing saved artifacts {absent} in {folder}')
    meta = pd.read_csv(folder/'trial_metadata_and_splits.csv', keep_default_na=False)
    queries = pd.read_csv(folder/'per_query_results.csv', keep_default_na=False)
    scores = np.load(folder/'cosine_matrix_queries_by_unique_candidates.npy', allow_pickle=False)
    metrics = json.loads((folder/json_name).read_text())
    test = meta.loc[meta['split'].eq('test')].reset_index(drop=True).copy()
    assert len(test) == len(queries) == scores.shape[0], 'Query count mismatch'
    assert scores.ndim == 2 and np.isfinite(scores).all(), 'Bad similarity matrix'
    for field in ['sentence_key','source_file','source_index']:
        assert test[field].astype(str).tolist() == queries[field].astype(str).tolist(), f'Misaligned {field}'
    assert 'sentence' in test and 'valid_duration_samples' in test, 'Missing confound metadata'
    assert set(meta.loc[meta.split=='train','sentence_key']).isdisjoint(set(test.sentence_key)), 'SENTENCE LEAKAGE'
    bank = test.drop_duplicates('sentence_key', keep='first').reset_index(drop=True)
    assert len(bank) == scores.shape[1] == int(metrics['candidate_bank_size'])
    col = {k:j for j,k in enumerate(bank.sentence_key.astype(str).tolist())}
    correct = np.array([col[k] for k in test.sentence_key.astype(str)], dtype=int)
    # Stable sorting: use exactly the original candidate-column order when scores tie.
    order = np.argsort(-scores, axis=1, kind='stable')
    original_ranks = np.argmax(order == correct[:,None], axis=1) + 1
    assert np.array_equal(original_ranks, queries['rank'].astype(int).to_numpy()), 'Saved rank mismatch'
    assert int(metrics['train_test_sentence_overlap']) == 0
    return test, bank, scores, correct, original_ranks


def sample_rank_matrix(scores_row, gold, pools, rng, n_repeats):
    # Vectorized sampling without replacement within each repeat.
    # Ties retain original column order, consistent with stable argsort.
    pool = np.asarray(pools, dtype=np.int64)
    assert pool.size >= K-1 and gold not in pool
    random_values = rng.random((n_repeats, pool.size))
    chosen = pool[np.argpartition(random_values, K-2, axis=1)[:, :K-1]]
    gold_score = scores_row[gold]
    foil_scores = scores_row[chosen]
    outranks = (foil_scores > gold_score) | ((foil_scores == gold_score) & (chosen < gold))
    ranks = 1 + outranks.sum(axis=1)
    return ranks, chosen


def process_one(subject, seed):
    folder = OUT/'runs'/subject/f'seed{seed}'
    done = folder/'task12_run_summary.csv'
    if done.is_file():
        return False
    folder.mkdir(parents=True,exist_ok=True)
    test, bank, scores, gold, original_ranks = load_run(subject,seed)
    n_queries, bank_size = scores.shape
    assert bank_size >= K
    q_words = test.sentence.astype(str).str.split().str.len().to_numpy(dtype=int)
    b_words = bank.sentence.astype(str).str.split().str.len().to_numpy(dtype=int)
    q_dur = test.valid_duration_samples.to_numpy(dtype=int)
    b_dur = bank.valid_duration_samples.to_numpy(dtype=int)
    pools = {cond: [] for cond in CONDITIONS}
    eligible_counts = []
    for i,j in enumerate(gold):
        others = np.arange(bank_size) != j
        word_ok = abs(b_words-q_words[i]) <= WORD_TOLERANCE
        dur_ok = abs(b_dur-q_dur[i]) <= DURATION_TOLERANCE
        masks = {'random':others, 'length_matched': others&word_ok,
                 'duration_matched': others&dur_ok, 'joint_matched': others&word_ok&dur_ok}
        for cond in CONDITIONS:
            pools[cond].append(np.flatnonzero(masks[cond]))
        eligible_counts.append(len(pools['joint_matched'][-1]))
    valid = np.flatnonzero(np.array(eligible_counts) >= K-1)
    if len(valid) < 10:
        raise ValueError(f'{subject} seed{seed}: too few eligible queries ({len(valid)}/{n_queries}); examine matching calipers.')
    keynames = test.sentence_key.astype(str).to_numpy()
    eligibility = pd.DataFrame(dict(subject=subject,seed=seed,
        query_index=np.arange(n_queries), sentence_key=keynames,
        included=np.isin(np.arange(n_queries),valid),
        n_joint_foils=eligible_counts,
        word_count=q_words, query_duration=q_dur,
        gold_candidate_duration=b_dur[gold]))
    eligibility.to_csv(folder/'matching_coverage.csv',index=False)

    # Deterministic across batches and re-runs; all four conditions use the SAME eligible queries.
    subject_seed = sum((i+1)*ord(c) for i,c in enumerate(subject))
    rng = np.random.default_rng(BASE_SEED + 9973*seed + subject_seed)
    records = []
    for i in valid:
        j = int(gold[i])
        for cond in CONDITIONS:
            rank, chosen = sample_rank_matrix(scores[i],j,pools[cond][i],rng,N_REPEATS)
            worddiff = np.abs(b_words[chosen]-q_words[i]).mean(axis=1)
            durdiff = np.abs(b_dur[chosen]-q_dur[i]).mean(axis=1)
            records.append(dict(subject=subject,seed=int(seed),condition=cond,
                query_index=int(i),sentence_key=keynames[i],
                top1=float(np.mean(rank==1)),
                top3=float(np.mean(rank<=3)),
                top5=float(np.mean(rank<=5)),
                mrr=float(np.mean(1/rank)),
                mean_word_diff=float(worddiff.mean()),
                mean_duration_diff=float(durdiff.mean())))
    per_query = pd.DataFrame(records)
    per_query.to_csv(folder/'matched_per_query.csv',index=False)
    per_sentence = (per_query.groupby(['subject','seed','sentence_key','condition'],as_index=False)
                    [['top1','top3','top5','mrr']].mean())
    per_sentence.to_csv(folder/'matched_per_sentence.csv',index=False)
    report = (per_sentence.groupby('condition',as_index=False)[['top1','top3','top5','mrr']].mean()
              .assign(subject=subject,seed=int(seed),n_queries=len(valid),
                      n_unique_sentences=per_sentence.sentence_key.nunique(),
                      total_queries=n_queries, coverage=len(valid)/n_queries,
                      candidate_bank_size=bank_size,n_repeats=N_REPEATS,
                      chance_top1=1/K,chance_top3=3/K,
                      chance_top5=min(5,K)/K,
                      chance_mrr=np.sum(1/np.arange(1,K+1))/K,
                      fraction_query_duration_clipped=float((q_dur>=2500).mean()),
                      analysis='sentence_weighted'))
    report['mean_word_diff'] = report.condition.map(per_query.groupby('condition').mean_word_diff.mean())
    report['mean_duration_diff'] = report.condition.map(per_query.groupby('condition').mean_duration_diff.mean())
    assert len(report) == 4
    # Completion marker written last to support safe resume after interruptions.
    report.to_csv(done,index=False)
    print(f'Completed {subject} seed{seed}: eligible {len(valid)}/{n_queries} '
          f'({100*len(valid)/n_queries:.1f}%), bank={bank_size}; '
          f'joint Top-1={report.loc[report.condition.eq("joint_matched"),"top1"].iloc[0]:.3f}', flush=True)
    return True

