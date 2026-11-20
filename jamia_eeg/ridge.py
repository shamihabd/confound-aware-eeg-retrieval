"""Fair spectral Ridge and channel-statistic controls, paired to saved EEGNet splits.
Source: JAMIA_Task11_Full_Cohort_Spectral_Ridge (1).ipynb.
"""
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
from scipy.signal import welch
from scipy.integrate import trapezoid
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

CHANNELS=105; LENGTH=2500; FS=500
BANDS=[("delta",1,4),("theta",4,8),("alpha",8,13),("beta",13,30),("low_gamma",30,45)]
ALPHAS=[0.1,1.,10.,100.,1000.,1e4,1e5,1e6]
MAX_EXPANDED_ALPHA=1e8; INNER_FOLDS=3; BLAS_THREADS=2
RUN_PERSEG_DIAGNOSTIC=True
DATA_ROOT=Path('data/ZuCo2')
TASK10=Path('outputs/within')
TASK07=Path('outputs/pilot/YAC_seed0')
OUT=Path('outputs/ridge')

def configure(data_root, within_root, pilot_dir, out_root):
    global DATA_ROOT,TASK10,TASK07,OUT
    DATA_ROOT=Path(data_root).resolve();TASK10=Path(within_root).resolve()
    TASK07=Path(pilot_dir).resolve() if pilot_dir else None
    OUT=Path(out_root).resolve();OUT.mkdir(parents=True,exist_ok=True)

def source_dir(subject,seed):
    if subject=='YAC' and seed==0 and TASK07 is not None and (TASK07/'pilot_metrics.json').exists():
        return TASK07
    return TASK10/'runs'/subject/f'seed{seed}'

def source_metrics_path(subject,seed):
    folder=source_dir(subject,seed)
    return folder/('pilot_metrics.json' if folder==TASK07 else 'run_metrics.json')

def load_catalog(subject):
    src=source_dir(subject,0)
    meta=pd.read_csv(src/'trial_metadata_and_splits.csv',keep_default_na=False)
    must={'source_file','source_index','sentence','sentence_key','valid_duration_samples','task'}
    assert must.issubset(set(meta.columns)),(subject,set(meta.columns))
    assert meta.sentence_key.astype(str).str.len().min()>0
    assert (meta.valid_duration_samples.astype(int).between(1,LENGTH)).all()
    assert not meta[['source_file','source_index']].duplicated().any()
    return meta.reset_index(drop=True)


def raw_mat_path(task,filename):
    subfolder='task1-NR-2.0' if task=='NR' else 'task2-TSR-2.0'
    return DATA_ROOT/subfolder/filename


def load_or_extract_features(subject,meta):
    cache=OUT/'_subject_feature_cache'/subject
    cache.mkdir(parents=True,exist_ok=True)
    dest={'spectral':cache/'features_log10_bandpower.npy',
          'raw':cache/'features_raw_meanstd.npy',
          'perseg':cache/'features_perseg_meanstd.npy'}
    fp=cache/'feature_metadata.json'
    if fp.exists() and all(x.exists() for x in dest.values()):
        details=json.loads(fp.read_text())
        assert details['n_trials']==len(meta),f'Feature cache row count changed for {subject}'
        assert details['fs']==FS and details['length']==LENGTH
        assert details['band_hz']==[list(v) for v in BANDS]
        arrays={k:np.load(v,mmap_mode='r') for k,v in dest.items()}
        assert arrays['spectral'].shape==(len(meta),CHANNELS*len(BANDS))
        return arrays,details
    n=len(meta)
    feat_spec=np.zeros((n,CHANNELS*len(BANDS)),dtype=np.float32)
    feat_raw=np.zeros((n,CHANNELS*2),dtype=np.float32)
    feat_perseg=np.zeros((n,CHANNELS*2),dtype=np.float32)
    short_lt_500=0;short_lt_250=0;short_lt_100=0
    t0=time.perf_counter()
    for filename in meta.source_file.astype(str).unique():
        row_ids=np.flatnonzero(meta.source_file.astype(str).to_numpy()==filename)
        tasks=meta.task.iloc[row_ids].astype(str).unique()
        assert len(tasks)==1
        src=raw_mat_path(tasks[0],filename)
        assert src.exists(),f'Missing MAT source: {src}'
        with h5py.File(src,'r') as f:
            block=f['sentenceData'] if 'sentenceData' in f else f['sentences']
            refs=block['rawData']
            for rid in row_ids:
                record=meta.iloc[int(rid)]
                si=int(record.source_index)
                raw=np.asarray(f[refs[si][0]][()],dtype=np.float32)
                assert raw.ndim==2
                eeg=raw if raw.shape[0]==CHANNELS else raw.T
                assert eeg.shape[0]==CHANNELS and np.isfinite(eeg).all(),f'Bad EEG row {rid}'
                n_valid=min(eeg.shape[1],LENGTH)
                assert n_valid==int(record.valid_duration_samples),f'EEG/metadata mismatch at {subject}, row {rid}'
                if n_valid<500:short_lt_500+=1
                if n_valid<250:short_lt_250+=1
                if n_valid<100:short_lt_100+=1
                segment=eeg[:,:n_valid].astype(np.float64)
                feat_raw[rid,:CHANNELS]=segment.mean(axis=1)
                feat_raw[rid,CHANNELS:]=segment.std(axis=1)
                # IMPORTANT: preserve original normalization: on entire valid trial,
                # *before* truncation to 2500, as Task 07/10 did.
                mu_full=eeg.mean(axis=1,keepdims=True,dtype=np.float64)
                sd_full=eeg.std(axis=1,keepdims=True,dtype=np.float64)
                z=(segment-mu_full)/(sd_full+1e-6)
                feat_perseg[rid,:CHANNELS]=z.mean(axis=1)
                feat_perseg[rid,CHANNELS:]=z.std(axis=1)
                # Welch periodogram, raw EEG only. Zero-padding (nfft=1024) gives a
                # consistent frequency grid for very short recordings; it does NOT
                # provide additional true frequency resolution. Short segments are reported.
                nperseg=min(500,n_valid)
                freq,psd=welch(segment,fs=FS,nperseg=nperseg,
                               noverlap=nperseg//2,nfft=1024,axis=1,
                               detrend='constant')
                powers=[]
                for _,lo,hi in BANDS:
                    band=(freq>=lo)&(freq<hi)
                    assert band.sum()>=2
                    power=trapezoid(psd[:,band],freq[band],axis=1)
                    powers.append(np.log10(np.maximum(power,1e-20)))
                feat_spec[rid]=np.concatenate(powers)
        print(f'{subject}: extracted {len(row_ids)} trials from {filename}',flush=True)
    arrays={'spectral':feat_spec,'raw':feat_raw,'perseg':feat_perseg}
    assert all(np.isfinite(x).all() for x in arrays.values())
    for k,array in arrays.items():np.save(dest[k],array)
    details={'subject':subject,'n_trials':n,'length':LENGTH,'fs':FS,
             'band_hz':[list(v) for v in BANDS],
             'welch_nfft':1024,'welch_nperseg_max':500,
             'n_lt_500_samples':short_lt_500,'n_lt_250_samples':short_lt_250,
             'n_lt_100_samples':short_lt_100,
             'elapsed_seconds':round(time.perf_counter()-t0,3),
             'note':'Very short EEG segments have low spectral resolution; retained for paired trial comparability.'}
    fp.write_text(json.dumps(details,indent=2))
    print('Cached features:',subject,'seconds:',details['elapsed_seconds'],
          'short <500:',short_lt_500,flush=True)
    return arrays,details


def unitnorm(A):
    A=np.asarray(A,dtype=np.float64)
    return A/(np.linalg.norm(A,axis=1,keepdims=True)+1e-12)


def paired_source(subject,seed,meta):
    folder=source_dir(subject,seed)
    smeta=pd.read_csv(folder/'trial_metadata_and_splits.csv',keep_default_na=False)
    assert len(smeta)==len(meta)
    for col in ('source_file','source_index','sentence','sentence_key','valid_duration_samples'):
        assert np.array_equal(smeta[col].astype(str).to_numpy(),
                              meta[col].astype(str).to_numpy()),f'Metadata ordering changed: {subject} {seed} {col}'
    tr=np.load(folder/'train_indices.npy').astype(int)
    te=np.load(folder/'test_indices.npy').astype(int)
    assert len(set(tr)&set(te))==0 and len(tr)+len(te)==len(meta)
    split=smeta.split.astype(str).to_numpy()
    assert set(np.where(split=='train')[0])==set(tr)
    assert set(np.where(split=='test')[0])==set(te)
    assert not set(meta.sentence_key.iloc[tr])&set(meta.sentence_key.iloc[te])
    assert len(te)>5
    test_meta=meta.iloc[te].reset_index(drop=True)
    q=pd.read_csv(folder/'per_query_results.csv',keep_default_na=False)
    assert len(q)==len(te)
    for col in ('source_file','source_index','sentence_key'):
        assert np.array_equal(q[col].astype(str).to_numpy(),test_meta[col].astype(str).to_numpy()),f'Query order mismatch: {subject}/{seed}/{col}'
    keys=list(dict.fromkeys(test_meta.sentence_key.astype(str)))
    gold_lut={key:j for j,key in enumerate(keys)}
    gold=np.asarray([gold_lut[key] for key in test_meta.sentence_key.astype(str)],dtype=int)
    saved=np.load(folder/'y_gold_unique_candidates.npy')
    assert saved.shape==(len(keys),384)
    assert np.isfinite(saved).all()
    met=json.loads(source_metrics_path(subject,seed).read_text())
    assert len(keys)==int(met['candidate_bank_size'])
    qrank=q['rank'].astype(int).to_numpy()
    assert abs(np.mean(qrank<=5)-float(met['trial_weighted_top5']))<1e-9
    return tr,te,keys,gold,unitnorm(saved),q,qrank


def cached_sbert_targets(subject,meta):
    # Reuse the exact frozen sentence targets created by Task 10, not a new model download.
    fp=TASK10/'_cached_sbert_targets'/f'{subject}_384.npy'
    assert fp.exists(),f'Missing Task10 SBERT cache: {fp}. Do not substitute another encoder.'
    Y=np.load(fp,mmap_mode='r')
    assert Y.shape==(len(meta),384) and np.isfinite(Y).all()
    return Y


def cv_fit(X,Y,train_indices,groups,model_label):
    # All preprocessing and hyperparameter selection are nested INSIDE training only.
    Xtr=np.asarray(X[train_indices],dtype=np.float64)
    Ytr=np.asarray(Y[train_indices],dtype=np.float64)
    g=np.asarray(groups[train_indices],dtype=str)
    folds=list(GroupKFold(n_splits=INNER_FOLDS).split(Xtr,Ytr,groups=g))
    for it,iv in folds:assert not set(g[it])&set(g[iv])
    log=[]
    candidate_alphas=list(ALPHAS)
    seen=set()
    while True:
        batch=[a for a in candidate_alphas if a not in seen]
        if not batch:break
        with threadpool_limits(limits=BLAS_THREADS):
            for alpha in batch:
                vals=[]
                for it,iv in folds:
                    pipe=make_pipeline(StandardScaler(),
                                       Ridge(alpha=float(alpha),fit_intercept=True,solver='auto'))
                    pipe.fit(Xtr[it],Ytr[it])
                    yp=unitnorm(pipe.predict(Xtr[iv]))
                    vals.append(float(np.mean(np.sum(yp*unitnorm(Ytr[iv]),axis=1))))
                log.append({'model':model_label,'alpha':float(alpha),
                            'cv_mean_cosine':float(np.mean(vals)),
                            'cv_std_cosine':float(np.std(vals,ddof=1)),
                            'inner_folds':INNER_FOLDS})
                seen.add(alpha)
        best=max(log,key=lambda row:(row['cv_mean_cosine'],-row['alpha']))
        max_tested=max(seen)
        # Expand only if the highest tested alpha won. This fixes the Task09 pilot edge case.
        if best['alpha']==max_tested and max_tested < MAX_EXPANDED_ALPHA:
            candidate_alphas=[min(10*max_tested,MAX_EXPANDED_ALPHA)]
            continue
        break
    best=max(log,key=lambda row:(row['cv_mean_cosine'],-row['alpha']))
    with threadpool_limits(limits=BLAS_THREADS):
        fitted=make_pipeline(StandardScaler(),
                             Ridge(alpha=float(best['alpha']),fit_intercept=True,solver='auto'))
        fitted.fit(Xtr,Ytr)
    return fitted,best,log


def ranks_from_similarity(score,gold):
    assert len(score)==len(gold)
    order=np.argsort(-score,axis=1,kind='stable')
    r=np.argmax(order==gold[:,None],axis=1)+1
    assert np.all((r>=1)&(r<=score.shape[1]))
    return r


def run_one(subject,seed,meta,X,Y,feature_details):
    dest=OUT/'runs'/subject/f'seed{seed}'
    dest.mkdir(parents=True,exist_ok=True)
    sentinel=dest/'task11_run_metrics.json'
    if sentinel.exists():return json.loads(sentinel.read_text())
    tr,te,keys,gold,bank,old_q,old_rank=paired_source(subject,seed,meta)
    # Check frozen target identity and bank ordering against the Task10 cache.
    Ytest=unitnorm(Y[te])
    idx=[int(np.where(meta.sentence_key.iloc[te].astype(str).to_numpy()==k)[0][0]) for k in keys]
    bank_from_cache=unitnorm(Ytest[idx])
    similarity=np.sum(bank_from_cache*bank,axis=1)
    assert similarity.min()>0.9999, (subject,seed,similarity.min())
    summary=[];detail=[];cv_logs=[]
    def record(model,ranks,alpha=None):
        ranks=np.asarray(ranks,dtype=int)
        q=old_q[['source_file','source_index','sentence_key']].copy()
        q.insert(0,'model',model)
        q.insert(0,'seed',seed);q.insert(0,'subject',subject)
        q['rank']=ranks
        q['top1']=(ranks==1).astype(int)
        q['top5']=(ranks<=5).astype(int)
        q['mrr']=1/ranks
        detail.append(q)
        by_sentence=q.groupby('sentence_key',sort=False)[['top1','top5','mrr']].mean()
        summary.append({'subject':subject,'seed':seed,'model':model,'n_queries':len(q),
                        'bank_size':len(keys),'train_trials':len(tr),'test_trials':len(te),
                        'unique_train_sentences':len(set(meta.sentence_key.iloc[tr])),
                        'unique_test_sentences':len(keys),'train_test_overlap':0,
                        'top1':float(q.top1.mean()),'top5':float(q.top5.mean()),
                        'mrr':float(q.mrr.mean()),
                        'sentence_weighted_top1':float(by_sentence.top1.mean()),
                        'sentence_weighted_top5':float(by_sentence.top5.mean()),
                        'sentence_weighted_mrr':float(by_sentence.mrr.mean()),
                        'selected_alpha':alpha,
                        'chance_top1':1/len(keys),
                        'chance_top5':min(5,len(keys))/len(keys),
                        'chance_mrr':float(np.sum(1/np.arange(1,len(keys)+1))/len(keys))})
    record('EEGNet_BN_saved',old_rank)
    features=[('Ridge_bandpower',X['spectral']),('Ridge_raw_meanstd',X['raw'])]
    if RUN_PERSEG_DIAGNOSTIC:features.append(('Ridge_perseg_meanstd',X['perseg']))
    for name,values in features:
        t0=time.perf_counter()
        model,best,logs=cv_fit(values,Y,tr,meta.sentence_key.astype(str).to_numpy(),name)
        cv_logs.extend(logs)
        yp=unitnorm(model.predict(np.asarray(values[te],dtype=np.float64)))
        scores=yp@bank.T
        ranks=ranks_from_similarity(scores,gold)
        record(name,ranks,alpha=float(best['alpha']))
        # Needed for transparent audits; score matrix can also be reused later.
        np.save(dest/f'{name}_similarity.npy',scores.astype(np.float32))
        print(f'  {subject} seed {seed}: {name}: Top5={np.mean(ranks<=5):.4f}, '
              f'alpha={best["alpha"]:g}, elapsed={time.perf_counter()-t0:.1f}s',flush=True)
    df=pd.DataFrame(summary)
    assert abs(df.loc[df.model=='EEGNet_BN_saved','top5'].iloc[0]-float(np.mean(old_rank<=5)))<1e-12
    pd.concat(detail,ignore_index=True).to_csv(dest/'paired_per_query.csv',index=False)
    pd.DataFrame(cv_logs).to_csv(dest/'inner_cv_alpha_search.csv',index=False)
    df.to_csv(dest/'comparison_metrics.csv',index=False)
    meta_info={'subject':subject,'seed':int(seed),'task10_source':str(source_dir(subject,seed)),
               'n_train':int(len(tr)),'n_test':int(len(te)),'bank_size':len(keys),
               'features':feature_details,'bands_hz':BANDS,
               'normalization':'raw EEG for Ridge; training-only StandardScaler',
               'feature_length':LENGTH,'sample_rate':FS,'n_inner_folds':INNER_FOLDS,
               'ridge_alpha_grid_initial':ALPHAS,
               'selection':'training-only grouped 3-fold CV, cosine to frozen SBERT',
               'candidate_bank':'same saved unique-sentence bank as EEGNet',
               'rank_ties':'np.argsort stable, same as EEGNet',
               'included_short_samples':'yes; reported separately'}
    (dest/'task11_run_config.json').write_text(json.dumps(meta_info,indent=2))
    # Completion sentinel written LAST, so interrupted runs will be retried.
    sentinel.write_text(json.dumps({'subject':subject,'seed':int(seed),
        'source':str(source_dir(subject,seed)),
        'candidate_bank_size':len(keys),
        'spectral_top5':float(df.loc[df.model=='Ridge_bandpower','top5'].iloc[0]),
        'eegnet_top5':float(df.loc[df.model=='EEGNet_BN_saved','top5'].iloc[0]),
        'completed_methods':df.model.tolist()},indent=2))
    return json.loads(sentinel.read_text())

