"""Original sentence-disjoint EEGNet-BN cohort implementation, portable paths.

Source: JAMIA_Task10_Cohort_Sentence_Disjoint_EEGNet.ipynb (complete version).
Functions retain the original architecture, loss, split, and aggregation.
"""
import gc, json, random, time, unicodedata
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupShuffleSplit

CHANNELS=105
LENGTH=2500
EPOCHS=30
TRAIN_BATCH=16
TEST_BATCH=64
SBERT_NAME="sentence-transformers/all-MiniLM-L6-v2"
ALPHA=0.3
DEVICE="cuda" if torch.cuda.is_available() else "cpu"
OUT_ROOT=Path("outputs/within")
FILES_BY_SUBJECT={}
_text_model=None

def configure(data_root, out_root, device=None):
    global OUT_ROOT, FILES_BY_SUBJECT, DEVICE
    root=Path(data_root).expanduser().resolve()
    OUT_ROOT=Path(out_root).expanduser().resolve()
    OUT_ROOT.mkdir(parents=True,exist_ok=True)
    DEVICE=device or ("cuda" if torch.cuda.is_available() else "cpu")
    taskdirs=[("NR",root/"task1-NR-2.0","results*_NR*.mat"),
              ("TSR",root/"task2-TSR-2.0","results*_TSR*.mat")]
    FILES_BY_SUBJECT={}
    for task,folder,pattern in taskdirs:
        if not folder.is_dir():raise FileNotFoundError(folder)
        for source in sorted(folder.glob(pattern)):
            subject=source.stem.replace("results","",1).split("_")[0]
            FILES_BY_SUBJECT.setdefault(subject,[]).append((task,source))
    if not FILES_BY_SUBJECT:
        raise FileNotFoundError("No ZuCo2 results*_NR*.mat / results*_TSR*.mat files found")
    return sorted(FILES_BY_SUBJECT)

def sentence_key(s): return ' '.join(unicodedata.normalize('NFKC',str(s)).split())


def decode_matlab_string(f,ref):
    value=f[ref][()]
    if getattr(value,'ndim',0)==2 and value.dtype.kind in ('u','i'):
        try: return ''.join(chr(int(x[0])) for x in value).strip()
        except Exception: pass
    try: return value.tobytes().decode('utf-8',errors='ignore').strip()
    except Exception: return str(value).strip()


def block_for(f):
    if 'sentenceData' in f: return f['sentenceData']
    if 'sentences' in f: return f['sentences']
    raise KeyError('sentenceData/sentences block missing')


def n_samples(shape):
    if len(shape)!=2:return None
    if shape[0]==CHANNELS:return int(shape[1])
    if shape[1]==CHANNELS:return int(shape[0])
    return None


def build_subject_meta(subject):
    records=[]
    for task,path in FILES_BY_SUBJECT[subject]:
        with h5py.File(path,'r') as f:
            block=block_for(f)
            raw,contents=block['rawData'],block['content']
            for i in range(raw.shape[0]):
                t=n_samples(f[raw[i][0]].shape)
                if t is None:continue
                sentence=decode_matlab_string(f,contents[i][0])
                records.append(dict(subject=subject,task=task,source_file=path.name,
                    source_index=int(i),sentence=sentence,sentence_key=sentence_key(sentence),
                    valid_duration_samples=min(t,LENGTH)))
    meta=pd.DataFrame(records)
    assert len(meta)>50 and meta.sentence_key.str.len().min()>0
    assert meta.sentence_key.nunique()>10
    if subject=='YAC':
        assert len(meta)==518 and meta.sentence_key.nunique()==486, 'YAC source mismatch; STOP.'
    return meta


def load_subject_eeg(subject,meta):
    x_rows=[];m_rows=[];raw_info=[]
    for task,path in FILES_BY_SUBJECT[subject]:
        with h5py.File(path,'r') as f:
            block=block_for(f)
            refs,contents=block['rawData'],block['content']
            for i in range(refs.shape[0]):
                arr=np.asarray(f[refs[i][0]][()],dtype=np.float32)
                if arr.ndim!=2:continue
                if arr.shape[0]==CHANNELS:eeg=arr
                elif arr.shape[1]==CHANNELS:eeg=arr.T
                else:continue
                assert np.isfinite(eeg).all()
                # Preserve Task 07 and original EEGNet preprocessing:
                # normalize complete valid segment, THEN truncate/pad at LENGTH.
                norm=(eeg-eeg.mean(axis=1,keepdims=True))/(eeg.std(axis=1,keepdims=True)+1e-6)
                n=min(norm.shape[1],LENGTH)
                xx=np.zeros((CHANNELS,LENGTH),dtype=np.float32)
                mm=np.zeros(LENGTH,dtype=np.float32)
                xx[:,:n]=norm[:,:n];mm[:n]=1
                x_rows.append(xx);m_rows.append(mm)
                raw_info.append((path.name,i,decode_matlab_string(f,contents[i][0])))
    assert len(raw_info)==len(meta)
    for record,row in zip(raw_info,meta.itertuples(index=False)):
        assert (record[0],record[1],record[2])==(row.source_file,row.source_index,row.sentence), 'EEG trial/text order mismatch'
    X=np.stack(x_rows).astype(np.float32);M=np.stack(m_rows).astype(np.float32)
    assert X.shape==(len(meta),CHANNELS,LENGTH)
    assert np.array_equal(M.sum(axis=1).astype(int),meta.valid_duration_samples.to_numpy())
    return X,M


def target_embeddings(subject,meta):
    global _text_model
    cache=OUT_ROOT/'_cached_sbert_targets'
    cache.mkdir(exist_ok=True)
    path=cache/f'{subject}_384.npy'
    texts=meta.sentence.astype(str).tolist()
    if path.exists():
        Y=np.load(path)
        if Y.shape==(len(meta),384) and np.isfinite(Y).all():
            return Y
        raise RuntimeError('Cached target array mismatch. Check source data before rerunning.')
    if _text_model is None:
        from sentence_transformers import SentenceTransformer
        _text_model=SentenceTransformer(SBERT_NAME,device='cpu')
    distinct=list(dict.fromkeys(texts))
    vectors=_text_model.encode(distinct,normalize_embeddings=True,convert_to_numpy=True,
                               batch_size=64,show_progress_bar=False).astype(np.float32)
    lut=dict(zip(distinct,vectors))
    Y=np.stack([lut[s] for s in texts]).astype(np.float32)
    np.save(path,Y)
    return Y


class EEGSentenceDataset(Dataset):
    def __init__(self,x,m,y):
        self.x=torch.from_numpy(x).float()
        self.m=torch.from_numpy(m).float()
        self.y=torch.from_numpy(y).float()
    def __len__(self):return len(self.x)
    def __getitem__(self,i):return self.x[i],self.m[i],self.y[i]


class EEGNetBN(nn.Module):
    def __init__(self,channels=CHANNELS,output_dim=384):
        super().__init__()
        self.feat=nn.Sequential(
            nn.Conv2d(1,32,(1,63),padding=(0,31),bias=False),
            nn.BatchNorm2d(32),nn.ELU(),nn.Dropout(0.2),
            nn.Conv2d(32,64,(channels,1),bias=False),
            nn.BatchNorm2d(64),nn.ELU(),
            nn.Conv2d(64,64,(1,1)),nn.ELU())
        self.head=nn.Sequential(nn.Linear(64,256),nn.ReLU(),nn.Dropout(0.3),nn.Linear(256,output_dim))
    def forward(self,x,mask):
        x=self.feat(x.unsqueeze(1)).squeeze(2)
        weight=mask.unsqueeze(1)
        pooled=(x*weight).sum(2)/weight.sum(2).clamp(min=1e-6)
        return self.head(pooled)


def loss_fn(pred,target):
    pred=F.normalize(pred,p=2,dim=1);target=F.normalize(target,p=2,dim=1)
    mse=F.mse_loss(pred,target)
    cosine=1-F.cosine_similarity(pred,target,dim=1).mean()
    return ALPHA*mse+(1-ALPHA)*cosine


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True


def predict(model,loader):
    model.eval();arr=[]
    for x,m,_ in loader:
        arr.append(model(x.to(DEVICE),m.to(DEVICE)).detach().cpu().numpy())
    z=np.vstack(arr).astype(np.float32)
    return z/(np.linalg.norm(z,axis=1,keepdims=True)+1e-8)


def run_subject_seed(subject,seed,meta,X,M,Y):
    run_folder=OUT_ROOT/'runs'/subject/f'seed{seed}'
    run_folder.mkdir(parents=True,exist_ok=True)
    done_path=run_folder/'run_metrics.json'
    if done_path.exists():
        print('Skip completed:',subject,'seed',seed)
        return json.loads(done_path.read_text())
    groups=meta.sentence_key.astype(str).to_numpy()
    split=GroupShuffleSplit(n_splits=1,test_size=.20,random_state=seed)
    train_i,test_i=next(split.split(np.arange(len(meta)),groups=groups))
    train_i=np.sort(train_i);test_i=np.sort(test_i)
    assert not set(groups[train_i])&set(groups[test_i]), 'SENTENCE OVERLAP — STOP'
    labels=groups[test_i]; keys=list(dict.fromkeys(labels.tolist()))
    ids={k:i for i,k in enumerate(keys)}
    bank_rows=[int(np.flatnonzero(labels==k)[0]) for k in keys]
    bank=Y[test_i][bank_rows]
    bank/=np.linalg.norm(bank,axis=1,keepdims=True)+1e-8
    if len(keys)<6:raise RuntimeError('Too few test candidate sentences')
    seed_all(seed)
    net=EEGNetBN().to(DEVICE)
    train=DataLoader(EEGSentenceDataset(X[train_i],M[train_i],Y[train_i]),
        batch_size=TRAIN_BATCH,shuffle=True,generator=torch.Generator().manual_seed(seed),num_workers=0)
    test=DataLoader(EEGSentenceDataset(X[test_i],M[test_i],Y[test_i]),
        batch_size=TEST_BATCH,shuffle=False,num_workers=0)
    opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS,eta_min=1e-5)
    history=[];start=time.perf_counter()
    for epoch in range(1,EPOCHS+1):
        net.train();s=0.
        for xb,mb,yb in train:
            xb,mb,yb=xb.to(DEVICE),mb.to(DEVICE),yb.to(DEVICE)
            opt.zero_grad(); pred=net(xb,mb); loss=loss_fn(pred,yb)
            loss.backward();opt.step();s+=float(loss.detach())*len(xb)
        sched.step()
        history.append({'epoch':epoch,'train_loss':s/len(train_i),'lr':sched.get_last_lr()[0]})
        if epoch in (1,10,20,30):
            print(f' {subject} seed {seed}: epoch {epoch:2d}/{EPOCHS}, loss={history[-1]["train_loss"]:.4f}',flush=True)
    train_sec=time.perf_counter()-start
    pred=predict(net,test)
    sim=pred@bank.T
    order=np.argsort(-sim,axis=1,kind='stable')
    gold=np.array([ids[k] for k in labels])
    ranks=np.argmax(order==gold[:,None],axis=1)+1
    assert len(ranks)==len(test_i) and min(ranks)>=1 and max(ranks)<=len(keys)
    test_meta=meta.iloc[test_i].reset_index(drop=True)
    queries=pd.DataFrame(dict(subject=subject,seed=seed,source_file=test_meta.source_file.to_numpy(),
        source_index=test_meta.source_index.to_numpy(),sentence_key=labels,rank=ranks,
        top1=(ranks==1).astype(float),top5=(ranks<=5).astype(float),
        reciprocal_rank=1/ranks,score_correct=sim[np.arange(len(ranks)),gold],
        sentence_length_words=test_meta.sentence.str.split().str.len().to_numpy(),
        valid_duration_samples=test_meta.valid_duration_samples.to_numpy()))
    sentence_eval=queries.groupby('sentence_key')[['top1','top5','reciprocal_rank']].mean()
    B=len(keys)
    metrics={'subject':subject,'seed':int(seed),'model':'EEGNet-BN',
        'split_method':'GroupShuffleSplit by sentence identity','normalization':'original_per_segment',
        'epochs':EPOCHS,'train_trials':len(train_i),'test_trials':len(test_i),
        'unique_train_sentences':len(set(groups[train_i])),'unique_test_sentences':B,
        'train_test_sentence_overlap':0,'candidate_bank_size':B,
        'trial_weighted_top1':float(queries.top1.mean()),
        'trial_weighted_top5':float(queries.top5.mean()),
        'trial_weighted_mrr':float(queries.reciprocal_rank.mean()),
        'sentence_weighted_top1':float(sentence_eval.top1.mean()),
        'sentence_weighted_top5':float(sentence_eval.top5.mean()),
        'sentence_weighted_mrr':float(sentence_eval.reciprocal_rank.mean()),
        'chance_top1':1/B,'chance_top5':5/B,'chance_mrr':float((1/np.arange(1,B+1)).sum()/B),
        'training_seconds':train_sec,'device':DEVICE,'trainable_parameters':336736,
        'source':'task10_new'}
    # Save all supporting artifacts FIRST; write run_metrics.json LAST as completion sentinel.
    meta_split=meta.copy();meta_split['split']='train';meta_split.loc[test_i,'split']='test'
    meta_split.to_csv(run_folder/'trial_metadata_and_splits.csv',index=False)
    queries.to_csv(run_folder/'per_query_results.csv',index=False)
    pd.DataFrame(history).to_csv(run_folder/'training_curve.csv',index=False)
    np.save(run_folder/'train_indices.npy',train_i);np.save(run_folder/'test_indices.npy',test_i)
    np.save(run_folder/'y_pred_test.npy',pred)
    np.save(run_folder/'y_gold_unique_candidates.npy',bank)
    np.save(run_folder/'cosine_matrix_queries_by_unique_candidates.npy',sim.astype(np.float32))
    torch.save(net.state_dict(),run_folder/'model_final_30epochs.pt')
    done_path.write_text(json.dumps(metrics,indent=2))
    print(f'COMPLETED: {subject} seed {seed} | Top-5={metrics["trial_weighted_top5"]:.4f} | '
          f'bank={B} | train sec={train_sec:.0f}',flush=True)
    del net,train,test,pred,sim
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    gc.collect()
    return metrics

