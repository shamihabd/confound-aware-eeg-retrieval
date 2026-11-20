"""17-participant pooled EEGNet-BN training, one held-out participant per fold.

Portable implementation of the Task14 training protocol. Each fold creates the
full held-out n_trials x n_trials cosine matrix consumed by matching.py/loso.py.
A new GPU/hardware/software stack may produce slightly different scores.
"""
from pathlib import Path
import gc,json,random,os,time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader,ConcatDataset
from . import within

PREFIX='zuco2_sbert_eegnetbn_prof_loso_segment_'

class CachedSubject(Dataset):
    def __init__(self,folder):
        folder=Path(folder)
        self.x=np.load(folder/'X.npy',mmap_mode='r')
        self.m=np.load(folder/'M.npy',mmap_mode='r')
        self.y=np.load(folder/'Y.npy',mmap_mode='r')
        assert len(self.x)==len(self.m)==len(self.y)
    def __len__(self):return len(self.x)
    def __getitem__(self,i):
        return (torch.tensor(np.asarray(self.x[i]),dtype=torch.float32),
                torch.tensor(np.asarray(self.m[i]),dtype=torch.float32),
                torch.tensor(np.asarray(self.y[i]),dtype=torch.float32))

def prepare_cache(subject,data_root,within_root,cache_root,pilot_dir=None):
    folder=Path(cache_root)/subject
    complete=folder/'cache_complete.json'
    source=(Path(pilot_dir) if pilot_dir and subject=='YAC' and (Path(pilot_dir)/'trial_metadata_and_splits.csv').exists()
            else Path(within_root)/'runs'/subject/'seed0')
    meta=pd.read_csv(source/'trial_metadata_and_splits.csv',keep_default_na=False)
    if complete.exists():
        if all((folder/n).exists() for n in ('X.npy','M.npy','Y.npy')) and \
            len(np.load(folder/'X.npy',mmap_mode='r'))==len(meta):
            return folder,meta
        raise RuntimeError('Incomplete or mismatched cache: '+str(folder))
    files=within.FILES_BY_SUBJECT
    if subject not in files: raise ValueError('Unknown subject in raw files: '+subject)
    folder.mkdir(parents=True,exist_ok=True)
    x,m=within.load_subject_eeg(subject,meta)
    y=within.target_embeddings(subject,meta)
    np.save(folder/'X.npy',x); np.save(folder/'M.npy',m);np.save(folder/'Y.npy',y)
    del x,m,y;gc.collect()
    complete.write_text(json.dumps({'subject':subject,'n_trials':len(meta),'channels':105,'length':2500},indent=2))
    return folder,meta

def train_fold(held_out,subjects,cache_root,out_root,precision='fp32',seed=0):
    if not torch.cuda.is_available():
        raise RuntimeError('LOSO training requires a CUDA GPU in this entry point')
    if precision=='bf16' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 unavailable on GPU; use --precision fp32')
    train_sub=[s for s in subjects if s!=held_out]
    if len(train_sub)!=17: raise ValueError('LOSO requires 17 other participants')
    folder=Path(out_root)/(PREFIX+held_out)
    folder.mkdir(parents=True,exist_ok=True)
    tag=PREFIX+held_out
    matrix=folder/(tag+'_cosine_matrix.npy')
    metrics=folder/(tag+'_metrics.csv')
    if matrix.exists() or metrics.exists():
        if matrix.exists() and metrics.exists():
            print('Skipping existing finalized LOSO fold',held_out)
            return
        raise RuntimeError('Partial final files exist for '+held_out+'; inspect before retry')
    within.DEVICE='cuda'
    within.seed_all(seed)
    loader_gen=torch.Generator().manual_seed(seed)
    training=ConcatDataset([CachedSubject(Path(cache_root)/s) for s in train_sub])
    test=CachedSubject(Path(cache_root)/held_out)
    loader=DataLoader(training,batch_size=16,shuffle=True,num_workers=0,generator=loader_gen)
    test_loader=DataLoader(test,batch_size=64,shuffle=False,num_workers=0)
    network=within.EEGNetBN().cuda()
    optim=torch.optim.AdamW(network.parameters(),lr=1e-3,weight_decay=1e-4)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=30,eta_min=1e-5)
    ckpt=folder/'checkpoint_last.pt'
    start_epoch=1
    if ckpt.exists():
        state=torch.load(ckpt,map_location='cpu',weights_only=False)
        if state['config']!={'held_out':held_out,'train_sub':train_sub,'precision':precision,'seed':seed}:
            raise RuntimeError('Checkpoint configuration mismatch for '+held_out)
        network.load_state_dict(state['model']);optim.load_state_dict(state['optimizer'])
        schedule.load_state_dict(state['schedule'])
        random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng'])
        torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
        loader_gen.set_state(state['loader_gen_rng'])
        start_epoch=int(state['epoch_completed'])+1
    for epoch in range(start_epoch,31):
        network.train();total=0.0
        for x,m,y in loader:
            x=x.cuda();m=m.cuda();y=y.cuda()
            optim.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=(precision=='bf16')):
                prediction=network(x,m)
                loss=within.loss_fn(prediction.float(),y.float())
            loss.backward();optim.step();total+=float(loss.detach())*len(x)
        schedule.step()
        print(f'LOSO {held_out}: {epoch:02d}/30 loss={total/len(training):.6f}',flush=True)
        snapshot={'config':{'held_out':held_out,'train_sub':train_sub,'precision':precision,'seed':seed},
          'epoch_completed':epoch,'model':network.state_dict(),
          'optimizer':optim.state_dict(),'schedule':schedule.state_dict(),
          'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),
          'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),
          'loader_gen_rng':loader_gen.get_state()}
        temp=folder/'checkpoint_writing.pt';torch.save(snapshot,temp);os.replace(temp,ckpt)
    predictions=within.predict(network,test_loader)
    target=np.asarray(test.y,dtype=np.float32)
    target=target/(np.linalg.norm(target,axis=1,keepdims=True)+1e-8)
    scores=(predictions@target.T).astype(np.float32)
    if scores.shape!=(len(test),len(test)) or not np.isfinite(scores).all():
        raise ValueError('Unexpected LOSO score matrix shape')
    matrix_tmp=folder/(tag+'_cosine_matrix_writing.npy')
    with open(matrix_tmp,'wb') as f:np.save(f,scores)
    # Create protocol record before publishing final outputs.
    info=pd.DataFrame([dict(metric_type='eegnet_bn',held_out_subject=held_out,
        train_subjects=', '.join(train_sub),n_train=len(training),n_test=len(test),
        epochs=30,seed=seed,precision=precision,channels=105,length=2500)])
    metrics_tmp=folder/(tag+'_metrics_writing.csv')
    info.to_csv(metrics_tmp,index=False)
    os.replace(matrix_tmp,matrix);os.replace(metrics_tmp,metrics)
    print('Saved',matrix,'shape',scores.shape)
