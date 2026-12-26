"""Matched-window LSTM experiment. No test data enter the search objective."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[k]='1'
from pathlib import Path
import time, itertools, sys, multiprocessing as mp
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from contact_point_lstm.data import fit_standardizer
from contact_point_lstm.model import ObstacleLSTM
from contact_point_lstm.free_motion import FreeMotionLSTM

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'
RESULTS=ROOT/'results'
RUNS=RESULTS/'trials'
FEATURES={'free':[0,1,2,3], 'tip':[4], 'tip_v1':[4,1], 'tip_v2':[4,2],
          'tip_v1_v2':[4,1,2], 'pressure_tip_v1':[0,4,1], 'pressure_tip':[0,4],
          'pressure_tip_v2':[0,4,2], 'pressure_tip_v1_v2':[0,4,1,2]}
def trials():
    for sec,lr,model in itertools.product([4,3,2,1],[.001,.003],FEATURES):
        for hidden in ([16,24] if model=='free' else [16,32]):
            yield (model,sec,hidden,lr,42)

def name(job):
    model,sec,h,lr,seed=job
    return f'{model}_{sec}s_h{h}_lr{lr:g}_s{seed}'

def arrays(job):
    model,sec,h,lr,seed=job
    task='free' if model=='free' else 'contact'
    table=pd.read_csv(DATA/f'{task}_index.csv')
    d=np.load(DATA/f'{task}.npz')
    x=np.ascontiguousarray(d['x'][:,-(20*sec+1):,FEATURES[model]])
    tr,va,te=[np.flatnonzero(table.split==s) for s in ('train','validation','test')]
    mean,scale=fit_standardizer(x[tr])
    X=torch.from_numpy((x-mean)/scale)
    meta=dict(input_mean=mean.tolist(),input_sd=scale.tolist(),columns=FEATURES[model])
    if task=='free':
        y=d['y']-d['baseline']
        sy=y[tr].std(0).clip(min=1e-6)
        Y=torch.from_numpy(y/sy)
        rest=torch.from_numpy(np.broadcast_to(-mean/scale,(1,x.shape[1],4)).copy())
        meta.update(target_sd=sy.tolist(),baseline=d['baseline'].tolist())
        net=FreeMotionLSTM(h,3)
        def predict(batch):
            return net(batch)-net(rest)
        def loss(z,y):
            return F.mse_loss(z,y)
    else:
        p=table.position_label.fillna(0).to_numpy(np.float32)
        c=table.contact_label.to_numpy(np.float32)
        classes=np.select([table.placement=='4/8',p==.25,p==.5,p==1.],[4,1,2,3],0)
        counts=np.bincount(classes[tr])
        w=len(tr)/(len(counts)*counts)
        meta.update(class_weights=w.tolist())
        Y=torch.from_numpy(np.column_stack([c,p,w[classes]]).astype(np.float32))
        net=ObstacleLSTM(x.shape[2],h,position_min=.25)
        def predict(batch):
            return torch.stack(net(batch),1)
        def loss(z,y):
            ce=F.binary_cross_entropy_with_logits(z[:,0],y[:,0],reduction='none')
            reg=F.smooth_l1_loss(z[:,1],y[:,1],beta=.1,reduction='none')
            return ((ce+4*y[:,0]*reg)*y[:,2]).mean()
    return table,X,Y,net,predict,loss,meta,tr,va,te

def fit(job):
    torch.set_num_threads(1)
    torch.manual_seed(job[-1])
    start=time.time()
    key=name(job)
    if (RUNS/(key+'.csv')).exists(): return
    table,X,Y,net,predict,loss,meta,tr,va,_=arrays(job)
    opt=torch.optim.AdamW(net.parameters(),lr=job[3])
    gen=torch.Generator().manual_seed(job[-1])
    best=np.inf
    hist=[]
    itrain=torch.from_numpy(tr)
    for epoch in range(1,51):
        net.train()
        for ix in itrain[torch.randperm(len(tr),generator=gen)].split(128):
            opt.zero_grad(set_to_none=True)
            loss(predict(X[ix]),Y[ix]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        net.eval()
        with torch.inference_mode():
            scores=[float(loss(torch.cat([predict(b) for b in X[ix].split(256)]),Y[ix])) for ix in (tr,va)]
        assert np.isfinite(scores).all()
        hist.append((epoch,*scores))
        if scores[1]<best-1e-6:
            best=scores[1]; best_epoch=epoch
            state={k:v.detach().clone() for k,v in net.state_dict().items()}
        if epoch-best_epoch>=10: break
    torch.save(dict(job=job,meta=meta,state=state,best_epoch=best_epoch),RUNS/(key+'.pt'))
    pd.DataFrame(hist,columns=['epoch','train_loss','validation_loss']).to_csv(RUNS/(key+'.csv'),index=False)
    print(key,best_epoch,round(best,6),round(time.time()-start,1),'s',flush=True)

if __name__=='__main__':
    RUNS.mkdir(exist_ok=True,parents=True)
    jobs=list(trials())
    if len(sys.argv)>2: jobs=[j for j in jobs if j[0] in sys.argv[2:]]
    workers=int(sys.argv[1]) if len(sys.argv)>1 else 1
    if workers==1:
        for j in jobs: fit(j)
    else:
        with mp.get_context('spawn' if sys.platform=='win32' else 'fork').Pool(workers) as pool:
            list(pool.imap_unordered(fit,jobs,chunksize=1))
