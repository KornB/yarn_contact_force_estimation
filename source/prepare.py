"""Optional rebuild of the matched training arrays from the original Ubuntu workspace."""
import sys, json, inspect
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from contact_point_lstm import train_tip_contact_bending as tip
from contact_point_lstm.train_free_bending import FreeBendingModel, load_dataset
from contact_point_lstm.data import sha256

root=Path(__file__).resolve().parents[1]
data=root/'data'
logs=Path(sys.argv[1]).resolve()
torch.set_num_threads(1)
contact=next((root/'original').glob('length_contact*'))
manifest=json.loads((contact/'dataset_manifest.json').read_text())
free=next((root/'original').glob('free_bending_200*'))/'model.pt'
assert sha256(free)==manifest['free_model_sha256']
model=FreeBendingModel(free)
runs=manifest['runs']
x,y,t,audit=load_dataset(logs/Path(runs[0]['path']).name,81)
np.savez_compressed(data/'free.npz',x=x,y=y,baseline=np.array(audit['baseline'],np.float32))
t['window_end_id']=np.arange(len(t))
t.to_csv(data/'free_index.csv',index=False)
print('Free windows',x.shape,flush=True)
xs=[]; ts=[]
for i,run in enumerate(runs):
    folder=logs/Path(run['path']).name
    a,b,c=tip.prepare_run(folder,model,obstacle=i>0,along_length=True,baseline=run['unloaded_reference'],contact_length=81)
    assert c['sha256']==run['sha256']
    b['placement']=['free','5/8','6/8','tip','4/8'][i]
    b['physical_threshold_label']=b.contact_label
    if i==4:
        assert folder.name==manifest['outside_detection_region_run']
        b['contact_label']=0
        b['position_label']=np.nan
    xs.append(a); ts.append(b)
    print(folder.name,a.shape,flush=True)
t=pd.concat(ts,ignore_index=True)
t['window_end_id']=np.arange(len(t))
t.to_csv(data/'contact_index.csv',index=False)
np.savez_compressed(data/'contact.npz',x=np.concatenate(xs))
print('Contact windows',len(t),flush=True)
