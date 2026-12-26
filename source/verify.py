"""Verify data alignment, model selection and exported test metrics independently."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[1]
def read(f): return pd.read_csv(root/f)
def verify():
    orig=next((root/'original').glob('length*'))
    manifest=json.loads((orig/'dataset_manifest.json').read_text())
    for run in manifest['runs']:
        for f,h in run['sha256'].items():
            assert hashlib.sha256((root/'logs'/Path(run['path']).name/f).read_bytes()).hexdigest()==h
    w=read('data/contact_index.csv')
    assert len(w)==11223 and w.window_end_id.is_unique
    old=pd.read_csv(orig/'window_predictions.csv')
    both=w.merge(old,on=['run','window_end_monotonic_ns'],suffixes=('','_original'),validate='one_to_one')
    assert len(both)==len(w)
    for col in ['pressure_command_bar','position_label','contact_label','bend_y_residual_deg','Vout2_residual_V','Vout3_residual_V']:
        np.testing.assert_allclose(both[col],both[col+'_original'],atol=1e-5,equal_nan=True)
    for typ,n in [('free',3949),('contact',11223)]:
        d=read('data/'+typ+'_index.csv')
        x=np.load(root/'data'/(typ+'.npz'))['x']
        assert x.shape[:2]==(n,81) and np.isfinite(x).all()
        assert (d.window_end_monotonic_ns-d.window_start_monotonic_ns==4*10**9).all()
        np.testing.assert_allclose(x[:,-1,0],d.pressure_command_bar,atol=1e-6)
        for _,g in d.groupby('run') if typ=='contact' else [(None,d)]:
            for left,right in [('train','validation'),('validation','test')]:
                assert g[g.split==left].window_end_monotonic_ns.max()<g[g.split==right].window_start_monotonic_ns.min()
                assert g[g.split==left].hold.max()<g[g.split==right].hold.min()
    grid=pd.concat([read('results/free_grid.csv'),read('results/contact_grid.csv')])
    hist=read('results/learning_curves.csv')
    assert len(grid)==144 and grid.trial.is_unique and len(hist)==grid.epochs_run.sum()
    assert set(grid.trial)==set(hist.trial)
    for _,g in grid.groupby('model'):
        assert len(g)==16 and g.selected.sum()==1 and g.fixed_2s.sum()==1
        assert g[g.selected].validation_loss.iloc[0]==g.validation_loss.min()
    for r in grid.itertuples():
        q=hist[hist.trial==r.trial]
        assert len(q)==r.epochs_run and q.epoch.tolist()==list(range(1,len(q)+1))
        assert q.validation_loss.min()>=r.validation_loss-1.01e-6
        assert (root/'results'/'trials'/(r.trial+'.pt')).exists()
    h=read('results/contact_holds.csv')
    m=read('results/contact_metrics.csv')
    cm=read('results/confusion.csv')
    for r in m.query("split=='test' and grain=='hold'").itertuples():
        t=h[(h.trial==r.trial)&(h.split=='test')]
        assert len(t)==120 and t.contact_label.sum()==52 and not t.duplicated(['run','hold']).any()
        assert t.loc[t.predicted_contact==0,'reported_position_mm'].isna().all()
        assert abs((t.predicted_contact==t.contact_label).mean()-r.accuracy)<1e-6
        assert abs((t.true_position_mm-t.position_head_mm).abs().mean()-r.mae_mm)<1e-5
        z=cm[(cm.trial==r.trial)&(cm.grain=='hold')&(cm.split=='test')]
        assert z['count'].sum()==120 and abs(z.loc[z.actual==z.predicted,'count'].sum()/120-r.joint_accuracy)<1e-6
    f=read('results/free_predictions.csv')
    for r in read('results/free_metrics.csv').itertuples():
        t=f[(f.trial==r.trial)&(f.split==r.split)]
        assert len(t)==r.n
        err=t['measured_'+r.target]-t['predicted_'+r.target]
        assert abs((err**2).mean()**.5-r.rmse)<1e-5
    print('Verified 5 source logs, 144 trials,',len(hist),'epochs, selection, test holds, confusion counts and free-space RMSE.')
if __name__=='__main__': verify()
