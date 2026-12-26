"""Select on validation loss. Report the selected and pre-specified 2 s models on test."""
from search import *
from contact_point_lstm.train_length_contact_bending import placement_classes
torch.set_num_threads(1)
anchors=np.array([.25,.5,1.])
names=['outside_or_free','5/8','6/8','tip']
targets=['vout1_V','vout2_V','tip_y_deg']

def scores(z):
    y=z.contact_label.to_numpy(bool)
    detect=z.contact_score.to_numpy()>=.5
    true=placement_classes(y,z.position_label.fillna(0).to_numpy(),anchors)
    pred=placement_classes(detect,z.position_estimate.to_numpy(),anchors)
    cm=np.zeros((4,4),int)
    np.add.at(cm,(true,pred),1)
    error=35*(z.position_estimate-z.position_label).to_numpy()[y]
    out=dict(n=len(y),positive_n=int(y.sum()),accuracy=np.mean(y==detect),
          recall=detect[y].mean(),specificity=1.-detect[~y].mean(),
          precision=y[detect].mean() if detect.any() else np.nan,
          f1=2*(y&detect).sum()/(y.sum()+detect.sum()),
          joint_accuracy=np.mean(true==pred),mae_mm=np.abs(error).mean(),
          rmse_mm=np.sqrt(np.mean(error**2)))
    return out,cm

def physical(z):
    z=z.copy()
    z['true_position_mm']=35+35*z.position_label
    z['position_head_mm']=35+35*z.position_estimate
    z['predicted_contact']=(z.contact_score>=.5).astype(int)
    z['reported_position_mm']=z.position_head_mm.where(z.predicted_contact==1)
    return z

def save(rows,file):
    pd.DataFrame(rows).to_csv(RESULTS/(file+'.csv'),index=False)

def main():
    grid=[]; histories=[]; jobs={}
    for j in trials():
        key=name(j);jobs[key]=j
        model,sec,hidden,lr,seed=j
        history=pd.read_csv(RUNS/(key+'.csv'))
        checkpoint=torch.load(RUNS/(key+'.pt'),map_location='cpu',weights_only=True)
        epoch=checkpoint['best_epoch']
        info=dict(trial=key,model=model,window_s=sec,sequence_samples=sec*20+1,hidden=hidden,
                  learning_rate=lr,seed=seed,batch_size=128,best_epoch=epoch,epochs_run=len(history))
        assert tuple(checkpoint['job'])==j and history.validation_loss.iloc[epoch-1]<=history.validation_loss.min()+1.01e-6
        histories.append(history.assign(**info))
        grid.append({**info,'train_loss':history.train_loss.iloc[epoch-1],'validation_loss':history.validation_loss.iloc[epoch-1]})
    g=pd.DataFrame(grid)
    g['selected']=g.groupby('model').validation_loss.rank(method='first')==1
    g['fixed_2s']=(g.window_s==2)&(g.learning_rate==.001)&(g.hidden==np.where(g.model=='free',24,32))
    assert g.selected.sum()==g.fixed_2s.sum()==len(FEATURES)
    pd.concat(histories,ignore_index=True).to_csv(RESULTS/'learning_curves.csv',index=False)
    free_scores=[]; contact_scores=[]; matrix=[]
    free_preds=[]; contact_preds=[]; hold_preds=[]
    for i,r in g.iterrows():
        job=jobs[r.trial]
        table,X,Y,net,predict,loss,meta,tr,va,te=arrays(job)
        cp=torch.load(RUNS/(r.trial+'.pt'),map_location='cpu',weights_only=True)
        net.load_state_dict(cp['state']); net.eval()
        assert cp['meta']['columns']==meta['columns']
        g.loc[i,'parameters']=sum(v.numel() for v in net.parameters())
        chosen=r.selected or r.fixed_2s
        info=dict(trial=r.trial,model=r.model,selected=r.selected,fixed_2s=r.fixed_2s)
        for split,idx in [('validation',va),('train',tr),('test',te)]:
            if not chosen and split!='validation': continue
            with torch.inference_mode():
                z=torch.cat([predict(b) for b in X[idx].split(256)])
                value=float(loss(z,Y[idx]))
            if split=='validation':
                np.testing.assert_allclose(value,r.validation_loss,atol=2e-6)
            d=table.iloc[idx].copy()
            d['window_start_monotonic_ns']=d.window_end_monotonic_ns-int(r.window_s*1e9)
            if r.model=='free':
                y=Y[idx].numpy()*meta['target_sd']+meta['baseline']
                predicted=z.numpy()*meta['target_sd']+meta['baseline']
                for k,col in enumerate(targets):
                    d['measured_'+col]=y[:,k]
                    d['predicted_'+col]=predicted[:,k]
                    err=y[:,k]-predicted[:,k]
                    d['residual_'+col]=err
                    metrics=dict(mae=np.mean(abs(err)),rmse=np.sqrt(np.mean(err**2)),
                                 r2=1-np.sum(err**2)/np.sum((y[:,k]-y[:,k].mean())**2))
                    if split=='validation':
                        for label,v in metrics.items(): g.loc[i,'val_'+col+'_'+label]=v
                    if chosen: free_scores.append(dict(**info,split=split,target=col,n=len(err),**metrics))
                if chosen: free_preds.append(d.assign(**info))
            else:
                d['contact_score']=z[:,0].sigmoid().numpy()
                d['position_estimate']=z[:,1].numpy()
                holds=d.groupby(['run','placement','split','hold'],as_index=False)[
                     ['pressure_command_bar','contact_label','physical_threshold_label','position_label',
                      'contact_score','position_estimate']].median()
                for grain,frame in [('window',d),('hold',holds)]:
                    metrics,cm=scores(frame)
                    if split=='validation' and grain=='hold':
                        for label,v in metrics.items(): g.loc[i,'val_hold_'+label]=v
                    if chosen:
                        contact_scores.append(dict(**info,split=split,grain=grain,**metrics))
                        for (a,b),count in np.ndenumerate(cm):
                            matrix.append(dict(**info,split=split,grain=grain,actual=names[a],predicted=names[b],count=count))
                if chosen:
                    cols=['run','placement','split','hold','window_end_id','time_s','window_start_monotonic_ns',
                        'window_end_monotonic_ns','pressure_command_bar','contact_label','physical_threshold_label',
                        'position_label','contact_score','position_estimate']
                    contact_preds.append(physical(d[cols]).assign(**info))
                    hold_preds.append(physical(holds).assign(**info))
    g['parameters']=g.parameters.astype(int)
    for task,sub in [('free',g[g.model=='free']),('contact',g[g.model!='free'])]:
        sub.dropna(axis=1,how='all').to_csv(RESULTS/(task+'_grid.csv'),index=False)
    save(matrix,'confusion');save(contact_scores,'contact_metrics');save(free_scores,'free_metrics')
    for file,frames in [('free_predictions',free_preds),('contact_windows',contact_preds),('contact_holds',hold_preds)]:
        pd.concat(frames,ignore_index=True).to_csv(RESULTS/(file+'.csv'),index=False,float_format='%.9g')
    print(g[g.selected].iloc[:,:13].to_string(index=False))
    print(pd.DataFrame(contact_scores).query("split=='test' and grain=='hold'").to_string(index=False))
    print(pd.DataFrame(free_scores).query("split=='test'").to_string(index=False))

if __name__=='__main__': main()
