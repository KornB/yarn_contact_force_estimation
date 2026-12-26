"""Rebuild the paper figures from the exported tables. No ROS or PyTorch needed."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, PercentFormatter

BASE=Path(__file__).resolve().parent
OUT=BASE/'figures'
OUT.mkdir(exist_ok=True)
def read(stem):
    return pd.read_csv(BASE/'results'/(stem+'.csv'))

# The two live channels in the old CSVs are Vout2 and Vout3, in that order.
# Change these two strings to use the instrument numbering in every figure.
V1,V2='Vout1','Vout2'
blue,orange,teal,plum,ink='#1D5794','#C25519','#007B70','#785390','#182F42'
colors=[blue,teal,orange,plum]
sensors=['tip','tip_v1','tip_v2','tip_v1_v2']
labels=['Tip',f'Tip + {V1}',f'Tip + {V2}',f'Tip + {V1} + {V2}']
models=['free']+sensors+['pressure_'+s for s in sensors]
titles=['Free motion']+labels+['P + '+s for s in labels]
predicates=['Residuals only','Pressure and residuals']
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif','DejaVu Serif'],
    'font.size':11,'axes.titlesize':12,'axes.titleweight':'bold','axes.titlelocation':'left',
    'axes.labelcolor':ink,'axes.edgecolor':'#96A3AC','axes.spines.right':False,'axes.spines.top':False,
    'text.color':ink,'xtick.color':ink,'ytick.color':ink,'xtick.direction':'out','ytick.direction':'out',
    'axes.axisbelow':True,'grid.color':'#DFE5EB','grid.linewidth':.65,'legend.frameon':False,
    'lines.linewidth':1.7,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
def save(fig,name):
    for ext in ('pdf','png'):
        fig.savefig(OUT/(name+'.'+ext),dpi=300,bbox_inches='tight',pad_inches=.1,facecolor='white')
    plt.close(fig)
    print(name)
def axes(n,m,w,h):
    return plt.subplots(n,m,figsize=(w,h),layout='constrained',squeeze=False)
def tag(i): return '('+chr(97+i)+')  '
def chosen(df,mode='selected'):
    return df[df[mode].astype(bool)]

def curves():
    c=read('learning_curves')
    g=pd.concat([read('free_grid'),read('contact_grid')])
    fig,ax=axes(3,3,11,8)
    for i,(m,a) in enumerate(zip(models,ax.flat)):
        key=chosen(g[g.model==m]).iloc[0]
        d=c[c.trial==key.trial]
        a.semilogy(d.epoch,d.train_loss,color=blue,label='Training')
        a.semilogy(d.epoch,d.validation_loss,'--',color=orange,label='Validation')
        a.scatter([key.best_epoch],[key.validation_loss],color=orange,edgecolor='white',zorder=5,s=42,label='Selected epoch')
        a.set_title(tag(i)+titles[i]+'  ('+str(int(key.window_s))+' s)',fontsize=10.5)
        a.grid(axis='y',which='both',alpha=.6)
        a.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=5))
        a.set_xlabel('Epoch')
        a.set_ylabel('Scaled MSE' if i==0 else 'Weighted loss')
        a.tick_params(axis='y',which='both',labelsize=9)
    ax[0,0].legend(loc='upper right',bbox_to_anchor=(.9,1.0),fontsize=8,handlelength=1.7)
    save(fig,'01_learning_curves')

def grid():
    g=pd.concat([read('free_grid'),read('contact_grid')])
    fig,ax=axes(3,3,12.4,8.3)
    for i,(m,a) in enumerate(zip(models,ax.flat)):
        s=g[g.model==m]
        p=s.pivot(index=['hidden','learning_rate'],columns='window_s',values='validation_loss').sort_index()
        z=p.to_numpy()
        im=a.imshow(z,cmap='Blues',aspect='auto',vmin=z.min()-.12*np.ptp(z),vmax=z.max())
        a.set_xticks(range(4),['1 s','2 s','3 s','4 s'])
        a.set_yticks(range(4),[f'{h} / {lr:.3f}' for h,lr in p.index],fontsize=9)
        for (r,c),v in np.ndenumerate(z):
            a.text(c,r,f'{v:.4f}' if m=='free' else f'{v:.3f}',va='center',ha='center',
                   fontsize=9,color='white' if im.norm(v)>.62 else ink)
        r,c=np.unravel_index(np.argmin(z),z.shape)
        a.add_patch(Rectangle((c-.48,r-.48),.96,.96,fill=False,lw=2,edgecolor=orange))
        a.set_title(tag(i)+titles[i],fontsize=11)
        if i%3==0: a.set_ylabel('Units / learning rate',fontsize=10)
        a.tick_params(length=0)
    fig.supxlabel('LSTM window duration',fontsize=12)
    save(fig,'02_validation_grid')

def windows():
    g=pd.concat([read('free_grid'),read('contact_grid')])
    fig,ax=axes(1,3,11.6,3.4)
    for i,a in enumerate(ax.flat):
        group=[['free'],sensors,models[5:]][i]
        for j,m in enumerate(group):
            y=g[g.model==m].groupby('window_s').validation_loss.min()
            a.plot(y.index,y.values,marker=['o','s','^','D'][j],color=colors[j],markersize=5,label=labels[j])
        a.set_xticks([1,2,3,4])
        a.set_xlabel('Window (s)')
        a.set_ylabel('Validation MSE' if not i else 'Validation loss')
        a.set_title(tag(i)+(['Free motion']+predicates)[i],fontsize=11)
        a.grid(axis='y')
        a.margins(y=.15)
    fig.legend(*ax[0,1].get_legend_handles_labels(),loc='outside lower center',ncols=4,fontsize=10)
    save(fig,'03_time_windows')

def free_motion():
    d=chosen(read('free_predictions'))
    d=d[d.split=='test'].sort_values('time_s_from_step_1')
    x=d.time_s_from_step_1.to_numpy()-d.time_s_from_step_1.min()
    fig,ax=axes(4,1,10,7.2)
    ax[0,0].step(x,d.pressure_command_bar,where='post',color=teal,lw=1.25)
    ax[0,0].set_ylabel('Command (bar)')
    for i,(col,title) in enumerate(zip(['vout1_V','vout2_V','tip_y_deg'],[V1+' (V)',V2+' (V)','Tip Y (deg)']),1):
        a=ax[i,0]
        a.plot(x,d['measured_'+col],color=blue,lw=1.35,label='Measured')
        a.plot(x,d['predicted_'+col],color=orange,ls='--',lw=1.35,label='Predicted')
        a.set_ylabel(title)
    for a in ax.flat:
        a.set_xlim(0,x.max())
        a.grid(axis='y')
    ax[0,0].set_title('Free motion on held-out pressure commands')
    ax[1,0].legend(ncols=2,loc='upper right',bbox_to_anchor=(1,1.31),fontsize=9)
    ax[-1,0].set_xlabel('Time from first test prediction (s)')
    save(fig,'04_free_space_prediction')

def outcomes(mode):
    d=chosen(read('contact_metrics'),mode)
    d=d[(d.split=='test')&(d.grain=='hold')].set_index('model')
    fig,ax=axes(1,3,12.5,3.75)
    for i,(a,col,title) in enumerate(zip(ax.flat,['accuracy','joint_accuracy','mae_mm'],
               ['Detection accuracy','Detection and location accuracy','Position MAE (mm)'])):
        for j,group in enumerate([sensors,models[5:]]):
            v=d.loc[group,col].to_numpy()
            y=np.arange(4)+(.19 if j else -.19)
            a.barh(y,v,height=.33,color=[blue,orange][j],label=predicates[j])
            for pos,value in zip(y,v):
                a.text(value+.016*(1 if i<2 else d[col].max()),pos,f'{value:.1%}' if i<2 else f'{value:.2f}',va='center',fontsize=8)
        a.set_yticks(range(4),labels if i==0 else ['']*4)
        a.invert_yaxis();a.grid(axis='x')
        a.set_title(tag(i)+title,fontsize=10.5)
        if i<2:
            a.set_xlim(0,1.22);a.set_xticks(np.arange(0,1.01,.25));a.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        else: a.set_xlim(0,d[col].max()*1.22)
    ax[0,1].legend(loc='upper center',bbox_to_anchor=(.5,-.1),ncols=2,fontsize=10)
    save(fig,'05_contact_ablation_'+mode)

def confusion():
    d=chosen(read('confusion'))
    d=d[(d.split=='test')&(d.grain=='hold')]
    fig,ax=axes(2,4,12.2,5.9)
    order=['outside_or_free','5/8','6/8','tip']
    for i,(a,m) in enumerate(zip(ax.flat,models[1:])):
        tab=d[d.model==m].pivot(index='actual',columns='predicted',values='count').loc[order,order].to_numpy()
        frac=tab/tab.sum(1,keepdims=True)
        a.imshow(frac,cmap='Blues',vmin=0,vmax=1)
        for (r,c),v in np.ndenumerate(tab):
            a.text(c,r,str(v),color='white' if frac[r,c]>.6 else ink,va='center',ha='center')
        a.set_xticks(range(4),['Neg.','5/8','6/8','Tip'])
        a.set_yticks(range(4),['Neg.','5/8','6/8','Tip'])
        a.tick_params(length=0,labelsize=9)
        a.set_title(tag(i)+titles[i+1],fontsize=10)
    fig.supxlabel('Predicted class',fontsize=12);fig.supylabel('Reference class',fontsize=12)
    save(fig,'06_hold_confusion')

def positions():
    d=chosen(read('contact_holds'))
    d=d[(d.split=='test')&(d.contact_label==1)]
    fig,ax=axes(2,4,12.6,6.1)
    for i,(a,m) in enumerate(zip(ax.flat,models[1:])):
        for j,pos in enumerate(['5/8','6/8','tip']):
            sub=d[(d.model==m)&(d.placement==pos)]
            a.axhline(sub.true_position_mm.iloc[0],ls=':',color=colors[j],alpha=.65,lw=1)
            for flag in [0,1]:
                q=sub[sub.predicted_contact==flag]
                a.scatter(q.pressure_command_bar,q.position_head_mm,color=colors[j],s=19,alpha=.82,
                          marker=['o','s','^'][j] if flag else 'x',linewidths=.8)
        a.set_title(tag(i)+titles[i+1],fontsize=10)
        a.set_ylim(42,72);a.set_yticks([43.75,52.5,60,70]);a.set_xlim(-.05,1.55);a.set_xticks([0,.5,1,1.5])
        a.tick_params(labelsize=9);a.grid(axis='x')
    fig.supxlabel('Command pressure (bar)',fontsize=11)
    fig.supylabel('Position head, mm from base',fontsize=11)
    handles=[Line2D([],[],marker=m,ls='',color=c,label=l) for m,c,l in zip(['o','s','^','x'],colors[:3]+[ink],['5/8','6/8','Tip','Missed detection'])]
    fig.legend(handles=handles,loc='outside upper center',ncols=4)
    save(fig,'07_contact_positions')

def residuals():
    d=read('late_hold_inputs')
    fig,ax=axes(2,3,12.3,6.6)
    specs=[('vout1_V',V1+' (V)'),('vout2_V',V2+' (V)'),('tip_y_deg','Tip Y (deg)')]
    for i,(key,label) in enumerate(specs):
        for row,field in enumerate(['measured','residual']):
            a=ax[row,i]
            if row: a.axhline(0,color=ink,lw=1,zorder=1)
            for place,name,c,marker in zip(['free','4/8','5/8','6/8','tip'],
                    ['Free space','4/8','5/8','6/8','Tip'],['#71777B',blue,teal,plum,orange],['o','x','s','D','^']):
                u=d[d.placement==place]
                a.scatter(u.pressure_command_bar,u[field+'_'+key],color=c,label=name,marker=marker,
                          s=13,alpha=.64,linewidths=.8,zorder=2)
            a.set_title(tag(3*row+i)+field.capitalize()+' '+label,fontsize=11)
            a.grid(axis='y');a.set_xlim(-.04,1.54);a.set_xticks([0,.3,.6,.9,1.2,1.5])
    fig.legend(*ax[0,0].get_legend_handles_labels(),loc='outside upper center',ncols=5,markerscale=1.6)
    fig.supxlabel('Command pressure (bar)',fontsize=12)
    save(fig,'08_measured_and_residual_inputs')

if __name__=='__main__':
    curves();grid();windows();free_motion();outcomes('selected');outcomes('fixed_2s');confusion();positions();residuals()
