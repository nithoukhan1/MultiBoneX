"""Analyze 03/04 pilot learning curves and seed-17 paired validation differences."""
from pathlib import Path
import csv, json
import numpy as np
from compare_baselines import BASE, bootstrap, read_rows, plt

OUT=BASE/'results'/'pilot_seed17'
OUT.mkdir(parents=True,exist_ok=True)
LABELS=['22 classes + CBAM','Plain 22 classes','Direct binary','Late anatomy','Early anatomy',
        'Late + ranking','Early + ranking','Independent attention']

def write(name,rows):
    with (OUT/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def replay(h,patience):
    best=-1.
    last=0
    for x in h:
        if x['macro_region_auroc']>best:
            best=x['macro_region_auroc']
            last=x['epoch']
        if x['epoch']-last>=patience:
            return x['epoch'],last,best
    return None,last,best

def plot(table,h):
    fg='#173046'
    green='#00766E'
    orange='#BE5017'
    gray='#596E80'
    fig=plt.figure(figsize=(12,6.5),facecolor='white')
    fig.text(.045,.925,'All eight runs stopped before the 35-epoch limit',fontsize=20,weight='bold',color=fg)
    fig.text(.045,.865,'MultiBoneX V2   /   Seed 17   /   Best checkpoint by validation AUROC averaged across 11 regions',fontsize=11,color=gray)
    a=fig.add_axes([.203,.16,.346,.593])
    a.set_xlim(0,36)
    a.set_ylim(7.65,-.65)
    a.set_yticks(range(8),LABELS,fontsize=10)
    a.set_xticks(np.arange(0,36,5))
    a.tick_params(length=0,pad=8)
    a.set_xlabel('Epoch',color=gray)
    a.axvline(35,color=gray,lw=1.3,ls='--')
    a.axhspan(5.55,6.45,color='#EAF5F1')
    a.axhline(2.5,color='#d3dfe4',lw=1)
    a.grid(axis='x',color='#E6EDF1',lw=.8)
    for i,r in enumerate(table):
        start,end=r['best'],r['stopped']
        a.plot([start,end],[i,i],color='#9AB4BD',lw=2)
        for x,c,dx in [(start,green,-1.7),(end,orange,1.7)]:
            a.scatter(x,i,color=c,s=48,zorder=4)
            a.text(x+dx,i,str(x),color=c,ha='center',va='center',fontsize=10,weight='bold')
    a.set_title('Best epoch',loc='left',color=green,fontsize=12,weight='bold',pad=13)
    a.set_title('Stopped',loc='right',color=orange,fontsize=12,weight='bold',pad=13)
    fig.text(.622,.79,'Early anatomy + ranking',fontsize=12,color=fg,weight='bold')
    for y0,key,title,color in [(.528,'macro_region_auroc','Mean regional AUROC',green),(.183,'validation_loss','Validation loss',orange)]:
        ax=fig.add_axes([.665,y0,.298,.20])
        ax.axvspan(18,25,color='#EAF5F1')
        v=[x[key] for x in h]
        ax.plot(np.arange(1,26),v,color=color,lw=2)
        ax.scatter(18,v[17],color=green,s=54,zorder=4)
        ax.scatter(25,v[24],color=orange,s=54,zorder=4)
        ax.set_xticks([1,5,10,15,18,25])
        ax.set_xlim(.5,25.6)
        ax.set_title(title,loc='left',fontsize=10,pad=5,color=gray)
        ax.grid(axis='y',color='#DFE9ED')
        ax.tick_params(length=0,pad=5,labelsize=9)
    for ax in fig.axes:
        ax.spines[['top','right','left','bottom']].set_visible(False)
    fig.text(.045,.04,'The shaded interval covers seven epochs without a new best AUROC. The checkpoint at epoch 18 was retained.',color=gray,fontsize=10)
    fig.savefig(OUT/'epochs.png',dpi=145)

def run():
    dirs=sorted((BASE/'artifacts/baselines').glob('03*'))+sorted((BASE/'artifacts/pilot_seed17').glob('04*'))
    assert len(dirs)==8
    table=[]
    scores=[]
    regional=[]
    for i,d in enumerate(dirs):
        rows=read_rows(d/'validation_predictions.csv')
        ids=[r['sha256'] for r in rows]
        if i==0:
            common=ids
            y=np.array([int(r['status']=='positive') for r in rows])
            groups=np.unique([r['family'] for r in rows],return_inverse=True)[1].reshape(-1)
            reg,region=np.unique([r['region'] for r in rows],return_inverse=True)
            region=region.reshape(-1)
        assert ids==common
        scores.append(np.array([float(r['positive_probability']) for r in rows]))
        m=json.loads((d/'metrics.json').read_text())
        h=json.loads((d/'history.json').read_text())
        best,stop=m['best_epoch'],m['epochs_run']
        assert (stop,best)==replay(h,7)[:2]
        x=m['metrics']
        perf=x['validation_threshold']
        stop5,best5,auc5=replay(h,5)
        table.append(dict(job=d.name,model=LABELS[i],best=best,stopped=stop,macro_auc=x['macro_region_auroc'],
                     overall_auc=x['overall_auroc'],joint_accuracy=x.get('joint_accuracy'),joint_f1=x.get('joint_macro_f1'),
                     sensitivity=perf['sensitivity'],specificity=perf['specificity'],threshold=x['threshold'],
                     min_val_loss_epoch=min(h,key=lambda r:r['validation_loss'])['epoch'],
                     train_loss_best=h[best-1]['train_loss'],train_loss_final=h[-1]['train_loss'],
                     val_loss_best=h[best-1]['validation_loss'],val_loss_final=h[-1]['validation_loss'],
                     auc_final=h[-1]['macro_region_auroc'],stop_if_patience5=stop5,auc_if_patience5=auc5))
        if i==6:full=h
        regional.append(x['regional_auroc'])
        print(d.name,best,stop,'patience5 would stop at',stop5,'best',best5,'AUC',round(auc5,5),'wrist',x['regional_auroc']['Wrist'])
    write('models.csv',table)
    write('regions.csv',[dict(region=r,pos=int(y[region==i].sum()),neg=int((1-y[region==i]).sum()),**{row['job']:v[r] for row,v in zip(table,regional)}) for i,r in enumerate(reg)])
    draws=bootstrap(y,region,groups,scores)
    vals=np.array([x['macro_auc'] for x in table])
    pairs=[]
    for title,contrast in [('Early minus late',{4:1,3:-1}),('Ranking for late',{5:1,3:-1}),('Ranking for early',{6:1,4:-1}),
                           ('Early minus late with ranking',{6:1,5:-1}),('Interaction',{6:1,4:-1,5:-1,3:1}),
                           ('Early minus independent',{4:1,7:-1}),('Full minus independent',{6:1,7:-1}),
                           ('Full minus CBAM',{6:1,0:-1}),('Full minus plain',{6:1,1:-1})]:
        c=np.array([contrast.get(i,0) for i in range(8)])
        lo,hi=np.quantile(draws@c,[.025,.975])
        pairs.append(dict(comparison=title,delta=vals@c,lo95=lo,hi95=hi))
        print(title,*(round(a*100,3) for a in (vals@c,lo,hi)))
    write('contrasts.csv',pairs)
    plot(table,full)
if __name__=='__main__':run()
