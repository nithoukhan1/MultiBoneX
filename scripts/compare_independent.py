"""Matched descriptive comparisons on a single development split. No test data."""
from compare_baselines import BASE,read_rows,bootstrap,plt,roc_auc_score
import numpy as np
import json,csv

OUT=BASE/'results'/'independent_attention'
OUT.mkdir(parents=True,exist_ok=True)

def save(name,rows):
    with (OUT/name).open('w',newline='') as f:
        csvout=csv.DictWriter(f,fieldnames=list(rows[0]))
        csvout.writeheader()
        csvout.writerows(rows)

def plot(effects):
    rows=read_rows(BASE/'results/replication_seed41/pooling.csv')
    rows=[r for r in rows if r['model']!='late']
    assert len(rows)==4
    ink='#163449'
    palette=['#0C776F','#AC4819']
    fig,(a,b)=plt.subplots(1,2,figsize=(12,5.2),gridspec_kw={'width_ratios':[1,1.1]})
    fig.subplots_adjust(left=.12,right=.96,top=.71,bottom=.19,wspace=.53)
    fig.text(.04,.89,'Independent regional attention on MultiBoneX V2',fontsize=19,color=ink,weight='bold')
    fig.text(.04,.81,'Validation only    /    1,826 images    /    Mean within-region AUROC in percentage points',fontsize=11,color=ink)
    for ax in (a,b):
        ax.grid(axis='x',color='#e5ebee')
        ax.axvline(0,c='#90a0a6',lw=1)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=5)
    a.set_title('Gain over each comparator',loc='left',color=ink,weight='bold',fontsize=12,pad=15)
    a.set_yticks(range(6),['Late, seed 17','Late, seed 41','Late, mean','Early, seed 17','Early, seed 41','Early, mean'])
    for i,r in enumerate(effects):
        x=r['delta_pp']
        c=ink if i%3==2 else palette[i%3]
        a.plot([r['lower_pp'],r['upper_pp']],[i,i],lw=2,color=c)
        a.scatter(x,i,s=45,c=c,zorder=3)
        a.text(x,i-.23,f'{x:+.2f}',ha='center',color=c,weight='bold',fontsize=9)
    a.set_ylim(5.55,-.7)
    a.set_xlim(-2,4)
    b.set_title('Loss after swapping regional maps',loc='left',color=ink,weight='bold',fontsize=12,pad=15)
    b.set_yticks(range(4),[r['model'].title()+', seed '+r['seed'] for r in rows])
    for i,r in enumerate(rows):
        x=float(r['original_minus_swaps_pp'])
        b.plot([0,x],[i,i],color=palette[i%2],lw=4)
        b.scatter(x,i,s=45,c=palette[i%2],zorder=3)
        b.text(x+.38,i,f'{x:.2f}',va='center',color=palette[i%2],weight='bold')
    b.set_xlim(-.5,14.2)
    b.set_ylim(3.4,-.45)
    fig.text(.04,.06,'Lines on the left show 95% paired family bootstrap intervals. The right panel averages ten map swaps per frozen model.',fontsize=10,color=ink)
    fig.savefig(OUT/'comparison.png',dpi=145)
    plt.close(fig)

def main():
    scores=[]
    models=[]
    jobs=[(17,'04a_late'),(17,'04b_early'),(17,'04e_independent'),
          (41,'05a_late_seed41'),(41,'05b_early_seed41'),(41,'05c_independent_seed41')]
    for seed,name in jobs:
        d=BASE/'artifacts'/f'pilot_seed{seed}'/name
        cfg,report,receipt=[json.loads((d/(f+'.json')).read_text()) for f in ('config','metrics','audit')]
        assert receipt['replayed']==1826 and receipt['winner_changes']==0 and cfg['seed']==seed
        rows=read_rows(d/'validation_predictions.csv')
        ids=[tuple(r[k] for k in ('sha256','region','status','family')) for r in rows]
        if not scores:
            common,match=ids,cfg
            y=np.array([int(r['status']=='positive') for r in rows])
            groups=np.unique([r['family'] for r in rows],return_inverse=True)[1].reshape(-1)
            labels,reg=np.unique([r['region'] for r in rows],return_inverse=True)
            reg=reg.reshape(-1)
        assert common==ids and len(ids)==1826
        assert all(cfg[k]==match[k] for k in ('split_sha256','precision','sampler','weights_sha256',
            'epochs','batch','lr','weight_decay','patience','class_order','ranking_weight','commit'))
        scores.append(np.array([float(r['positive_probability']) for r in rows]))
        m=report['metrics']
        models.append(dict(job=name,seed=seed,arm=cfg['arm'],parameters=cfg['parameters'],best=report['best_epoch'],
            stopped=report['epochs_run'],**{k:m[k] for k in ('macro_region_auroc','overall_auroc','average_precision',
            'joint_accuracy','joint_macro_f1','anatomy_accuracy','anatomy_macro_f1','brier','threshold')},
            **m['validation_threshold'],**m['joint_errors'],seconds=report['seconds'],peak_mib=report['peak_mib']))
    save('models.csv',models)
    auc=np.array([[roc_auc_score(y[reg==j],s[reg==j]) for s in scores] for j in range(11)])
    np.testing.assert_allclose(auc.mean(0),[m['macro_region_auroc'] for m in models])
    draws=bootstrap(y,reg,groups,scores)
    effects=[]
    regions=[dict(region=r,pos=int(y[reg==i].sum()),neg=int((1-y[reg==i]).sum()),
                  **{name:auc[i,k] for k,(_,name) in enumerate(jobs)}) for i,r in enumerate(labels)]
    for idx,arm in enumerate(('late','early')):
        contrasts=np.zeros((3,6))
        for i in (0,1):
            contrasts[i,3*i+2]=1
            contrasts[i,3*i+idx]=-1
        contrasts[2]=contrasts[:2].mean(0)
        vals=100*auc@contrasts.T
        limits=np.quantile(100*draws@contrasts.T,[.025,.975],axis=0)
        for i,seed in enumerate(('17','41','mean')):
            effects.append(dict(independent_minus=arm,seed=seed,delta_pp=vals[:,i].mean(),
                lower_pp=limits[0,i],upper_pp=limits[1,i]))
        for j,r in enumerate(regions):
            r[f'gain_vs_{arm}_pp']=vals[j,2]
            r[f'excluding_region_vs_{arm}_pp']=np.delete(vals[:,2],j).mean()
    save('effects.csv',effects)
    save('regions.csv',regions)
    plot(effects)
if __name__=='__main__':main()
