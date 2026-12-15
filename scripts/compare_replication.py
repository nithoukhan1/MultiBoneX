"""Seed-paired development results, uncertainty and regional influence on the fixed split."""
import csv,json
import numpy as np
from compare_baselines import BASE,bootstrap,read_rows,plt,roc_auc_score

OUT=BASE/'results'/'replication_seed41'
OUT.mkdir(parents=True,exist_ok=True)
def write(file,rows):
    with (OUT/file).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def plot(rows,regions):
    fig,(a,b)=plt.subplots(1,2,figsize=(11,5.6),gridspec_kw={'width_ratios':[1,1.15]})
    fig.subplots_adjust(left=.10,right=.96,top=.72,bottom=.20,wspace=.47)
    ink='#173046'
    fig.text(.04,.91,'The early-conditioning gain changed direction',color=ink,fontsize=19,weight='bold')
    fig.text(.04,.84,'MultiBoneX V2 validation   /   Early minus late conditioning   /   AUROC percentage points',color=ink,fontsize=11)
    colors=['#00766E','#BE5017',ink]
    for ax in (a,b):
        ax.grid(axis='x',color='#e7ecf1')
        ax.axvline(0,color='#7f919e',lw=1)
        ax.spines[['top','right','left','bottom']].set_visible(False)
        ax.tick_params(length=0,pad=6)
    a.set_title('Mean over 11 regions and 95% interval',color=ink,fontsize=11,loc='left',pad=14)
    for j,r in enumerate(rows):
        x=r['delta_pp']
        a.plot([r['lower_pp'],r['upper_pp']],[j,j],lw=2,color=colors[j])
        a.scatter(x,j,s=62,c=colors[j],zorder=4)
        a.text(x,j-.24,f'{x:+.2f}',ha='center',color=colors[j],weight='bold')
    a.set_yticks(range(3),['Seed 17','Seed 41','Mean'])
    a.set_ylim(2.50,-.70)
    a.set_xlim(-3,3)
    a.axvline(2,ls='--',lw=1,color='#667780')
    a.text(2,2.45,'Target',ha='center',color='#526578',fontsize=9)
    b.set_title('Regional differences by training seed',color=ink,fontsize=11,loc='left',pad=14)
    for j,r in enumerate(regions):
        b.plot([r['delta17_pp'],r['delta41_pp']],[j,j],color='#adb9c0',lw=1.5)
    for i,seed in enumerate((17,41)):
        b.scatter([r[f'delta{seed}_pp'] for r in regions],range(11),color=colors[i],s=30,label=f'Seed {seed}',zorder=3)
    b.set_yticks(range(11),[r['region'].removeprefix('Leg').title()+'  ('+str(r['n'])+')' for r in regions],fontsize=9)
    b.invert_yaxis()
    b.legend(loc='lower left',ncol=2,frameon=False,bbox_to_anchor=(0,-.27))
    fig.text(.04,.035,'Intervals resample image families on one split. They exclude variation from retraining. Regional counts are shown in parentheses.',fontsize=9,color=ink)
    fig.savefig(OUT/'replication.png',dpi=150)
    plt.close(fig)

def main():
    models=[]
    scores=[]
    jobs=[(17,'04a_late'),(17,'04b_early'),(41,'05a_late_seed41'),(41,'05b_early_seed41')]
    for seed,name in jobs:
        d=BASE/'artifacts'/f'pilot_seed{seed}'/name
        rows=read_rows(d/'validation_predictions.csv')
        ids=[tuple(r[k] for k in ('sha256','family','region','status')) for r in rows]
        cfg=json.loads((d/'config.json').read_text())
        if not models:
            common=ids
            match=cfg
            y=np.array([int(r['status']=='positive') for r in rows])
            groups=np.unique([r['family'] for r in rows],return_inverse=True)[1].reshape(-1)
            labels,reg=np.unique([r['region'] for r in rows],return_inverse=True)
            reg=reg.reshape(-1)
        assert ids==common and len(rows)==1826
        assert all(cfg[k]==match[k] for k in ('parameters','split_sha256','precision','sampler','weights_sha256',
            'epochs','batch','lr','weight_decay','patience','class_order','ranking_weight','commit'))
        m=json.loads((d/'metrics.json').read_text())
        x=m['metrics']
        s=np.array([float(r['positive_probability']) for r in rows])
        scores.append(s)
        models.append(dict(job=name,seed=seed,arm=m['arm'],best=m['best_epoch'],stopped=m['epochs_run'],
            **{k:x[k] for k in ('macro_region_auroc','overall_auroc','average_precision','joint_accuracy',
                'joint_macro_f1','anatomy_accuracy','anatomy_macro_f1','brier','threshold')},
            **x['validation_threshold'],**x['joint_errors'],seconds=m['seconds'],peak_mib=m['peak_mib']))
    write('models.csv',models)
    auc=np.array([[roc_auc_score(y[reg==j],s[reg==j]) for s in scores] for j in range(11)])
    np.testing.assert_allclose(auc.mean(0),[m['macro_region_auroc'] for m in models])
    contrasts=np.array([[-1,1,0,0],[0,0,-1,1],[-.5,.5,-.5,.5]])
    effects=100*auc@contrasts.T
    draws=100*bootstrap(y,reg,groups,scores)@contrasts.T
    results=[]
    for i,seed in enumerate(['17','41','mean']):
        lo,hi=np.quantile(draws[:,i],[.025,.975])
        results.append(dict(seed=seed,delta_pp=effects[:,i].mean(),lower_pp=lo,upper_pp=hi))
    write('effects.csv',results)
    regional=[dict(region=r,n=int((reg==j).sum()),positive=int(y[reg==j].sum()),negative=int((1-y[reg==j]).sum()),
                   **{name:auc[j,k] for k,(_,name) in enumerate(jobs)},delta17_pp=effects[j,0],delta41_pp=effects[j,1],
                   mean_pp=effects[j,2],mean_excluding_region_pp=np.delete(effects[:,2],j).mean()) for j,r in enumerate(labels)]
    write('regions.csv',regional)
    plot(results,regional)

if __name__=='__main__': main()
