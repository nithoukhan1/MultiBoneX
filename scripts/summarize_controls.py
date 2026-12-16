"""Review all four architectures. Build a local candidate register without accessing test images."""
from pathlib import Path
import hashlib,json
import numpy as np
from compare_capacity import BASE, WIDE_JOBS, JOBS, CBAM_JOBS, write, read_rows, plt
from compare_baselines import bootstrap

OUT=BASE/'results'/'wide'
ARMS=['wide','shared','cbam22','independent']
NAMES=['Wide shared scorer','Averaged maps','EfficientNet-B3 + CBAM','Independent attention']

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):
            h.update(block)
    return h.hexdigest()

def summarize():
    scores,rows,register=[],[],[]
    for arm,jobs in zip(ARMS,[WIDE_JOBS[::2],JOBS[::2],CBAM_JOBS[::2],WIDE_JOBS[1::2]]):
        for seed,job in jobs:
            d=BASE/'artifacts'/f'pilot_seed{seed}'/job
            cfg,m,receipt,checks,history=[json.loads((d/(n+'.json')).read_text()) for n in
                ('config','metrics','audit','checksums','history')]
            assert cfg['seed']==seed and cfg['arm']==arm and cfg['test_size']==0
            assert receipt['replayed']==1826 and receipt['winner_changes']==0
            for key,expected in checks.items():assert digest(d/key)==expected
            prediction=read_rows(d/'validation_predictions.csv')
            ids=[tuple(p[c] for c in ('sha256','family','region','status')) for p in prediction]
            if not scores:
                ref,split=ids,cfg['split_sha256']
                groups=np.unique([p['family'] for p in prediction],return_inverse=True)[1].reshape(-1)
                region=np.unique([p['region'] for p in prediction],return_inverse=True)[1].reshape(-1)
                y=np.array([int(p['status']=='positive') for p in prediction])
            assert ids==ref and cfg['split_sha256']==split
            scores.append(np.array([float(p['positive_probability']) for p in prediction]))
            x=m['metrics']
            register.append(dict(job=job,seed=seed,arm=arm,training_commit=cfg['commit'],
                split_sha256=split,checkpoint=str((d/'best.pt').relative_to(BASE).as_posix()),
                best_sha256=checks['best.pt'],predictions_sha256=checks['validation_predictions.csv'],
                threshold=x['threshold'],epoch=m['best_epoch']))
            rows.append(dict(arm=arm,seed=seed,auc=x['macro_region_auroc'],f1=x['joint_macro_f1'],
                accuracy=x['joint_accuracy'],brier=x['brier'],epochs=m['epochs_run'],minutes=m['seconds']/60,
                common17=max(ep['macro_region_auroc'] for ep in history[:17])))
    # Re-use of checkpoints is a proposed future decision, never automatic test access.
    candidate=BASE/'artifacts'/'phase08_review'
    candidate.mkdir(exist_ok=True,parents=True)
    write(candidate,'candidate_checkpoints.csv',register)
    print('Private candidate register',len(register),'verified checkpoints',digest(candidate/'candidate_checkpoints.csv'))
    summary=[]
    for arm in ARMS:
        subset=[r for r in rows if r['arm']==arm]
        assert len(subset)==3 and min(r['epochs'] for r in subset)>=17
        summary.append(dict(arm=arm,**{key:np.mean([r[key] for r in subset]) for key in list(rows[0])[2:]}))
    write(OUT,'four_models.csv',summary)
    draws=bootstrap(y,region,groups,scores).reshape(-1,4,3).mean(axis=2)
    diff=100*(draws[:,3,None]-draws[:,:3])
    estimates=[]
    for i,comp in enumerate(['wide','capacity','matched_cbam']):
        lo,hi=np.quantile(diff[:,i],[.025,.975])
        lo_adj,hi_adj=np.quantile(diff[:,i],[.025/3,1-.025/3])
        delta=100*(summary[3]['auc']-summary[i]['auc'])
        prev=read_rows(BASE/'results'/comp/'effects.csv')[-1]
        np.testing.assert_allclose([delta,lo,hi],[float(prev[k]) for k in ['delta_pp','lo95_pp','hi95_pp']],atol=1e-10)
        estimates.append(dict(comparator=ARMS[i],delta_pp=delta,lo95_pp=lo,hi95_pp=hi,
            lo_bonferroni_pp=lo_adj,hi_bonferroni_pp=hi_adj,common17_delta_pp=100*(summary[3]['common17']-summary[i]['common17'])))
    write(OUT,'all_contrasts.csv',estimates)
    return summary,estimates

def plot(rows,estimates):
    ink='#163449'
    teal='#0A766E'
    grey='#526778'
    fig=plt.figure(figsize=(11.6,5.7))
    fig.text(.04,.90,'How much does regional attention help?',color=ink,fontsize=19,weight='bold')
    fig.text(.04,.83,'MultiBoneX V2    /    1,826 validation images    /    Three training seeds on the same split',color=grey,fontsize=11)
    fig.text(.04,.72,'Comparator',color=ink,fontsize=11,weight='bold')
    fig.text(.31,.72,'AUROC',color=ink,fontsize=11,weight='bold',ha='center')
    fig.text(.595,.72,'Independent minus comparator',ha='center',color=ink,fontsize=11,weight='bold')
    fig.text(.896,.72,'Gain and 95% interval',color=ink,fontsize=10,weight='bold',ha='center')
    a=fig.add_axes([.38,.255,.402,.405])
    a.axvline(0,c='#8293a0',lw=1.2)
    a.set_xlim(-1.65,3.35)
    a.set_ylim(2.5,-.5)
    a.set_yticks([])
    a.set_xticks([-1,0,1,2,3])
    a.tick_params(length=0,pad=6,labelcolor=grey)
    a.spines[:].set_visible(False)
    a.grid(axis='x',color='#e0e9ee')
    a.set_xlabel('AUROC percentage points',color=grey)
    for i,r in enumerate(estimates):
        y=.255+.405*(2.5-i)/3
        c=teal if i!=2 else '#AC4819'
        fig.text(.04,y,NAMES[i],va='center',color=ink,fontsize=11)
        fig.text(.31,y,format(rows[i]['auc'],'.2%'),ha='center',va='center',color=ink,fontsize=11)
        a.plot([r['lo95_pp'],r['hi95_pp']],[i,i],c=c,lw=2.6)
        a.scatter(r['delta_pp'],i,color=c,s=76,zorder=4)
        fig.text(.896,y,f"{r['delta_pp']:+.2f}  [{r['lo95_pp']:+.2f}, {r['hi95_pp']:+.2f}]",ha='center',va='center',fontsize=10,color=c,weight='bold')
    fig.text(.04,.125,f"Independent regional attention averaged {rows[3]['auc']:.2%} AUROC across the 11 body regions.",color=ink,fontsize=11,weight='bold')
    fig.text(.04,.055,'Intervals resample image families for fixed checkpoints. They exclude uncertainty from training and model selection.',color=grey,fontsize=10)
    fig.savefig(OUT/'overview.png',dpi=145)
    plt.close(fig)
if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    plot(*summarize())
