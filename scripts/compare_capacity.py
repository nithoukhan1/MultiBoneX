"""Phases 06 to 08. Fixed cross-seed contrasts on the common validation split."""
import csv,json
import numpy as np
from compare_baselines import BASE,read_rows,bootstrap,roc_auc_score,plt

OUT=BASE/'results'/'capacity'
JOBS=[(17,'06a_shared_seed17'),(17,'04e_independent'),(41,'06b_shared_seed41'),
      (41,'05c_independent_seed41'),(73,'06d_shared_seed73'),(73,'06c_independent_seed73')]
CBAM_JOBS=[(17,'07a_cbam22_seed17'),(17,'04e_independent'),(41,'07b_cbam22_seed41'),
           (41,'05c_independent_seed41'),(73,'07c_cbam22_seed73'),(73,'06c_independent_seed73')]
WIDE_JOBS=[(17,'08a_wide_seed17'),(17,'04e_independent'),(41,'08b_wide_seed41'),
           (41,'05c_independent_seed41'),(73,'08c_wide_seed73'),(73,'06c_independent_seed73')]

def write(out,name,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def plot(effects,regions,out,control):
    ink='#163449'
    teal='#0C776F'
    rust='#AB4917'
    fig,(a,b)=plt.subplots(1,2,figsize=(11.8,5.7),gridspec_kw={'width_ratios':[1,1.12]})
    fig.subplots_adjust(left=.1,right=.945,top=.72,bottom=.19,wspace=.58)
    title={'wide':'Independent regional attention versus one wide shared scorer',
           'cbam22':'Regional attention and CBAM gave similar average scores',
           'shared':'Independent attention led the shared map on all three seeds'}[control]
    comparator={'wide':'wide shared','cbam22':'CBAM','shared':'shared'}[control]
    fig.text(.04,.90,title,fontsize=17,color=ink,weight='bold')
    fig.text(.04,.83,f'MultiBoneX V2 validation    /    Independent minus {comparator} AUROC, percentage points    /    1,826 images',fontsize=11,color=ink)
    for ax in (a,b):
        ax.grid(axis='x',color='#e5ebee')
        ax.axvline(0,c='#90a0a6',lw=1)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=5)
    a.set_title('Mean over 11 regions and 95% interval',loc='left',color=ink,weight='bold',fontsize=11,pad=14)
    a.set_yticks(range(4),['Seed 17','Seed 41','Seed 73','Mean'])
    for i,r in enumerate(effects):
        c=ink if i==3 else teal
        x=r['delta_pp']
        a.plot([r['lo95_pp'],r['hi95_pp']],[i,i],lw=2,color=c)
        a.scatter(x,i,s=52,c=c,zorder=3)
        a.text(x,i-.20,f'{x:+.2f}',ha='center',color=c,weight='bold',fontsize=10)
    a.set_ylim(3.45,-.65)
    b.set_title('Mean by region (validation images)',loc='left',color=ink,weight='bold',fontsize=11,pad=14)
    regions=sorted(regions,key=lambda r:-r['mean_pp'])
    b.set_yticks(range(11),[r['region'].removeprefix('Leg').title()+' ('+str(r['n'])+')' for r in regions],fontsize=9)
    for i,r in enumerate(regions):
        x=r['mean_pp']
        c=teal if x>=0 else rust
        b.plot([0,x],[i,i],color=c,lw=3)
        b.scatter(x,i,s=32,c=c,zorder=3)
        b.text(x+.16 if x>=0 else x-.16,i,f'{x:+.2f}',va='center',ha='left' if x>=0 else 'right',color=c,fontsize=9)
    b.set_xlim(min(-1.5,min(r['mean_pp'] for r in regions)-1.3),max(r['mean_pp'] for r in regions)+1.5)
    b.invert_yaxis()
    fig.text(.04,.06,'Paired bootstrap over image families on one split. Intervals exclude retraining and checkpoint selection. Regional results are exploratory.',fontsize=9,color=ink)
    fig.savefig(out/'comparison.png',dpi=145)
    plt.close(fig)

def joint_check(y,groups,winners,models,save):
    """Full-label paired draws for the secondary 22-class endpoints."""
    def stats(w):
        n=np.bincount(y,weights=w,minlength=22)
        if not n.all():return None
        vals=[]
        for pred in winners:
            hits=np.bincount(y,weights=w*(y==pred),minlength=22)
            counts=np.bincount(pred,weights=w,minlength=22)
            vals.append([hits.sum()/w.sum(),(2*hits/(n+counts)).mean()])
        return np.array(vals)
    values=stats(np.ones(len(y)))
    keys=('joint_accuracy','joint_macro_f1')
    np.testing.assert_allclose(values,[[m[k] for k in keys] for m in models])
    rng=np.random.default_rng(17)
    nf=int(groups.max()+1)
    draws=[]
    for batch in range(16):
        for w in rng.multinomial(nf,np.full(nf,1/nf),size=200)[:,groups]:
            stat=stats(w)
            if stat is not None:
                draws.append(100*(stat[1::2]-stat[::2]).mean(axis=0))
    assert len(draws)>=3000
    limits=np.quantile(draws[:3000],[.025,.975],axis=0)
    save('joint_intervals.csv',[dict(metric=k,mean_pp=100*(values[1::2,i]-values[::2,i]).mean(),
        lo95_pp=limits[0,i],hi95_pp=limits[1,i]) for i,k in enumerate(keys)])

def main(cbam=False,wide=False):
    out=BASE/'results'/'wide' if wide else (BASE/'results'/'matched_cbam' if cbam else OUT)
    out.mkdir(parents=True,exist_ok=True)
    control='wide' if wide else ('cbam22' if cbam else 'shared')
    def save(name,rows):
        if control!='shared':
            rows=[{(control if k=='shared' else k):v for k,v in row.items()} for row in rows]
        write(out,name,rows)
    scores,models,winners=[],[],[]
    for k,(seed,job) in enumerate({'wide':WIDE_JOBS,'cbam22':CBAM_JOBS,'shared':JOBS}[control]):
        d=BASE/'artifacts'/f'pilot_seed{seed}'/job
        cfg,m,a,h=[json.loads((d/(f+'.json')).read_text()) for f in ('config','metrics','audit','history')]
        rows=read_rows(d/'validation_predictions.csv')
        ids=[tuple(r[col] for col in ('sha256','family','region','status')) for r in rows]
        assert a['replayed']==len(ids)==1826 and a['winner_changes']==0
        assert cfg['seed']==seed and cfg['arm']==(control,'independent')[k%2]
        assert cfg['parameters']==(11025056 if cfg['arm']=='cbam22' else 10843284)
        assert cfg['test_size']==0 and cfg['ranking_weight']==0
        if k==0:
            match,common=cfg,ids
            y=np.array([int(r['status']=='positive') for r in rows])
            groups=np.unique([r['family'] for r in rows],return_inverse=True)[1].reshape(-1)
            labels,reg=np.unique([r['region'] for r in rows],return_inverse=True)
            reg=reg.reshape(-1)
        assert common==ids and all(cfg[v]==match[v] for v in ('split_sha256','precision','sampler','weights_sha256',
            'epochs','batch','lr','weight_decay','patience','class_order','ranking_weight'))
        if k%2==0:reference=h
        else:
            assert all(p['plan_sha256']==q['plan_sha256'] and p['lr']==q['lr'] for p,q in zip(reference,h))
        scores.append(np.array([float(r['positive_probability']) for r in rows]))
        probs=np.array([[float(r[c]) for c in cfg['class_order']] for r in rows])
        winners.append(probs.argmax(1))
        x=m['metrics']
        models.append(dict(job=job,seed=seed,arm=cfg['arm'],best=m['best_epoch'],stopped=m['epochs_run'],
          **{key:x[key] for key in ('macro_region_auroc','overall_auroc','average_precision','joint_accuracy','joint_macro_f1',
          'anatomy_accuracy','anatomy_macro_f1','brier','threshold')},**x['validation_threshold'],**x['joint_errors'],
          seconds=m['seconds'],peak_mib=m['peak_mib']))
    save('models.csv',models)
    labels22=np.array([cfg['class_order'].index(row['region']+'_'+row['status']) for row in rows])
    joint_check(labels22,groups,winners,models,save)
    def regional(weights):
        return np.array([[roc_auc_score(y[reg==j],s[reg==j],sample_weight=weights[reg==j]) for s in scores] for j in range(11)])
    auc=regional(np.ones(len(y)))
    np.testing.assert_allclose(auc.mean(0),[m['macro_region_auroc'] for m in models])
    def contrasts(x):
        delta=100*(x[:,1::2]-x[:,::2])
        return np.column_stack([delta,delta.mean(1)])
    draws=contrasts(bootstrap(y,reg,groups,scores))
    regs=contrasts(auc)
    effects=[]
    for i,seed in enumerate(['17','41','73','mean']):
        lo,hi=np.quantile(draws[:,i],[.025,.975])
        effects.append(dict(seed=seed,shared=auc[:,::2].mean() if i==3 else auc[:,2*i].mean(),
            independent=auc[:,1::2].mean() if i==3 else auc[:,2*i+1].mean(),delta_pp=regs[:,i].mean(),lo95_pp=lo,hi95_pp=hi))
    save('effects.csv',effects)
    regions=[dict(region=r,n=int((reg==j).sum()),pos=int(y[reg==j].sum()),neg=int((1-y[reg==j]).sum()),
            shared=auc[j,::2].mean(),independent=auc[j,1::2].mean(),seed17_pp=regs[j,0],seed41_pp=regs[j,1],seed73_pp=regs[j,2],
            mean_pp=regs[j,3],excluding_region_pp=np.delete(regs[:,3],j).mean()) for j,r in enumerate(labels)]
    save('regions.csv',regions)
    sizes=np.bincount(groups)[groups]
    keep=~np.isin(labels,['LegANKLE','LegFOOT'])
    upper=np.array([not r.startswith('Leg') for r in labels])
    checks=[]
    for title,count,values in [('All regions',len(y),regs),('Exclude ankle and foot',int(keep[reg].sum()),regs[keep]),
             ('Upper limb only',int(upper[reg].sum()),regs[upper]),('Inverse validation family size',len(y),contrasts(regional(1/sizes))),
             ('Singleton validation families only',int((sizes==1).sum()),contrasts(regional((sizes==1).astype(float))))]:
        assert np.isfinite(values).all()
        checks.append(dict(analysis=title,n=count,regions=len(values),**dict(zip(['seed17_pp','seed41_pp','seed73_pp','mean_pp'],values.mean(0)))))
    save('sensitivity.csv',checks)
    summary=[]
    for key in ('macro_region_auroc','overall_auroc','average_precision','joint_accuracy','joint_macro_f1','anatomy_accuracy','anatomy_macro_f1','brier','sensitivity','specificity'):
        v=np.array([row[key] for row in models]).reshape(3,2)
        summary.append(dict(metric=key,shared=v[:,0].mean(),independent=v[:,1].mean(),difference=(v[:,1]-v[:,0]).mean()))
    save('secondary.csv',summary)
    plot(effects,regions,out,control)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    arm=parser.add_mutually_exclusive_group()
    arm.add_argument('--cbam',action='store_true',help='Compare independent attention to matched CBAM')
    arm.add_argument('--wide',action='store_true',help='Compare independent attention to the wide shared scorer')
    args=parser.parse_args()
    main(args.cbam,args.wide)
