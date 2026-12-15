"""Seed-17 descriptive comparisons. Use the verified private archive and write only aggregates."""
from pathlib import Path
import numpy as np
import json,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score,roc_curve
from itertools import combinations

BASE=Path(__file__).resolve().parents[1]
OUT=BASE/'results'/'baselines_seed17'
OUT.mkdir(parents=True,exist_ok=True)
JOBS=['03a_cbam22','03b_flat22','03c_binary']
NAMES=['22 classes + CBAM','22 classes','Binary']
COLS=['#c35b1c','#007976','#4559a8']
def read_rows(file):
    with file.open(encoding='utf8') as f:return list(csv.DictReader(f))
def write_rows(name,rows):
    with (OUT/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def bootstrap(truth,region,groups,scores):
    # One identical cluster draw per model. Group tied scores before computing rank sums.
    rng=np.random.default_rng(17)
    nf=int(groups.max()+1)
    vals=[]
    valid=0
    failed=0
    while valid<3000:
        W=rng.multinomial(nf,np.full(nf,1/nf),size=200)[:,groups]
        all_auc=[]
        for i in range(11):
            take=region==i
            y=truth[take]
            stats=[]
            for score in scores:
                p=score[take]
                idx=p.argsort()
                a=W[:,take][:,idx]
                start=np.r_[0,1+np.where(np.diff(p[idx])!=0)[0]]
                good=np.add.reduceat(a*y[idx],start,axis=1)
                bad=np.add.reduceat(a*(1-y[idx]),start,axis=1)
                den=good.sum(1)*bad.sum(1)
                num=(good*(bad.cumsum(1)-bad*.5)).sum(1)
                stats.append(num/np.where(den==0,np.nan,den))
            all_auc.append(stats)
        auc=np.mean(all_auc,axis=0).T
        keep=np.isfinite(auc).all(axis=1)
        vals.append(auc[keep])
        valid+=keep.sum()
        failed+=(~keep).sum()
    print('families',nf,'invalid draws',failed)
    return np.concatenate(vals)[:3000]

def compare():
    summary=[]
    regional=[]
    scores=[]
    parent=BASE/'artifacts'/'baselines'
    history=[]
    masks=[]
    for j,job in enumerate(JOBS):
        d=parent/job
        cfg=json.loads((d/'config.json').read_text())
        report=json.loads((d/'metrics.json').read_text())
        hist=json.loads((d/'history.json').read_text())
        history.append(hist)
        m=report['metrics']
        rows=read_rows(d/'validation_predictions.csv')
        hashes=[r['sha256'] for r in rows]
        if j==0:
            order=hashes
            regions=sorted({r['region'] for r in rows})
            region=np.array([regions.index(r['region']) for r in rows])
            y=np.array([int(r['status']=='positive') for r in rows])
            groups=np.unique([r['family'] for r in rows],return_inverse=True)[1].reshape(-1)
        assert hashes==order
        p=np.array([float(r['positive_probability']) for r in rows])
        scores.append(p)
        win=np.array([cfg['class_order'].index(r['winning_class']) for r in rows])
        miss=(y==1)&(win%2==0)
        same=miss&(win//2==region)
        correct_ana=win//2==region
        masks.append(correct_ana)
        tuned=p>=m['threshold']
        info=dict(model=NAMES[j],best_epoch=report['best_epoch'],epochs=report['epochs_run'],
            macro_region_auroc=m['macro_region_auroc'],overall_auroc=m['overall_auroc'],average_precision=m['average_precision'],
            joint_accuracy=m.get('joint_accuracy'),joint_f1=m.get('joint_macro_f1'),anatomy_accuracy=m.get('anatomy_accuracy'),
            brier=m['brier'],threshold=m['threshold'],sensitivity=m['validation_threshold']['sensitivity'],
            specificity=m['validation_threshold']['specificity'],fn_winning_class=int(miss.sum()),
            fn_right_region=int(same.sum()) if j!=2 else None,fn_half=int(((y==1)&(p<.5)).sum()),
            fn_tuned=int(((y==1)&~tuned).sum()),changed_at_half=int(((win%2)!=(p>=.5)).sum()))
        summary.append(info)
        print(info)
        for i,r in enumerate(regions):
            take=region==i
            if j==0: regional.append(dict(region=r,positive=int(y[take].sum()),negative=int((1-y[take]).sum())))
            a=roc_auc_score(y[take],p[take])
            assert abs(a-m['regional_auroc'][r])<1e-9
            regional[i][job]=a
            regional[i][job+'_fn']=int(((y==1)&~tuned&take).sum())
            regional[i][job+'_fp']=int(((y==0)&tuned&take).sum())
    print('same anatomy correctness for joint models',np.sum(masks[0]==masks[1]))
    for item in regional: print(item['region'],item['positive'],item['negative'],*[round(item[x],4) for x in JOBS])
    write_rows('models.csv',summary)
    write_rows('regions.csv',regional)
    boot=bootstrap(y,region,groups,scores)
    contrasts=[]
    for i,j in combinations(range(3),2):
        diff=summary[i]['macro_region_auroc']-summary[j]['macro_region_auroc']
        lo,hi=np.quantile(boot[:,i]-boot[:,j],[.025,.975])
        contrasts.append(dict(first=NAMES[i],second=NAMES[j],delta=diff,lower95=lo,upper95=hi))
        print(contrasts[-1])
    write_rows('paired.csv',contrasts)
    fig,ax=plt.subplots(1,2,figsize=(13,6.4),gridspec_kw={'width_ratios':[1.1,1]})
    fig.subplots_adjust(top=.69,bottom=.13,left=.15,right=.965,wspace=.31)
    fig.text(.035,.92,'Wrist images are the hardest to classify for all three models',size=19,weight='bold',color='#152f47')
    fig.text(.035,.863,'MultiBoneX V2    /    1,826 validation images    /    Seed 17    /    Exploratory development results',size=11,color='#456079')
    for k,a in enumerate(ax):
        a.spines[['top','right','left']].set_visible(False)
        a.grid(axis='x' if k==0 else 'y',alpha=.22)
        a.tick_params(length=0,pad=6)
    for j,job in enumerate(JOBS):
        ax[0].scatter([r[job] for r in regional],np.arange(11)+(j-1)*.21,s=35,color=COLS[j],label=NAMES[j],zorder=4)
        h=history[j]
        ax[1].plot([r['epoch'] for r in h],[r['macro_region_auroc'] for r in h],color=COLS[j],lw=2)
        ax[1].scatter(summary[j]['best_epoch'],summary[j]['macro_region_auroc'],s=55,edgecolor='white',color=COLS[j],zorder=3)
    ax[0].set_yticks(np.arange(11),[f"{r['region'].replace('Leg','').title()}    {r['positive']} / {r['negative']}" for r in regional])
    ax[0].set_xlim(.70,1.01)
    ax[0].set_ylim(10.6,-.6)
    ax[0].axhspan(9.5,10.6,color='#f8ebe0',alpha=.85)
    ax[0].set_title('AUROC by region   ·   counts are + / −',loc='left',size=12,pad=10)
    ax[1].set_title('Mean regional AUROC   ·   dots mark best epochs',loc='left',size=12,pad=10)
    ax[1].set_xlabel('Epoch')
    ax[0].set_xlabel('Within-region AUROC')
    fig.legend(loc='lower left',bbox_to_anchor=(.025,.768),frameon=False,ncol=3)
    fig.savefig(OUT/'validation.png',dpi=155)
if __name__=='__main__': compare()
