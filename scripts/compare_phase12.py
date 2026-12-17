"""Paired Phase 12 validation comparisons. Require private receipts before releasing aggregates."""
import argparse, csv, hashlib, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from compare_09_11 import BASE, draws, check, read_csv, split_rows, LABELS, metrics, REGIONS
from phase12 import JOBS, SEEDS, stem, digest

PRIVATE=BASE/'artifacts/phase12'
OUT=BASE/'results/phase12'
NETS=['convnext_tiny','efficientnet_b3']
COLUMNS=['auc','f1','accuracy','brier','nine']
OLD=BASE/'artifacts/review_09_11/verified_checkpoints.csv'


def gather(preview):
    _,va=split_rows(BASE.parent/'MultiBoneX_V2/dataset')
    y=np.array([LABELS.index(r['region']+'_'+r['status']) for r in va])
    g=np.unique([r['family'] for r in va],return_inverse=True)[1].reshape(-1)
    assert len(va)==1826 and len(np.unique(g))==1547
    old=read_csv(OLD.read_bytes())
    runs=[]; regions=[]; curves=[]; scores=[]; winners=[]; classes=[]
    for rec in old+read_csv((BASE/'notebooks/phase12/runs.csv').read_bytes()):
        net,arm,seed=rec['backbone'],rec['method'],int(rec['seed'])
        new='archive_prefix' in rec
        if net in NETS:
            if arm not in ('independent','wide','flat22','se22','cbam22'): continue
        elif (net,arm) not in [('resnet50','se22'),('swin_t','cbam22')]:continue
        if new and preview:
            with zipfile.ZipFile(BASE/'output'/(rec['stem']+'.zip')) as z:
                files={k:z.read(rec['archive_prefix']+'/'+k) for k in ('validation_predictions.csv','history.json','config.json','metrics.json','checksums.json')}
            get=files.__getitem__
        else:
            folder=PRIVATE/rec['archive_prefix'] if new else (BASE/rec['checkpoint']).parent
            def get(name):
                return (folder/name).read_bytes()
            audit=json.loads(get('audit.json'))
            assert audit['replayed']==1826 and audit['max_abs_probability_delta']<.001
            if new:
                assert audit['id']==rec['id'] and audit['hashes_verified'] and audit['metrics_match']
                assert digest(folder/'best.pt')==audit['best_sha256']
                assert digest(folder/'checksums.json')==audit['checksums_sha256']
            else:
                assert hashlib.sha256(get('validation_predictions.csv')).hexdigest()==rec['predictions_sha256']
        sums=json.loads(get('checksums.json'))
        for name in ('validation_predictions.csv','config.json','metrics.json','history.json'):
            assert hashlib.sha256(get(name)).hexdigest()==sums[name]
        cfg,rep,hist=[json.loads(get(k+'.json')) for k in ('config','metrics','history')]
        assert cfg['seed']==seed and cfg['arm']==arm and cfg.get('backbone','efficientnet_b3')==net
        assert cfg['class_order']==LABELS and cfg['test_size']==0 and cfg['validation_size']==1826
        assert (cfg.get('status_stage')=='final')==new
        rows=read_csv(get('validation_predictions.csv'))
        assert len(rows)==len(va) and all(all(a[k]==b[k] for k in ('sha256','region','status','family')) for a,b in zip(rows,va))
        p=np.array([[float(row[k]) for k in LABELS] for row in rows],np.float32)
        m=metrics(y,p)
        check(m,rep['metrics'])
        z=p[:,1::2].sum(1)
        win=p.argmax(1)
        scores.append(z); winners.append(win)
        method=arm+('_7' if new else '_14') if arm in ['wide','independent'] else arm
        meta=dict(id=rec['id'],backbone=net,method=method,seed=seed)
        fixed=m['fixed_half']
        best=rep['best_epoch']
        runs.append(dict(**meta,auc=m['macro_region_auroc'],accuracy=m['joint_accuracy'],f1=m['joint_macro_f1'],
            pooled_auc=m['overall_auroc'],ap=m['average_precision'],brier=m['brier'],anatomy=m['anatomy_accuracy'],
            **m['joint_errors'],sensitivity_half=fixed['sensitivity'],specificity_half=fixed['specificity'],
            fn=fixed['fn'],fp=fixed['fp'],best=best,epochs=len(hist),minutes=rep['seconds']/60,
            nine=np.mean([v for k,v in m['regional_auroc'].items() if k not in ['LegANKLE','LegFOOT']]),
            parameters=cfg['parameters'],peak_mib=rep['peak_mib'],gpu=cfg['gpu'],
            best8_auc=max(e['macro_region_auroc'] for e in hist[:8]),last_auc=hist[-1]['macro_region_auroc']))
        for i,f in enumerate(f1_score(y,win,labels=np.arange(22),average=None)):
            classes.append(dict(**meta,label=LABELS[i],support=int((y==i).sum()),f1=f))
        for i,r in enumerate(REGIONS):
            select=y//2==i
            regions.append(dict(**meta,region=r,n=select.sum(),positive=(y[select]%2).sum(),auc=m['regional_auroc'][r],
                accuracy=(win[select]==y[select]).mean(),status_only=((win[select]//2==i)&(win[select]!=y[select])).sum()))
        if new:
            for e in hist:
                curves.append(dict(**meta,**{k:e[k] for k in ['epoch','train_loss','validation_loss','macro_region_auroc','seconds']}))
    df=pd.DataFrame(runs)
    assert len(df)==48 and df.id.nunique()==48
    assert all(sorted(x.seed)==list(SEEDS) for _,x in df.groupby(['backbone','method']))
    return df,pd.DataFrame(regions),pd.DataFrame(curves),pd.DataFrame(classes),y,g,np.array(scores),np.array(winners)


def main(preview=False):
    df,reg,hist,cl,y,g,score,win=gather(preview)
    sig=hashlib.sha256(b'phase12-v1'+b''.join(x.tobytes() for x in [score,win,y,g])).hexdigest()
    print('Verified saved probabilities and labels',sig,flush=True)
    boot=draws(y,g,score,win,sig)
    out=PRIVATE/'preview' if preview else OUT
    out.mkdir(exist_ok=True,parents=True)
    ids=['backbone','method']
    df.to_csv(out/'runs.csv',index=False)
    hist.to_csv(out/'epochs.csv',index=False)
    means=df.groupby(ids).mean(numeric_only=True).drop(columns='seed')
    for k in COLUMNS:
        means[k+'_sd']=df.groupby(ids)[k].std()
    means.to_csv(out/'means.csv')
    reg.groupby(ids+['region','n','positive'])[['auc','accuracy','status_only']].mean().to_csv(out/'regions.csv')
    cl.groupby(ids+['label','support']).f1.mean().to_csv(out/'classes.csv')
    def indices(net,m):
        sel=df[(df.backbone==net)&(df.method==m)].sort_values('seed')
        assert sel.seed.tolist()==list(SEEDS)
        return sel.index.values
    comparisons=[]
    def contrast(net,name,terms):
        rec=dict(backbone=net,contrast=name)
        for metric in COLUMNS:
            # Brier differences stay on the original scale. All other effects in percentage points.
            scale=1 if metric=='brier' else 100
            d=sum(w*df[metric].values[indices(n,m)] for w,n,m in terms)*scale
            bs=sum(w*boot[metric][:,indices(n,m)] for w,n,m in terms).mean(1)*scale
            rec[metric]=d.mean()
            rec[metric+'_lo'],rec[metric+'_hi']=np.quantile(bs,[.025,.975])
            for seed,v in zip(SEEDS,d):
                rec[metric+'_'+str(seed)]=v
        comparisons.append(rec)
    design={
        'independent_7 minus plain':[(1,'independent_7'),(-1,'flat22')],
        'independent_7 minus wide_7':[(1,'independent_7'),(-1,'wide_7')],
        'independent_14 minus wide_14':[(1,'independent_14'),(-1,'wide_14')],
        'independent_7 minus independent_14':[(1,'independent_7'),(-1,'independent_14')],
        'wide_7 minus wide_14':[(1,'wide_7'),(-1,'wide_14')],
        'change in independent advantage':[(1,'independent_7'),(-1,'wide_7'),(-1,'independent_14'),(1,'wide_14')],
        'independent_7 minus SE':[(1,'independent_7'),(-1,'se22')],
        'independent_7 minus CBAM':[(1,'independent_7'),(-1,'cbam22')]}
    for net in NETS+['two_backbone_mean']:
        nets=[net] if net in NETS else NETS
        for name,terms in design.items():
            contrast(net,name,[(w/len(nets),n,m) for n in nets for w,m in terms])
    for name in ('change in independent advantage','independent_7 minus independent_14'):
        contrast('convnext_minus_efficientnet',name,[(s*w,n,m) for s,n in zip([1,-1],NETS) for w,m in design[name]])
    for n,m in [('swin_t','cbam22'),('resnet50','se22')]:
        contrast('convnext_tiny','independent_7 minus '+n+' '+m,[(1,NETS[0],'independent_7'),(-1,n,m)])
    effects=pd.DataFrame(comparisons)
    for net in NETS:
        row=effects[(effects.backbone==net)&(effects.contrast=='independent_14 minus wide_14')].iloc[0]
        old=pd.read_csv(BASE/'results/cross_backbone/contrasts.csv')
        ref=old[(old.network==net)&(old.reference=='wide')].iloc[0]
        np.testing.assert_allclose([row.auc,row.auc_lo,row.auc_hi],[ref.auc_pp,ref.auc_low,ref.auc_high],atol=1e-6)
    effects.to_csv(out/'contrasts.csv',index=False)
    print(effects[['backbone','contrast','auc','auc_lo','auc_hi','f1','f1_lo','f1_hi','accuracy','accuracy_lo','accuracy_hi']].round(3).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--preview',action='store_true')
    main(parser.parse_args().preview)
