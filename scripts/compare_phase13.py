"""Paired analysis of registered Phase 13 runs, with same-checkpoint correction removal."""
import hashlib,json
import numpy as np
import pandas as pd
from compare_09_11 import BASE,draws,read_csv,split_rows,LABELS,metrics,check,REGIONS
from phase12 import digest,SEEDS,SPLIT

OUT=BASE/'results/phase13'
PRIVATE=BASE/'artifacts/phase13'


def main():
    assert __debug__
    OUT.mkdir(exist_ok=True,parents=True)
    _,va=split_rows(BASE.parent/'MultiBoneX_V2/dataset')
    y=np.array([LABELS.index(r['region']+'_'+r['status']) for r in va])
    g=np.unique([r['family'] for r in va],return_inverse=True)[1].reshape(-1)
    assert len(y)==1826 and len(set(g))==1547
    runs=[];scores=[];wins=[];regions=[];history=[];switch=[]
    def record(job,seed,p,extra):
        assert p.shape==(1826,22) and np.isfinite(p).all()
        np.testing.assert_allclose(p.sum(1),1,atol=1e-6)
        m=metrics(y,p)
        z=p[:,1::2].sum(1)
        w=p.argmax(1)
        scores.append(z)
        wins.append(w)
        meta=dict(job=job,seed=seed)
        runs.append(dict(**meta,auc=m['macro_region_auroc'],accuracy=m['joint_accuracy'],f1=m['joint_macro_f1'],
             brier=m['brier'],pooled_auc=m['overall_auroc'],ap=m['average_precision'],anatomy=m['anatomy_accuracy'],
             nine=np.mean([v for r,v in m['regional_auroc'].items() if r not in ('LegANKLE','LegFOOT')]),
             **m['fixed_half'],**extra))
        for i,r in enumerate(REGIONS):
            take=y//2==i
            regions.append(dict(**meta,region=r,n=take.sum(),positive=(y[take]%2).sum(),
                auc=m['regional_auroc'][r],accuracy=(w[take]==y[take]).mean()))
        return m
    for release in ('review_09_11','phase12','phase13'):
        for row in read_csv((BASE/'artifacts'/release/'verified_checkpoints.csv').read_bytes()):
            if row['backbone']!='convnext_tiny': continue
            job=row['method'] if release=='review_09_11' else row['job']
            if job not in ['flat22','cbam22','12b','13a','13b','13c','13d','13e']: continue
            seed=int(row['seed'])
            folder=(BASE/row['checkpoint']).parent
            def get(key):
                return json.loads((folder/(key+'.json')).read_bytes())
            cfg,report,audit,hist,sums=map(get,['config','metrics','audit','history','checksums'])
            assert audit['replayed']==1826 and audit['max_abs_probability_delta']<.001
            assert cfg['split_sha256']==SPLIT and cfg['class_order']==LABELS and cfg['test_size']==0
            assert cfg['seed']==seed and cfg['arm']==row['method'] and report['kind']=='validation_only'
            assert digest(folder/'best.pt')==row['best_sha256']==sums['best.pt']
            if release!='review_09_11':
                assert digest(folder/'checksums.json')==row['checksums_sha256']
            else:
                assert sums['validation_predictions.csv']==row['predictions_sha256']
            for name in ('config.json','history.json','metrics.json','validation_predictions.csv'):
                assert digest(folder/name)==sums[name]
            pred=read_csv((folder/'validation_predictions.csv').read_bytes())
            assert len(pred)==len(va) and all(all(a[k]==b[k] for k in ('sha256','family','region','status')) for a,b in zip(va,pred))
            p=np.array([[float(r[k]) for k in LABELS] for r in pred],np.float32)
            best=report['best_epoch']
            metadata=dict(best=best,epochs=len(hist),minutes=report['seconds']/60,params=cfg['parameters'],
                          peak_mib=report['peak_mib'],gpu=cfg['gpu'],last_auc=hist[-1]['macro_region_auroc'])
            m=record(job,seed,p,metadata)
            check(m,report['metrics'])
            for ep in hist:
                history.append(dict(job=job,seed=seed,selected=ep['epoch']==best,**{k:ep[k] for k in
                    ['epoch','train_loss','validation_loss','macro_region_auroc','seconds','swap_stronger_fraction',
                    'swap_stronger_pairs'] if k in ep},**ep.get('component_losses',{})))
            if job in ['13b','13c','13d','13e']:
                with np.load(folder/'ablation.npz') as f:
                    base,own=f['base'],f['own']
                np.testing.assert_allclose(own,p,atol=.001)
                assert (own.argmax(1)==p.argmax(1)).all()
                record(job+'_off',seed,base,{})
                record(job+'_on',seed,own,{})
                pos=own[:,1::2].sum(1)
                bp=base[:,1::2].sum(1)
                ok=own.argmax(1)==y
                before=base.argmax(1)==y
                switch.append(dict(job=job,seed=seed,mean_abs_status_change=np.mean(abs(pos-bp)),
                    binary_switches=((pos>=.5)!=(bp>=.5)).sum(),joint_switches=(own.argmax(1)!=base.argmax(1)).sum(),
                    fixed=(ok&~before).sum(),spoiled=(~ok&before).sum()))
    df=pd.DataFrame(runs)
    assert len(df)==48
    score,win=np.array(scores),np.array(wins)
    sig=hashlib.sha256(b'phase13-v1'+b''.join(x.tobytes() for x in (score,win,y,g))).hexdigest()
    print('Starting 3000 matched family draws',sig,flush=True)
    boot=draws(y,g,score,win,sig)
    def ix(j):
        subset=df[df.job==j].sort_values('seed')
        assert list(subset.seed)==list(SEEDS)
        return subset.index.values
    effects=[]
    for j in ['13a','13b','13c','13d','13e']:
        for ref in ['12b','flat22','cbam22']+['13'+letter for letter in 'abcde' if letter<j[-1]]+(['off'] if j!='13a' else []):
            a,b=(ix(j+'_on'),ix(j+'_off')) if ref=='off' else (ix(j),ix(ref))
            row=dict(job=j,reference=ref)
            for k in ['auc','accuracy','f1','brier','nine']:
                scale=1 if k=='brier' else 100
                delta=(df[k].values[a]-df[k].values[b])*scale
                paired=(boot[k][:,a]-boot[k][:,b]).mean(1)*scale
                row[k]=delta.mean()
                row[k+'_lo'],row[k+'_hi']=np.quantile(paired,[.025,.975])
                for s,v in zip(SEEDS,delta):row[k+'_'+str(s)]=v
            effects.append(row)
    effects=pd.DataFrame(effects)
    effects.to_csv(OUT/'contrasts.csv',index=False)
    pd.DataFrame(switch).to_csv(OUT/'correction_switches.csv',index=False)
    pd.DataFrame(history).to_csv(OUT/'epochs.csv',index=False)
    pd.DataFrame(regions).groupby(['job','region','n','positive'])[['auc','accuracy']].mean().to_csv(OUT/'regions.csv')
    df.to_csv(OUT/'runs.csv',index=False)
    means=df.groupby('job').mean(numeric_only=True).drop(columns='seed')
    for k in ['auc','accuracy','f1','brier']:
        means[k+'_sd']=df.groupby('job')[k].std()
    means.to_csv(OUT/'means.csv')
    print(means[['auc','f1','accuracy','brier','sensitivity','specificity']].round(5))
    print(effects.loc[effects.reference.isin(['12b','off','13d']),['job','reference','auc','auc_lo','auc_hi','f1','accuracy','brier']].round(4))


if __name__=='__main__':
    main()
