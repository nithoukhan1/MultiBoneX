"""Three-seed validation study. Only aggregate files leave the private archive."""
import argparse,csv,hashlib,io,json,zipfile
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics import roc_auc_score
from replay_09_11 import BASE,runs,dest,LABELS,metrics,split_rows
from audit_pilot import check
from train_baseline import REGIONS

OUT=BASE/'results'/'cross_backbone'
OUT.mkdir(parents=True,exist_ok=True)
TEMP=BASE/'artifacts'/'review_09_11'
TEMP.mkdir(parents=True,exist_ok=True)
NETS=['efficientnet_b3','densenet121','resnet50','convnext_tiny','swin_t']
ARMS=['flat22','se22','cbam22','wide','independent']
SEEDS=[17,41,73]
def sha(b): return hashlib.sha256(b).hexdigest()
def read_csv(b):return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))

def gather(preview=False):
    _,va=split_rows(BASE.parent/'MultiBoneX_V2/dataset')
    truth=np.array([LABELS.index(r['region']+'_'+r['status']) for r in va])
    families=np.unique([r['family'] for r in va],return_inverse=True)[1].reshape(-1)
    assert len(va)==1826 and len(set(families))==1547
    records=list(runs())
    for p in read_csv((BASE/'artifacts/phase08_review/candidate_checkpoints.csv').read_bytes()):
        records.append(dict(id=p['job'].split('_')[0],stem=p['job'],phase=p['job'][:2],seed=p['seed'],
                            backbone=NETS[0],method=p['arm'],best_hash=p['best_sha256']))
    data=[]; scores=[]; winners=[]; regions=[]; history=[]; registry=[]
    signature=hashlib.sha256()
    for r in records:
        folder=dest(r)
        new='archive_prefix' in r
        def fetch(n):return (folder/n).read_bytes()
        if new and preview:
            with zipfile.ZipFile(BASE/'output'/(r['stem']+'.zip')) as z:
                parts={n:z.read(r['archive_prefix']+'/'+n) for n in
                    ('checksums.json','config.json','metrics.json','history.json','validation_predictions.csv')}
            fetch=parts.__getitem__
        sums,cfg,report,hist=[json.loads(fetch(n+'.json')) for n in ('checksums','config','metrics','history')]
        note='Previous replay'
        if not preview:
            if new:
                receipt=json.loads(fetch('archive_audit.json'))
                replay=json.loads(fetch('replay.json'))
                assert replay['sums']==sums and receipt['metrics_match'] and receipt['hashes_verified']
                note='Kaggle + local' if receipt['kaggle_marker'] else 'Local completion checks'
                assert note!='Local completion checks' or r['id']=='11d05'
                (folder/'audit.json').write_text(json.dumps({**receipt,**replay},indent=2))
            else:
                replay=json.loads(fetch('audit.json'))
                assert sums['best.pt']==r['best_hash']
            assert replay['replayed']==1826 and replay['max_abs_probability_delta']<.001
            assert sha(fetch('best.pt'))==sums['best.pt']
        assert cfg['arm']==r['method'] and cfg['seed']==int(r['seed'])
        for name in ['config.json','metrics.json','history.json','validation_predictions.csv']:
            assert sha(fetch(name))==sums[name]
        rows=read_csv(fetch('validation_predictions.csv'))
        assert len(rows)==len(va) and all(all(a[k]==b[k] for k in ('sha256','status','region','family')) for a,b in zip(rows,va))
        p=np.array([[float(row[k]) for k in cfg['class_order']] for row in rows],np.float32)
        t=report['metrics']
        check(t,metrics(truth,p))
        prob=p[:,1::2].sum(1)
        scores.append(prob); winners.append(p.argmax(1))
        signature.update(prob.tobytes()+p.argmax(1).astype('int32').tobytes())
        rt=report['best_epoch']; epoch=hist[rt-1]
        ids=dict(id=r['id'],backbone=r['backbone'],method=r['method'],seed=int(r['seed']))
        registry.append({**ids,'job':r['stem'],'checkpoint':(folder/'best.pt').relative_to(BASE).as_posix(),
            'best_sha256':sums['best.pt'],'predictions_sha256':sums['validation_predictions.csv'],
            'threshold':t['threshold'],'revision':cfg['commit']})
        d={**ids,'best':rt,'epochs':len(hist),'auc':t['macro_region_auroc'],'pooled_auc':t['overall_auroc'],
           'ap':t['average_precision'],'accuracy':t.get('joint_accuracy'),'f1':t.get('joint_macro_f1'),
           'anatomy':t.get('anatomy_accuracy'),'brier':t['brier'],'sensitivity_half':t['fixed_half']['sensitivity'],
           'specificity_half':t['fixed_half']['specificity'],'fn_half':t['fixed_half']['fn'],'fp_half':t['fixed_half']['fp'],
           'status_only':t.get('joint_errors',{}).get('status_only'),'minutes':report['seconds']/60,
           'peak_mib':report['peak_mib'],'parameters':cfg['parameters'],'best_epoch_train_loss':epoch['train_loss'],
           'best_epoch_val_loss':epoch['validation_loss'],'min_val_loss_epoch':min(hist,key=lambda a:a['validation_loss'])['epoch'],
           'last_auc':hist[-1]['macro_region_auroc'],'drop_pp':100*(t['macro_region_auroc']-hist[-1]['macro_region_auroc']),
           'common8':max(e['macro_region_auroc'] for e in hist[:8]),'last_val_loss':hist[-1]['validation_loss'],
           'verification':note,'replay_changes':None if preview else replay['winner_changes'],
           'max_prob_diff':None if preview else replay['max_abs_probability_delta']}
        for i,reg in enumerate(REGIONS):
            sub=truth//2==i
            regions.append({**ids,'region':reg,'n':sum(sub),'positive':sum(truth[sub]%2),
                            'auc':t['regional_auroc'][reg]})
        for e in hist:
            history.append({**ids,**{k:e[k] for k in ['epoch','train_loss','validation_loss','macro_region_auroc','seconds']}})
        data.append(d)
    if not preview:
        pd.DataFrame(registry).to_csv(TEMP/'verified_checkpoints.csv',index=False)
    signature.update(truth.tobytes()+families.tobytes())
    df=pd.DataFrame(data)
    assert len(df)==84 and df.id.nunique()==84
    assert all(sorted(q.seed)==SEEDS for _,q in df.groupby(['backbone','method']))
    return df,pd.DataFrame(regions),pd.DataFrame(history),truth,families,np.array(scores),np.array(winners),signature.hexdigest()

def draws(truth,group,scores,winners,sig):
    # Identical family draws across every checkpoint. Cache keyed by prediction content.
    file=TEMP/('draws_'+sig+'.npz')
    if file.exists(): return dict(np.load(file))
    n=int(group.max()+1)
    rng=np.random.default_rng(17)
    y=truth%2
    chunks=defaultdict(list)
    errors=(scores.astype(float)-y)**2
    # Sparse case-to-class indicators allow paired macro F1 from weighted TP, target and prediction totals.
    unit=np.arange(len(y))
    mask_truth=csr_matrix((np.ones(len(y)),(unit,truth)),shape=(len(y),22))
    indicators=[]
    for winner in winners:
        pred=csr_matrix((np.ones(len(y)),(unit,winner)),shape=(len(y),22))
        indicators.append((pred.T.tocsr(),(pred.multiply(mask_truth)).T.tocsr()))
    regions=[np.where(truth//2==i)[0] for i in range(11)]
    valid=0
    while valid<3000:
        w=rng.multinomial(n,np.full(n,1/n),size=200)[:,group]
        aucs=[]
        for take in regions:
            sub=[]
            for score in scores:
                z=score[take];idx=z.argsort()
                a=w[:,take[idx]]; target=y[take[idx]]
                start=np.r_[0,np.where(np.diff(z[idx])!=0)[0]+1]
                pos=np.add.reduceat(a*target,start,axis=1)
                neg=np.add.reduceat(a*(1-target),start,axis=1)
                den=pos.sum(1)*neg.sum(1)
                sub.append((pos*(neg.cumsum(1)-neg*.5)).sum(1)/np.where(den==0,np.nan,den))
            aucs.append(sub)
        aucs=np.array(aucs)
        auc=aucs.mean(0).T
        keep=np.isfinite(auc).all(1)
        valid+=keep.sum()
        chunks['auc'].append(auc[keep])
        chunks['nine'].append(np.delete(aucs,[REGIONS.index('LegFOOT'),REGIONS.index('LegANKLE')],axis=0).mean(0).T[keep])
        fw=np.ascontiguousarray(w[keep].T,dtype=float)
        chunks['brier'].append((errors@fw/fw.sum(0)).T)
        goal=mask_truth.T@fw
        f1=[];acc=[]
        for pred,tp in indicators:
            hits=tp@fw
            f1.append((2*hits/(goal+pred@fw)).mean(0))
            acc.append(hits.sum(0)/fw.sum(0))
        chunks['f1'].append(np.array(f1).T)
        chunks['accuracy'].append(np.array(acc).T)
    arr={k:np.concatenate(v)[:3000] for k,v in chunks.items()}
    np.savez(file,**arr)
    return arr

def compare(preview):
    out=TEMP if preview else OUT
    df,reg,hist,y,g,scores,winners,sig=gather(preview)
    print('Checked all scores',sig,flush=True)
    df['nine']=df.id.map(reg[~reg.region.isin(['LegANKLE','LegFOOT'])].groupby('id').auc.mean())
    subset=np.bincount(g)[g]==1
    def sens(z,weights):
        return np.mean([roc_auc_score(y[ix]%2,z[ix],sample_weight=weights[ix]) for ix in
                        [y//2==j for j in range(11)]])
    df['singleton']=[sens(z,subset.astype(float)) for z in scores]
    df['inv_family']=[sens(z,1./np.bincount(g)[g]) for z in scores]
    methods=df.groupby(['backbone','method'])
    avg=methods.mean(numeric_only=True).drop(columns=['seed','replay_changes','max_prob_diff'],errors='ignore')
    avg['auc_sd']=methods.auc.std()
    avg['f1_sd']=methods.f1.std()
    avg=avg.sort_values('auc',ascending=False)
    df.to_csv(out/'runs.csv',index=False)
    avg.to_csv(out/'means.csv')
    hist.to_csv(out/'curves.csv',index=False)
    reg.to_csv(out/'regional_runs.csv',index=False)
    boot=draws(y,g,scores,winners,sig)
    effects=[]
    comparisons=[(n,'independent',n,other) for n in NETS for other in ARMS[:-1]]
    comparisons+=[(NETS[0],'independent',NETS[0],a) for a in ('binary','uniform','shared')]
    comparisons+=[(n,'independent',n,a) for n in ('four_new','all_five') for a in ARMS[:-1]]
    comparisons+=[('swin_t','cbam22','convnext_tiny','cbam22'),('swin_t','cbam22','efficientnet_b3','independent'),
                  ('swin_t','cbam22','efficientnet_b3','cbam22'),('swin_t','cbam22','swin_t','flat22'),
                  ('convnext_tiny','flat22','swin_t','cbam22')]
    def subset_ids(n,m):
        nets=NETS[1:] if n=='four_new' else NETS if n=='all_five' else [n]
        return df[df.backbone.isin(nets)&(df.method==m)].sort_values(['backbone','seed']).index.to_numpy()
    for n,arm,othernet,other in comparisons:
        i,j=subset_ids(n,arm),subset_ids(othernet,other)
        rec=dict(network=n,method=arm,reference_network=othernet,reference=other)
        for k in ('auc','f1','accuracy','brier','nine','common8','singleton','inv_family'):
            if other=='binary' and k in ('accuracy','f1'):continue
            diff=(df[k].values[i]-df[k].values[j])*100
            rec[k+'_pp']=diff.mean()
            if k=='auc':
                rec['wins']=int(sum(diff>0));rec['pairs']=len(i)
                for s,v in zip(SEEDS,diff.reshape(-1,3).mean(0)):rec['seed'+str(s)]=v
            if k in boot:
                delta=(boot[k][:,i]-boot[k][:,j]).mean(1)*100
                rec[k+'_low'],rec[k+'_high']=np.quantile(delta,[.025,.975])
                if k=='auc':
                    rec['lo99'],rec['hi99']=np.quantile(delta,[.005,.995])
        effects.append(rec)
    contrasts=pd.DataFrame(effects)
    contrasts.to_csv(out/'contrasts.csv',index=False)
    # Verify agreement with all three prior marginal effects and intervals.
    for row in csv.DictReader((BASE/'results/wide/all_contrasts.csv').open()):
        c=contrasts[(contrasts.network==NETS[0])&(contrasts.reference==row['comparator'])].iloc[0]
        np.testing.assert_allclose([c.auc_pp,c.auc_low,c.auc_high],[float(row[k]) for k in ('delta_pp','lo95_pp','hi95_pp')],atol=1e-5)
    subgroup=reg.groupby(['region','n','positive','backbone','method']).auc.mean().unstack()
    subgroup['independent_minus_wide_pp']=100*(subgroup.independent-subgroup.wide)
    subgroup['independent_minus_plain_pp']=100*(subgroup.independent-subgroup.flat22)
    subgroup.to_csv(out/'regions.csv')
    print('Saved estimates',out)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--preview',action='store_true',help='Calculate privately before GPU verification finishes')
    compare(p.parse_args().preview)
