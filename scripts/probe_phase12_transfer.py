"""Exploratory ConvNeXt validation interventions. No training and no use of official test."""
from probe_phase12_attention import BASE, ROOT, OUT, digest, LABELS, metrics, split_rows, Images
from cross_backbone import build_cross, locate_weights, SPECS
from train_pilot import RegionalHead
import numpy as np
import csv, torch, pandas as pd


@torch.inference_mode()
def capture(rec,batches,va):
    path=BASE/rec['checkpoint']
    assert digest(path)==rec['sha256']
    weights=locate_weights('convnext_tiny',BASE/'artifacts'/SPECS['convnext_tiny'].filename)
    model=build_cross('convnext_tiny','independent',weights,RegionalHead,final_grid=rec['grid']=='7')
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'],strict=True)
    model.cuda().eval()
    hook={}
    handles=[model.head.local.register_forward_hook(lambda m,i,o:hook.update(h=o))]
    for j,s in enumerate(model.head.scorers):
        handles.append(s.register_forward_hook(lambda m,i,o,j=j:hook.update({j:o})))
    data=[]
    for x in batches:
        a,t=model(x)
        h=hook['h'].flatten(2).transpose(1,2)
        w=torch.cat([hook[k] for k in range(11)],2).transpose(1,2).softmax(-1)
        data.append((a.softmax(1),t,h,w))
    for handle in handles:
        handle.remove()
    g,t,h,w=[torch.cat(v) for v in zip(*data)]
    path=path.parent/'validation_predictions.csv'
    assert digest(path)==rec['validation_predictions_sha256']
    with path.open() as f:
        rows=list(csv.DictReader(f))
    assert [v['sha256'] for v in va]==[r['sha256'] for r in rows]
    q=t.sigmoid()
    p=(g[:,:,None]*torch.stack([1-q,q],-1)).flatten(1).cpu().numpy()
    np.testing.assert_allclose(p,[[float(r[k]) for k in LABELS] for r in rows],atol=1e-5,rtol=1e-5)
    return model.head,g,t,h,w


@torch.inference_mode()
def evaluate(seed,records,batches,va,y,folds):
    _,_,_,_,fine=capture(records[14,seed],batches,va)
    head,g,reference,h,w=capture(records[7,seed],batches,va)
    early=fine.reshape(len(y),11,7,2,7,2).sum((3,5)).flatten(2)
    torch.testing.assert_close(early.sum(-1),torch.ones_like(g))
    variants={'original':w,'uniform':torch.ones_like(w)/49,'average_heads':w.mean(1,keepdim=True).expand_as(w),
              'early_only':early,'equal_blend':.5*(early+w)}
    results=[]
    for name,weights in variants.items():
        z=weights@h
        e=head.emb.weight.expand(len(y),-1,-1)
        raw=head.status(torch.cat([z,e],-1)).squeeze(-1)
        if name=='original':
            torch.testing.assert_close(raw,reference,rtol=1e-5,atol=1e-5)
        # Match the original mean conditional logit by candidate region, on other families.
        # Weights are model anatomy probabilities. No validation targets enter the correction.
        corrected=raw.clone()
        for f in range(5):
            train=folds!=f
            shift=(g[train]*(reference[train]-raw[train])).sum(0)/g[train].sum(0)
            corrected[~train]+=shift
        for variant,t in [('raw',raw),('recentered',corrected)]:
            q=t.sigmoid()
            p=(g[:,:,None]*torch.stack([1-q,q],-1)).flatten(1).cpu().numpy()
            m=metrics(y,p)
            results.append(dict(seed=seed,mode=name,method=variant,auc=m['macro_region_auroc'],
                f1=m['joint_macro_f1'],accuracy=m['joint_accuracy'],brier=m['brier']))
    return results


if __name__=='__main__':
    torch.set_num_threads(3)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    OUT.mkdir(exist_ok=True)
    _,va=split_rows(ROOT)
    ds=Images(ROOT,va,False)
    batches=[torch.stack([ds[i][0] for i in range(j,min(j+32,len(va)))]).cuda() for j in range(0,len(va),32)]
    with (BASE/'artifacts/phase13_review/draft_checkpoints.csv').open() as stream:
        records={(int(r['grid']),int(r['seed'])):r for r in csv.DictReader(stream)
                 if r['method']=='independent' and r['backbone']=='convnext_tiny'}
    families,idx=np.unique([r['family'] for r in va],return_inverse=True)
    folds=torch.tensor(np.random.default_rng(17).permutation(len(families))[idx.reshape(-1)]%5,device='cuda')
    results=[]
    for s in [17,41,73]:
        results.extend(evaluate(s,records,batches,va,np.array(ds.y),folds))
        print('Compared',s,flush=True)
    df=pd.DataFrame(results)
    df.to_csv(OUT/'convnext_controls.csv',index=False)
    print(df.groupby(['mode','method'])[['auc','f1','accuracy','brier']].mean().round(6).to_string())
