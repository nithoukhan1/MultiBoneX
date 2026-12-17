"""Post hoc map substitutions on validation. Neither training nor test inference."""
import csv, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from train_pilot import RegionalHead, RegionalModel, LABELS, metrics, split_rows, Images
from phase12 import digest
from cross_backbone import build_cross, locate_weights, SPECS

BASE=Path(__file__).resolve().parents[1]
OUT=BASE/'results/phase12_attention'
ROOT=BASE.parent/'MultiBoneX_V2/dataset'


def permutations(va):
    # Validation anatomy used only for the donor diagnostic. No positive/negative status matching.
    rng=np.random.default_rng(20261217)
    reg=np.array([r['region'] for r in va])
    fam=np.array([r['family'] for r in va])
    for repeat in range(10):
        idx=np.arange(len(va))
        for r in sorted(set(reg)):
            a=np.flatnonzero(reg==r)
            for attempt in range(5000):
                b=rng.permutation(a)
                if (fam[a]!=fam[b]).all():
                    idx[a]=b
                    break
            else:
                raise RuntimeError('Unable to find family-disjoint permutation')
        assert len(set(idx))==len(idx) and (fam[idx]!=fam).all() and (reg[idx]==reg).all()
        yield idx


@torch.inference_mode()
def probe(rec,batches,va,y,donors):
    path=BASE/rec['checkpoint']
    assert digest(path)==rec['sha256']
    ck=torch.load(path,map_location='cpu',weights_only=True)
    cfg=ck['config']
    final=rec['grid']=='7'
    assert cfg['arm']=='independent' and (cfg.get('status_stage')=='final')==final
    net=rec['backbone']
    if net=='convnext_tiny':
        ws=locate_weights(net,BASE/'artifacts'/SPECS[net].filename)
        model=build_cross(net,'independent',ws,RegionalHead,final_grid=final)
        head=model.head
    else:
        model=RegionalModel('independent',BASE/'artifacts/efficientnet_b3_rwightman-b3899882.pth',final_grid=final)
        head=model
    model.load_state_dict(ck['model'],strict=True)
    model.cuda().eval()
    capture={}
    head.local.register_forward_hook(lambda m,i,o: capture.update(h=o))
    for j,scorer in enumerate(head.scorers):
        scorer.register_forward_hook(lambda m,i,o,j=j: capture.update({j:o}))
    features=[];maps=[];anat=[]
    for x in batches:
        a,t=model(x)
        h=capture['h'].flatten(2).transpose(1,2)
        w=torch.cat([capture[k] for k in range(11)],2).transpose(1,2).softmax(-1)
        features.append(h.contiguous());maps.append(w);anat.append(a.softmax(1))
    h,w,g=map(torch.cat,(features,maps,anat))
    e=head.emb.weight.expand(len(y),-1,-1)
    z=w@h
    file=path.parent/'validation_predictions.csv'
    assert digest(file)==rec['validation_predictions_sha256']
    with file.open() as f:
        rows=list(csv.DictReader(f))
    assert [r['sha256'] for r in rows]==[r['sha256'] for r in va]
    ref=np.array([[float(r[k]) for k in LABELS] for r in rows])
    def collect(mode,zz,n=0):
        q=head.status(torch.cat([zz,e],-1)).squeeze(-1).sigmoid()
        p=(g[:,:,None]*torch.stack([1-q,q],-1)).flatten(1).cpu().numpy()
        if mode=='original':
            np.testing.assert_allclose(p,ref,atol=1e-5,rtol=1e-5)
        m=metrics(y,p)
        return dict(id=rec['id'],backbone=net,grid=rec['grid'],seed=rec['seed'],mode=mode,repeat=n,
            auc=m['macro_region_auroc'],f1=m['joint_macro_f1'],accuracy=m['joint_accuracy'],
            brier=m['brier'],mean_abs_change=float(np.abs(p[:,1::2].sum(1)-ref[:,1::2].sum(1)).mean()))
    result=[collect('original',z),collect('uniform',h.mean(1,keepdim=True).expand_as(z)),
            collect('average_heads',z.mean(1,keepdim=True).expand_as(z))]
    for k,idx in enumerate(donors,1):
        result.append(collect('other_head',z.roll(k,1),k))
        result.append(collect('other_image_same_region',w[torch.as_tensor(idx,device=w.device)]@h,k))
    return result


if __name__=='__main__':
    torch.set_num_threads(3)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    OUT.mkdir(exist_ok=True)
    _,val=split_rows(ROOT)
    data=Images(ROOT,val,False)
    batches=[torch.stack([data[i][0] for i in range(j,min(j+32,len(val)))]).cuda() for j in range(0,len(val),32)]
    donors=list(permutations(val))
    with (BASE/'artifacts/phase13_review/draft_checkpoints.csv').open() as stream:
        recs=[r for r in csv.DictReader(stream) if r['method']=='independent']
    assert len(recs)==12
    all_rows=[]
    for rec in sorted(recs,key=lambda r:(r['grid']!='7',r['backbone'],r['seed'])):
        rows=probe(rec,batches,val,np.array(data.y),donors)
        all_rows.extend(rows)
        print(rec['id'],pd.DataFrame(rows).groupby('mode').auc.mean().round(4).to_dict(),flush=True)
    frame=pd.DataFrame(all_rows)
    frame.to_csv(OUT/'substitutions.csv',index=False)
    means=frame.groupby(['backbone','grid','seed','mode'])[['auc','f1','accuracy','brier','mean_abs_change']].mean()
    avg=means.groupby(level=['backbone','grid','mode']).mean()
    avg.to_csv(OUT/'means.csv')
    print(avg.round(5).to_string())
