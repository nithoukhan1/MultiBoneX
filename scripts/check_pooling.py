"""Post-hoc validation intervention. Change pooled spatial weights only, never targets or routing."""
import csv,json
from pathlib import Path
import torch
import numpy as np
from train_pilot import RegionalModel, Images, split_rows, DataLoader, metrics

BASE=Path(__file__).resolve().parents[1]
OUT=BASE/'results'/'replication_seed41'

@torch.inference_mode()
def evaluate(loader,seed,name):
    d=BASE/'artifacts'/f'pilot_seed{seed}'/name
    cfg=json.loads((d/'config.json').read_text())
    assert cfg['seed']==seed and cfg['test_size']==0 and cfg['ranking_weight']==0
    net=RegionalModel(cfg['arm'],BASE/'artifacts/efficientnet_b3_rwightman-b3899882.pth')
    state=torch.load(d/'best.pt',map_location='cpu',weights_only=True)
    net.load_state_dict(state['model'])
    net.eval().cuda()
    # Capture pre-softmax scores and the local feature grid from the original model.
    capture={}
    def save(key):
        def hook(layer,args,out):
            capture[key]=out
        return hook
    net.local.register_forward_hook(save('features'))
    if net.mode=='independent':
        for i,s in enumerate(net.scorers):
            s.register_forward_hook(save(i))
    else:
        net.score.register_forward_hook(save('scores'))
    batch_results=[]
    for x,_ in loader:
        a,t=net(x.cuda())
        g=a.softmax(1)
        h=capture['features'].flatten(2).transpose(1,2)
        if net.mode=='independent':
            scores=torch.cat([capture[i] for i in range(11)],dim=2).transpose(1,2)
        else:
            scores=capture['scores'].squeeze(-1)
        w=scores.softmax(-1).expand(-1,11,-1)
        z=w@h
        e=net.emb.weight.expand(len(x),-1,-1)
        # Ten cyclic derangements cover every wrong map once for each candidate.
        variants=[z.roll(k,1) for k in range(11)]
        variants.append(z.mean(1,keepdim=True).expand_as(z))
        vals=[]
        for idx,v in enumerate(variants):
            logits=net.status(torch.cat([v,e],-1)).squeeze(-1)
            if idx==0:
                torch.testing.assert_close(logits,t,atol=1e-5,rtol=1e-5)
            q=logits.sigmoid()
            vals.append((g[:,:,None]*torch.stack([1-q,q],-1)).flatten(1))
        batch_results.append(torch.stack(vals).cpu())
    pred=torch.cat(batch_results,dim=1).numpy()
    y=np.asarray(loader.dataset.y)
    saved=list(csv.DictReader((d/'validation_predictions.csv').open()))
    ref=np.array([[float(r[k]) for k in cfg['class_order']] for r in saved])
    np.testing.assert_allclose(pred[0],ref,atol=1e-5,rtol=1e-5)
    if net.mode=='late':
        np.testing.assert_allclose(pred,np.broadcast_to(pred[0],pred.shape),atol=1e-5,rtol=1e-5)
    auc=np.array([metrics(y,p)['macro_region_auroc'] for p in pred])
    status=pred[:,:,1::2].sum(2)
    return dict(seed=seed,model=cfg['arm'],original=auc[0],mean_of_ten_swaps=auc[1:11].mean(),
        swap_min=auc[1:11].min(),swap_max=auc[1:11].max(),mean_map=auc[11],
        original_minus_swaps_pp=100*(auc[0]-auc[1:11].mean()),
        mean_abs_status_change_pp=100*np.abs(status[1:11]-status[0]).mean())

if __name__=='__main__':
    torch.set_num_threads(3)
    root=BASE.parent/'MultiBoneX_V2/dataset'
    _,va=split_rows(root)
    assert len(va)==1826
    loader=DataLoader(Images(root,va,False),batch_size=32)
    rows=[]
    jobs=[(17,'04a_late'),(17,'04b_early'),(41,'05b_early_seed41'),(17,'04e_independent')]
    if (BASE/'artifacts/pilot_seed41/05c_independent_seed41/audit.json').is_file():
        jobs.append((41,'05c_independent_seed41'))
    for job in jobs:
        rows.append(evaluate(loader,*job))
        print(rows[-1],flush=True)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'pooling.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
