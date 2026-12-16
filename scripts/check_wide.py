"""Phase 08 exploratory diagnostics on validation only. No additional training."""
import json,math
import numpy as np
import torch
from train_pilot import RegionalModel, split_rows, Images, DataLoader, metrics, predict
from compare_capacity import BASE,WIDE_JOBS,JOBS,write,read_rows

OUT=BASE/'results'/'wide'
ARCHIVE=BASE/'artifacts'
WEIGHTS=ARCHIVE/'efficientnet_b3_rwightman-b3899882.pth'

@torch.inference_mode()
def concentration(net,loader):
    # Compare the actual map used by the top predicted anatomy, without giving labels to the model.
    captured={}
    def hook(key):
        def record(_,inputs,output):
            captured[key]=output
        return record
    handles=[s.register_forward_hook(hook(i)) for i,s in enumerate(net.scorers)]
    handles.append(net.local.register_forward_hook(hook('local')))
    maps=[]
    probs=[]
    net.eval()
    for x,_ in loader:
        a,t=net(x.cuda())
        raw=torch.cat([captured[i] for i in range(11)],2).transpose(1,2)
        if net.mode=='wide':
            w=(raw.sum(1,keepdim=True)/math.sqrt(11)).softmax(-1)
        elif net.mode=='shared':
            w=raw.softmax(-1).mean(1,keepdim=True)
        else:
            assert net.mode=='independent'
            w=raw.softmax(-1)
        w=w.expand(-1,11,-1)
        z=w@captured['local'].flatten(2).transpose(1,2)
        e=net.emb.weight.expand(len(x),-1,-1)
        torch.testing.assert_close(net.status(torch.cat([z,e],dim=-1)).squeeze(-1),t)
        maps.append(w[torch.arange(len(x),device=x.device),a.argmax(1)].cpu())
        q=t.sigmoid()
        probs.append((a.softmax(1)[:,:,None]*torch.stack([1-q,q],dim=2)).flatten(1).cpu())
    for h in handles:h.remove()
    p=torch.cat(maps).double()
    torch.testing.assert_close(p.sum(1),torch.ones(len(p),dtype=p.dtype),atol=1e-6,rtol=1e-6)
    entropy=-(p*p.clamp_min(1e-30).log()).sum(1)
    return torch.cat(probs).numpy(),dict(locations=p.size(1),mean_peak=p.amax(1).mean().item(),
        mean_top10_mass=p.topk(10,dim=1).values.sum(1).mean().item(),
        mean_effective_locations=entropy.exp().mean().item(),mean_normalized_entropy=entropy.mean().item()/math.log(p.size(1)))

def main():
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True,parents=True)
    root=BASE.parent/'MultiBoneX_V2/dataset'
    _,va=split_rows(root)
    data=Images(root,va,False)
    assert len(data)==1826
    loader=DataLoader(data,batch_size=32)
    from copy import deepcopy
    masked=deepcopy(data)
    for im in masked.pixels:
        assert im.shape==(224,224)
        im[:11,:]=im[-11:,:]=0
        im[:,:11]=im[:,-11:]=0
    masked_loader=DataLoader(masked,batch_size=32)
    rows=[]
    border=[]
    prior=read_rows(BASE/'results/capacity/borders.csv')
    for seed,job in WIDE_JOBS+JOBS[::2]:
        d=ARCHIVE/f'pilot_seed{seed}'/job
        state=torch.load(d/'best.pt',map_location='cpu',weights_only=True)
        cfg=state['config']
        assert cfg['seed']==seed and cfg['test_size']==0 and cfg['parameters']==10843284
        net=RegionalModel(cfg['arm'],WEIGHTS)
        net.load_state_dict(state['model'])
        probs,stats=concentration(net.cuda(),loader)
        original=json.loads((d/'metrics.json').read_text())['metrics']['macro_region_auroc']
        np.testing.assert_allclose(metrics(np.asarray(data.y),probs)['macro_region_auroc'],original,atol=1e-5)
        rows.append(dict(seed=seed,arm=cfg['arm'],**stats))
        print(rows[-1],flush=True)
        if net.mode=='wide':
            score=metrics(np.asarray(data.y),predict(net,masked_loader,'cuda'))['macro_region_auroc']
            independent=float(next(r['masked'] for r in prior if r['arm']=='independent' and int(r['seed'])==seed))
            border.append(dict(seed=seed,wide=score,independent=independent,delta_pp=100*(independent-score)))
        del net,state
    write(OUT,'attention.csv',rows)
    write(OUT,'borders.csv',border)
if __name__=='__main__':main()
