"""Controlled MultiBoneX V2 pilot. Shared validation metrics and split with seed-17 baselines."""
import argparse, csv, json, random, time
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.models import efficientnet_b3, EfficientNet_B3_Weights
import torchvision, platform
from train_baseline import (SPLIT,REGIONS,LABELS,Images,split_rows,metrics,atomic_save,
                            save_json,digest,require)

FLAT_ARMS=('cbam22','flat22','se22','binary')
RESIDUAL_ARMS=('residual','residual_rank','residual_uniform','residual_swap')
ARMS=('late','early','late_rank','early_rank','independent','shared','wide','uniform')+FLAT_ARMS+RESIDUAL_ARMS

def build_flat(arm,weights):
    from train_baseline import network
    if arm not in FLAT_ARMS:
        raise ValueError(arm)
    model=network('flat22' if arm=='se22' else arm,weights)
    if arm=='se22':
        # Extra terminal channel gate, in addition to B3's internal SE blocks.
        model.features.append(torchvision.ops.SqueezeExcitation(1536,96))
    return model

class RegionalHead(nn.Module):
    def __init__(self,arm,local_channels,global_channels,encoder=None):
        super().__init__()
        if encoder is not None:
            self.encoder=encoder
        self.anatomy=nn.Linear(global_channels,11)
        self.local=nn.Conv2d(local_channels,128,1)
        self.emb=nn.Embedding(11,32)
        self.status=nn.Sequential(nn.Linear(160,128),nn.SiLU(),nn.Linear(128,1))
        self.mode=arm.split('_')[0]
        if self.mode in ('independent','shared','wide'):
            self.scorers=nn.ModuleList([nn.Sequential(nn.Linear(128,64),nn.Tanh(),nn.Linear(64,1,bias=False)) for _ in REGIONS])
        elif self.mode!='uniform':
            self.token=nn.Linear(128,64)
            self.query=nn.Linear(32,64,bias=False)
            self.score=nn.Linear(64,1,bias=False)

    def classify(self,h,global_features):
        a=self.anatomy(global_features).float()
        e=self.emb.weight
        if self.mode=='uniform':
            # Same projected grid and classifier as independent attention.
            z=h.mean(1,keepdim=True).expand(-1,11,-1)
            return a,self.status(torch.cat([z,e.expand(len(h),-1,-1)],dim=-1)).squeeze(-1).float()
        if self.mode in ('independent','shared','wide'):
            scores=torch.cat([s(h) for s in self.scorers],dim=2).transpose(1,2)
            if self.mode=='wide':
                # One 704-unit scorer in 11 blocks. Match initial score scale in expectation.
                scores=scores.sum(dim=1,keepdim=True)/(len(self.scorers)**0.5)
        else:
            # A common offset in the late arm preserves the same parameter count.
            # All region candidates then share one location distribution.
            codes=e if self.mode=='early' else e.mean(0,keepdim=True)
            u=self.token(h)[:,None,:,:]+self.query(codes)[None,:,None,:]
            scores=self.score(torch.tanh(u)).squeeze(-1)
        w=scores.float().softmax(-1).expand(-1,11,-1)
        if self.mode=='shared':
            # Train all eleven scorers, giving each candidate the same mean attention map.
            w=w.mean(dim=1,keepdim=True).expand_as(w)
        z=w@h
        logits=self.status(torch.cat([z,e.expand(len(h),-1,-1)],dim=-1)).squeeze(-1).float()
        return a,logits

class RegionalModel(RegionalHead):
    def __init__(self,arm,weights,final_grid=False):
        base=efficientnet_b3(weights=None)
        base.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
        super().__init__(arm,1536 if final_grid else 136,1536,base.features)
        self.final_grid=final_grid

    def forward(self,x):
        for i,layer in enumerate(self.encoder):
            x=layer(x)
            if i==5 and not self.final_grid:
                h=self.local(x).flatten(2).transpose(1,2)
        if self.final_grid:
            require(tuple(x.shape[1:])==(1536,7,7),'Expected final EfficientNet-B3 feature grid')
            h=self.local(x).flatten(2).transpose(1,2)
        return self.classify(h,x.mean((2,3)))

def pair_schedule(rows,batch,seed):
    """Negative, positive pairs at batch start, then singles. No repetition or discarded images."""
    rng=random.Random(seed)
    pairs,singles=[],[]
    per_region={}
    for region in REGIONS:
        neg,pos=([i for i,r in enumerate(rows) if r['region']==region and r['status']==s]
                 for s in ['negative','positive'])
        rng.shuffle(neg)
        rng.shuffle(pos)
        n=0
        for j in pos:
            for k in range(len(neg)-1,-1,-1):
                if rows[neg[k]]['family']!=rows[j]['family']:
                    pairs.append((neg.pop(k),j))
                    n+=1
                    break
            else:
                singles.append(j)
        singles.extend(neg)
        per_region[region]=n
    rng.shuffle(pairs)
    rng.shuffle(singles)
    require(batch%2==0 and batch>=2,'Use an even physical batch')
    # Allocate pairs across batches in proportion to available two-image slots.
    plan=[]
    num=len(pairs)
    slots=len(rows)//2
    pos=0
    for start in range(0,len(rows),batch):
        size=min(batch,len(rows)-start)
        end=((start+size)//2)*num//slots
        ids=[i for pair in pairs[pos:end] for i in pair]
        ids.extend(singles.pop() for _ in range(size-len(ids)))
        plan.append((ids,end-pos))
        pos=end
    require(pos==num and not singles,'Inconsistent batch plan')
    require(sorted(i for ids,_ in plan for i in ids)==list(range(len(rows))),'Sample coverage error')
    return plan,per_region

def objective(a,t,label,npairs,weight):
    reg=label//2
    logits=t.gather(1,reg[:,None]).squeeze(1)
    anatomy=F.cross_entropy(a,reg)
    status=F.binary_cross_entropy_with_logits(logits,(label%2).float())
    s=logits[:npairs*2]
    rank=F.softplus(s[::2]-s[1::2]).mean() if npairs else logits.new_zeros(())
    return anatomy+status+weight*rank,torch.stack([anatomy,status,rank]).detach()

@torch.no_grad()
def predict(model,loader,device):
    model.eval()
    result=[]
    for x,_ in loader:
        a,t=model(x.to(device))
        q=t.sigmoid()
        joint=a.softmax(1).unsqueeze(-1)*torch.stack([1-q,q],-1)
        result.append(joint.flatten(1).cpu())
    probs=torch.cat(result).numpy()
    require(np.allclose(probs.sum(1),1,atol=1e-6),'Joint mass error')
    return probs

def train(a):
    started=time.monotonic()
    final_grid=getattr(a,'final_grid',False)
    residual=a.arm in RESIDUAL_ARMS
    if residual:
        import residual13
        require(final_grid and a.backbone=='convnext_tiny','Phase 13 requires the final ConvNeXt-Tiny grid')
    if final_grid:
        net=getattr(a,'backbone',None)
        require((a.arm in ('wide','independent') and net in (None,'convnext_tiny')) or
                (a.arm=='uniform' and net=='convnext_tiny') or residual,
                'Unsupported backbone or pooling method for the final grid')
    root,out=Path(a.root),Path(a.out)
    out.mkdir(parents=True,exist_ok=True)
    require(not (out/'last.pt').exists() or a.resume,'Use a fresh run folder or --resume')
    require(torch.cuda.is_available(),'GPU required for this training job')
    device=torch.device('cuda')
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    tr,va=split_rows(root,a.manifest)
    if a.quick:
        # Both sides of the plumbing check use training cases only.
        by_class=[[r for r in tr if r['region']+'_'+r['status']==c] for c in LABELS]
        tr=[r for group in by_class for r in group[:2]]
        va=[group[2] for group in by_class]
    print('Loading verified inputs',len(tr),len(va),'test images opened: 0',flush=True)
    data=Images(root,tr,True)
    valid=Images(root,va,False)
    val_loader=DataLoader(valid,batch_size=a.batch,shuffle=False,num_workers=0,pin_memory=True)
    backbone=getattr(a,'backbone',None)
    if backbone:
        from cross_backbone import build_cross, locate_weights, SPECS
        weights=locate_weights(backbone,a.weights)
        wsha=SPECS[backbone].sha
    else:
        weights=Path(a.weights) if a.weights else Path(torch.hub.get_dir())/'checkpoints'/Path(EfficientNet_B3_Weights.IMAGENET1K_V1.url).name
        if not weights.exists() and not a.weights:
            weights.parent.mkdir(exist_ok=True,parents=True)
            torch.hub.download_url_to_file(EfficientNet_B3_Weights.IMAGENET1K_V1.url,str(weights),hash_prefix='b3899882')
        wsha=digest(weights.read_bytes())
        require(wsha=='b3899882250c22946d0229d266049fcd133c169233530b36b9ffa7983988362f','ImageNet B3 weight integrity failure')
    rank_weight=0.10 if a.arm.endswith('_rank') else 0.0
    flat=a.arm in FLAT_ARMS
    binary=a.arm=='binary'
    if backbone:
        if residual:
            model=build_cross(backbone,'independent',weights,residual13.residual_head(RegionalHead),final_grid=True).to(device)
        else:
            model=build_cross(backbone,a.arm,weights,RegionalHead,final_grid=final_grid).to(device)
        from train_baseline import predict as flat_predict
        infer=flat_predict if flat else predict
    elif flat:
        from train_baseline import predict as infer
        model=build_flat(a.arm,weights).to(device)
    else:
        model=RegionalModel(a.arm,weights,final_grid=final_grid).to(device)
        infer=predict
    loss_names=['binary_cross_entropy_2logits' if binary else 'joint_cross_entropy'] if flat else ['anatomy','status','rank_unweighted']
    cfg=dict(arm=a.arm,precision='float32',ranking_weight=rank_weight,sampler='same-region disjoint pairs v1',seed=a.seed,split_sha256=SPLIT,weights_sha256=wsha,commit=a.commit,
             epochs=a.epochs,patience=7,batch=a.batch,lr=.0001,weight_decay=.0001,
             torch=str(torch.__version__),torchvision=str(torchvision.__version__),gpu=torch.cuda.get_device_name(),
             python=platform.python_version(),class_order=['negative','positive'] if binary else LABELS,
             joint_target_order=LABELS,quick=a.quick,train_size=len(tr),validation_size=0 if a.quick else len(va),
             test_size=0,parameters=sum(p.numel() for p in model.parameters()))
    if backbone:
        cfg.update(backbone=backbone,pretraining='IMAGENET1K_V1',
                   local_channels=SPECS[backbone].local,global_channels=SPECS[backbone].final)
    if final_grid:
        channels=SPECS[backbone].final if backbone else 1536
        cfg.update(backbone=backbone or 'efficientnet_b3',pretraining='IMAGENET1K_V1',
                   local_channels=channels,global_channels=channels,status_stage='final',
                   status_grid=[7,7],projection_channels=128)
        if a.arm=='uniform':
            cfg.update(status_pooling='uniform_mean',spatial_locations=49,attention_scorers=0)
    if residual:
        cfg.update(residual13.configure(a.arm))
        loss_names=residual13.PARTS
    save_json(out/'config.json',cfg)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,a.epochs)
    scaler=torch.amp.GradScaler('cuda',enabled=False)
    start=1
    best=-1.
    chosen=0
    history=[]
    if a.resume:
        ck=torch.load(a.resume,map_location='cpu',weights_only=True)
        require(ck['config']==cfg,'Cannot resume with a different configuration')
        model.load_state_dict(ck['model'])
        optimizer.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['scheduler'])
        scaler.load_state_dict(ck['scaler'])
        start=ck['epoch']+1
        best,chosen,history=ck['best'],ck['chosen'],ck['history']
        prior=Path(a.resume).with_name('best.pt')
        saved=torch.load(prior,map_location='cpu',weights_only=True)
        require(saved['config']==cfg and saved['epoch']==chosen,'Best checkpoint mismatch')
        if prior.resolve()!=(out/'best.pt').resolve():
            atomic_save(saved,out/'best.pt')
        del ck,saved
    y=np.asarray(valid.y)

    for epoch in range(start,a.epochs+1):
        if epoch-chosen>cfg['patience'] or (a.stop_after and epoch>a.stop_after):
            break
        # Epoch-specific seeds make resuming at an epoch boundary independent of earlier loaders.
        torch.manual_seed(a.seed+epoch)
        random.seed(a.seed+epoch)
        np.random.seed(a.seed+epoch)
        g=torch.Generator().manual_seed(a.seed+epoch)
        plan,per_region=pair_schedule(tr,a.batch,a.seed+epoch)
        plan_hash=digest(json.dumps(plan,separators=(',',':')).encode())
        loader=DataLoader(data,batch_sampler=[ids for ids,_ in plan],generator=g,num_workers=a.workers,pin_memory=True)
        components=torch.zeros(len(loss_names),device=device)
        swap_count=torch.zeros((),device=device)
        model.train()
        running=0.
        now=time.monotonic()
        lr=optimizer.param_groups[0]['lr']
        for step,(x,label) in enumerate(loader):
            x,label=x.to(device,non_blocking=True),label.to(device,non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if flat:
                loss=F.cross_entropy(model(x),label%2 if binary else label)
                parts=loss.detach().reshape(1)
            elif residual:
                loss,parts,swaps=residual13.objective(model.head,model(x),label,plan[step][1],a.arm)
                swap_count+=swaps
            else:
                a_logits,t=model(x)
                loss,parts=objective(a_logits,t,label,plan[step][1],rank_weight)
            components+=parts*len(label)
            require(torch.isfinite(loss).item(),'Nonfinite loss')
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running+=loss.item()*len(label)
        scheduler.step()
        prob=infer(model,val_loader,device)
        require(np.isfinite(prob).all(),'Nonfinite scores')
        score=metrics(y,prob)
        # Keep region labels for AUROC, but use binary targets to index two-logit outputs.
        target=y%2 if binary else y
        epoch_log=dict(epoch=epoch,plan_sha256=plan_hash,pairs_by_region=per_region,
            component_losses=dict(zip(loss_names,(components/len(data)).tolist())),lr=lr,train_loss=running/len(data),
            validation_loss=float(-np.log(prob[np.arange(len(y)),target].clip(1e-12)).mean()),
            macro_region_auroc=score['macro_region_auroc'],seconds=round(time.monotonic()-now,2))
        if a.arm=='residual_swap':
            epoch_log['swap_stronger_pairs']=int(swap_count.item())
            epoch_log['swap_stronger_fraction']=swap_count.item()/max(1,sum(per_region.values()))
        history.append(epoch_log)
        print(epoch_log,flush=True)
        if score['macro_region_auroc']>best:
            best,chosen=score['macro_region_auroc'],epoch
            atomic_save(dict(model=model.state_dict(),config=cfg,epoch=epoch,score=score),out/'best.pt')
        atomic_save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
           scaler=scaler.state_dict(),epoch=epoch,best=best,chosen=chosen,config=cfg,history=history,
           torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),out/'last.pt')
        save_json(out/'history.json',history)
    require(chosen>0,'No checkpoint selected')
    bp=torch.load(out/'best.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(bp['model'])
    prob=infer(model,val_loader,device)
    score=metrics(y,prob)
    require(abs(best-score['macro_region_auroc'])<1e-5,'Best checkpoint parity failed')
    with (out/'validation_predictions.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['sha256','family','region','status','positive_probability','winning_class']+cfg['class_order'])
        for row,p in zip(va,prob):
            w.writerow([row['sha256'],row['family'],row['region'],row['status'],float(p[1::2].sum()),
                        cfg['class_order'][int(p.argmax())],*map(float,p)])
    save_json(out/'history.json',history)
    summary=dict(kind='training_fixture_only' if a.quick else 'validation_only',arm=a.arm,best_epoch=chosen,
        best_reload_passed=True,epochs_run=len(history),metrics=score,seconds=round(time.monotonic()-started,1),
        peak_mib=torch.cuda.max_memory_allocated()/2**20,split_sha256=SPLIT)
    save_json(out/'metrics.json',summary)
    sums={p.name:digest(p.read_bytes()) for p in sorted(out.iterdir()) if p.is_file() and p.name!='checksums.json'}
    save_json(out/'checksums.json',sums)
    print('Finished',summary['kind'],a.arm,'best epoch',chosen,'mean within-region AUROC',best,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True)
    p.add_argument('--manifest')
    p.add_argument('--out',required=True)
    p.add_argument('--arm',required=True,choices=ARMS)
    p.add_argument('--final-grid',action='store_true',help='Pool final 7x7 features for status classification')
    p.add_argument('--backbone',choices=['densenet121','resnet50','convnext_tiny','swin_t'])
    p.add_argument('--seed',type=int,default=17)
    p.add_argument('--epochs',type=int,default=35)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--weights')
    p.add_argument('--commit',default='local')
    p.add_argument('--resume')
    p.add_argument('--stop-after',type=int)
    p.add_argument('--quick',action='store_true',help='Only use training fixtures and never interpret metrics')
    train(p.parse_args())
