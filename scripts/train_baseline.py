"""MultiBoneX V2 development baselines. The official test images are never opened."""
import argparse, csv, hashlib, io, json, os, platform, random, time, tempfile
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import transforms as T
from torchvision.models import efficientnet_b3, EfficientNet_B3_Weights
from PIL import Image
from sklearn.metrics import roc_auc_score, f1_score, roc_curve, average_precision_score, confusion_matrix
from v2_split import make_split

SPLIT = '7bea5dfc28d475c1d085c530a9a117f4e6e7edfb0bb927c90fd544cf5e267fc8'
REGIONS = ['Elbow','Finger','Forearm','Hand','Humerus','LegANKLE','LegFOOT','LegHIP','LegKNEE','Shoulder','Wrist']
LABELS = [r+'_'+s for r in REGIONS for s in ('negative','positive')]
def digest(data):
    return hashlib.sha256(data).hexdigest()

def require(condition,message):
    if not condition:
        raise RuntimeError(message)

def save_json(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf8')

def split_rows(root,manifest=None):
    if manifest:
        data=Path(manifest).read_bytes()
    else:
        # Recreate the exact 01_make_splits manifest from the two mounted metadata files.
        with (root.parent/'metadata/MultiBoneX_V2_SHA256_Manifest.csv').open(encoding='utf-8-sig') as f:
            rows=[(r['relative_path'],int(r['file_size_bytes']),r['sha256']) for r in csv.DictReader(f)]
        with (root.parent/'reports/duplicate_analysis/perceptual_near_duplicate_candidates.csv').open(encoding='utf-8-sig') as f:
            edges=[[r['file_1'],r['file_2']] for r in csv.DictReader(f)]
        with tempfile.TemporaryDirectory() as d:
            make_split(rows,edges,17,Path(d))
            data=(Path(d)/'V2_split.csv').read_bytes()
    require(digest(data)==SPLIT,'Wrong split. Use the original V2_split.csv from job 01.')
    rows=list(csv.DictReader(io.StringIO(data.decode())))
    tr,va=([r for r in rows if r['split']==s] for s in ['train','validation'])
    require((len(tr),len(va))==(7306,1826),'Unexpected data counts')
    require(not ({r['family'] for r in tr}&{r['family'] for r in va}),'Group overlap')
    for r in tr+va:
        require(r['relative_path'].startswith('train_val/') and not Path(r['relative_path']).name.startswith('aug_'),'Invalid development path')
    return tr,va

def preload(root,rows):
    def read(r):
        data=(root/r['relative_path']).read_bytes()
        require(digest(data)==r['sha256'],'Development image digest mismatch')
        with Image.open(io.BytesIO(data)) as im:
            require(im.size==(224,224),'Expected 224 pixel images')
            gray=Image.alpha_composite(Image.new('RGBA',im.size,(0,0,0,255)),im.convert('RGBA')).convert('L')
            return np.asarray(gray).copy()
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(read,rows))

class Images(Dataset):
    def __init__(self,root,rows,train):
        self.pixels=preload(root,rows)
        self.y=[LABELS.index(r['region']+'_'+r['status']) for r in rows]
        ops=[T.RandomRotation(5,interpolation=T.InterpolationMode.BILINEAR),T.ColorJitter(contrast=(.9,1.1))] if train else []
        self.transform=T.Compose(ops+[T.Grayscale(3),T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])
    def __len__(self):
        return len(self.y)
    def __getitem__(self,i):
        return self.transform(Image.fromarray(self.pixels[i])), self.y[i]

class CBAM(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.channel=nn.Sequential(nn.Conv2d(c,c//16,1,bias=False),nn.ReLU(),nn.Conv2d(c//16,c,1,bias=False))
        self.spatial=nn.Conv2d(2,1,7,padding=3,bias=False)
    def forward(self,x):
        x=x*torch.sigmoid(self.channel(x.mean((2,3),True))+self.channel(x.amax((2,3),True)))
        return x*torch.sigmoid(self.spatial(torch.cat([x.mean(1,True),x.amax(1,True)],1)))

def network(arm,weights):
    m=efficientnet_b3(weights=None)
    m.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    m.classifier[1]=nn.Linear(1536,2 if arm=='binary' else 22)
    if arm=='cbam22':
        m.features.append(CBAM(1536))
    return m

@torch.no_grad()
def predict(model,loader,device):
    model.eval()
    return torch.cat([model(x.to(device)).softmax(1).cpu() for x,_ in loader]).numpy()

def metrics(y,probs):
    region=y//2
    target=y%2
    pos=probs[:,1::2].sum(axis=1)
    winner=probs.argmax(1)
    scores={r:float(roc_auc_score(target[region==i],pos[region==i])) for i,r in enumerate(REGIONS)}
    fp,tp,th=roc_curve(target,pos,drop_intermediate=False)
    j=max((i for i in range(len(th)) if fp[i]<=.20 and np.isfinite(th[i])),
          key=lambda i:(tp[i],-fp[i],th[i]),default=None)
    cutoff=float(th[j]) if j is not None else 1.000001
    def binary_rates(pred):
        tn,fp,fn,tp=confusion_matrix(target,pred,labels=[0,1]).ravel()
        return dict(sensitivity=float(tp/(tp+fn)),specificity=float(tn/(tn+fp)),
                    tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))
    out=dict(macro_region_auroc=float(np.mean(list(scores.values()))),regional_auroc=scores,
        overall_auroc=float(roc_auc_score(target,pos)),average_precision=float(average_precision_score(target,pos)),
        brier=float(np.mean((pos-target)**2)),threshold=cutoff,
        validation_threshold=binary_rates(pos>=cutoff),fixed_half=binary_rates(pos>=.5),
        winning_class_status=binary_rates(winner%2))
    if probs.shape[1]==22:
        anatomy=probs.reshape(-1,11,2).sum(2).argmax(1)
        out.update(joint_accuracy=float((winner==y).mean()),joint_macro_f1=float(f1_score(y,winner,average='macro',zero_division=0)),
            anatomy_accuracy=float((anatomy==region).mean()),anatomy_macro_f1=float(f1_score(region,anatomy,average='macro',zero_division=0)),
            joint_errors={k:int(v) for k,v in zip(['both_correct','status_only','region_only','both_wrong'],
               np.bincount(2*(winner//2!=region)+(winner%2!=target),minlength=4))})
    return out

def atomic_save(state,path):
    tmp=path.with_suffix('.tmp')
    torch.save(state,tmp)
    tmp.replace(path)

def train(a):
    started=time.monotonic()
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
    weights=Path(a.weights) if a.weights else Path(torch.hub.get_dir())/'checkpoints'/Path(EfficientNet_B3_Weights.IMAGENET1K_V1.url).name
    if not weights.exists() and not a.weights:
        weights.parent.mkdir(exist_ok=True,parents=True)
        torch.hub.download_url_to_file(EfficientNet_B3_Weights.IMAGENET1K_V1.url,str(weights),hash_prefix='b3899882')
    wsha=digest(weights.read_bytes())
    require(wsha=='b3899882250c22946d0229d266049fcd133c169233530b36b9ffa7983988362f','ImageNet B3 weight integrity failure')
    model=network(a.arm,weights).to(device)
    cfg=dict(arm=a.arm,seed=a.seed,split_sha256=SPLIT,weights_sha256=wsha,commit=a.commit,
             epochs=a.epochs,patience=7,batch=a.batch,lr=.0001,weight_decay=.0001,
             torch=str(torch.__version__),torchvision=str(torchvision.__version__),gpu=torch.cuda.get_device_name(),
             python=platform.python_version(),class_order=LABELS if a.arm!='binary' else ['negative','positive'],
             joint_target_order=LABELS,quick=a.quick,train_size=len(tr),validation_size=0 if a.quick else len(va),
             test_size=0,parameters=sum(p.numel() for p in model.parameters()))
    save_json(out/'config.json',cfg)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,a.epochs)
    scaler=torch.amp.GradScaler('cuda')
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
        loader=DataLoader(data,batch_size=a.batch,shuffle=True,generator=g,num_workers=a.workers,pin_memory=True)
        model.train()
        running=0.
        now=time.monotonic()
        lr=optimizer.param_groups[0]['lr']
        for x,label in loader:
            x,label=x.to(device,non_blocking=True),label.to(device,non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                output=model(x)
                loss=nn.functional.cross_entropy(output,label%2 if a.arm=='binary' else label)
            require(torch.isfinite(loss).item(),'Nonfinite loss')
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running+=loss.item()*len(label)
        scheduler.step()
        prob=predict(model,val_loader,device)
        require(np.isfinite(prob).all(),'Nonfinite scores')
        score=metrics(y,prob)
        target=y%2 if a.arm=='binary' else y
        epoch_log=dict(epoch=epoch,lr=lr,train_loss=running/len(data),
            validation_loss=float(-np.log(prob[np.arange(len(y)),target].clip(1e-12)).mean()),
            macro_region_auroc=score['macro_region_auroc'],seconds=round(time.monotonic()-now,2))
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
    prob=predict(model,val_loader,device)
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
    p.add_argument('--arm',required=True,choices=['binary','flat22','cbam22'])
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
