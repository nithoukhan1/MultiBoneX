"""Phase 14. Fit all 21,717 MultiBoneX V2 images, including the official test partition.
All scores are training diagnostics. No validation, no test evaluation, no early stopping.
"""
import argparse
import csv
import gc
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import shutil
import statistics
import time

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader
from cross_backbone import build_cross, locate_weights, SPECS
from train_baseline import (Images, REGIONS, LABELS, metrics, network, predict,
                            atomic_save, require)

SEEDS=(17,41,73)
EPOCHS=12
BATCH=32
N=21717
RELEASE='8f5a95406f5e2ece64b007785dbb075e0d43c237809168b022ab9eee0cfc7a4e'
B3='efficientnet_b3'
B3_FILE='efficientnet_b3_rwightman-b3899882.pth'
B3_SHA='b3899882250c22946d0229d266049fcd133c169233530b36b9ffa7983988362f'
BACKBONES=(B3,'densenet121','resnet50','convnext_tiny','swin_t')
ARMS=('flat22','se22','cbam22')
PARAMS=((10730046,11026590,11025056),(6976406,7108566,7107576),
        (23553110,24079574,24077496),(27837046,27911590,27910872),
        (27536272,27610816,27610098))
JOBS={f'14{letter}{i+1}':(model,ARMS[j],PARAMS[i][j])
      for j,letter in enumerate('abc') for i,model in enumerate(BACKBONES)}
KIND='training_only_all_v2_including_official_test'
FILES=('config.json','history.json','best.pt','last.pt','final.pt',
       'training_predictions.csv','training_metrics.json')

def stem(job):
    net,arm,_=JOBS[job]
    return f'{job}_{net}_{arm}_all21717'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):
            h.update(block)
    return h.hexdigest()

def write_json(path,obj):
    tmp=path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(path)

def read(path):
    return json.loads(path.read_bytes())

def table(path,rows):
    tmp=path.with_suffix('.csv.tmp')
    with tmp.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)

def manifest(root):
    path=root.parent/'metadata/MultiBoneX_V2_SHA256_Manifest.csv'
    with path.open(encoding='utf-8-sig',newline='') as f:
        rows=sorted(csv.DictReader(f),key=lambda x:x['relative_path'])
    sig=hashlib.sha256(''.join(f"{r['relative_path']}|{r['sha256']}|{r['file_size_bytes']}\n"
                               for r in rows).encode()).hexdigest()
    require(sig==RELEASE and len(rows)==N and len({x['sha256'] for x in rows})==N,
            'Expected the official 21,717-file V2 manifest. Reattach the verified V2 release.')
    for r in rows:
        part,region,status,name=r['relative_path'].split('/')
        require(part in ('train_val','test') and region+'_'+status in LABELS,'Invalid V2 class')
        r.update(region=region,status=status,partition=part)
    require(sum(r['partition']=='test' for r in rows)==3066 and
            sum(Path(r['relative_path']).name.lower().startswith('aug_') for r in rows)==8644,
            'Unexpected V2 composition')
    return rows

def weights(net,local=None):
    if net!=B3:
        return locate_weights(net,local/SPECS[net].filename if local else None),SPECS[net].sha
    target=(local if local else Path(torch.hub.get_dir())/'checkpoints')/B3_FILE
    if not target.exists() and not local:
        target.parent.mkdir(parents=True,exist_ok=True)
        torch.hub.download_url_to_file('https://download.pytorch.org/models/'+B3_FILE,
                                       str(target),hash_prefix=B3_SHA,progress=False)
    require(sha(target)==B3_SHA,'Invalid EfficientNet weights')
    return target,B3_SHA

def build(job,path):
    net,arm,count=JOBS[job]
    if net==B3:
        model=network('flat22' if arm=='se22' else arm,path)
        if arm=='se22':
            model.features.append(torchvision.ops.SqueezeExcitation(1536,96))
    else:
        model=build_cross(net,arm,path,None)
    require(sum(t.numel() for t in model.parameters())==count,'Unexpected parameter count')
    return model

def configure(job,seed,rev):
    net,arm,count=JOBS[job]
    require(seed in SEEDS,'Unknown training seed')
    return dict(kind=KIND,job=job,backbone=net,arm=arm,parameters=count,seed=seed,commit=rev,
        train_size=N,from_train_val=18651,from_official_test=3066,offline_augmented=8644,
        validation_size=0,held_out_size=0,manifest_sha256=RELEASE,class_order=LABELS,
        weights_sha256=B3_SHA if net==B3 else SPECS[net].sha,epochs=EPOCHS,batch=BATCH,
        optimizer='AdamW',lr=.0001,weight_decay=.0001,schedule='cosine by epoch',
        loss='joint_cross_entropy',precision='float32',sampling='shuffle_without_replacement',
        image_size=224,augmentation='rotation +/-5 degrees, contrast 0.9 to 1.1',
        primary_checkpoint='final.pt',best_rule='minimum online training loss',
        python=platform.python_version(),torch=str(torch.__version__),
        torchvision=str(torchvision.__version__),gpu=torch.cuda.get_device_name(0))

def same_config(a,b):
    # Moving a recoverable job to another GPU is permitted. Record the new device by epoch.
    return {k:v for k,v in a.items() if k!='gpu'}=={k:v for k,v in b.items() if k!='gpu'}

def reseed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

def schedule(n,seed,epoch):
    order=list(range(n))
    random.Random(seed*10000+epoch).shuffle(order)
    require(sorted(order)==list(range(n)),'Missing or repeated training sample')
    return order,hashlib.sha256(np.asarray(order,dtype='<i8').tobytes()).hexdigest()

def validate_history(cfg,hist):
    n=cfg['train_size']
    require(len(hist)==cfg['epochs'],'Incomplete training')
    for epoch,h in enumerate(hist,1):
        _,plan=schedule(n,cfg['seed'],epoch)
        require(h['epoch']==epoch and h['observations']==n and h['order_sha256']==plan and
                h['updates']==math.ceil(n/cfg['batch']) and math.isfinite(h['loss']) and
                0<=h['online_joint_accuracy']<=1,'History or coverage mismatch')
        expected=cfg['lr']*(1+math.cos(math.pi*(epoch-1)/cfg['epochs']))/2
        require(math.isclose(h['lr'],expected,rel_tol=1e-6),'Schedule changed')

def fit(cfg,rows,train,plain,weight,folder,workers=2,stop_after=None):
    """Start a fresh model, or resume from the last fully committed epoch."""
    n,seed,batch=cfg['train_size'],cfg['seed'],cfg['batch']
    require(len(rows)==len(train)==len(plain)==n and train.y==plain.y,'Image mismatch')
    folder.mkdir(parents=True,exist_ok=True)
    conf=folder/'config.json'
    if conf.exists():
        require(same_config(read(conf),cfg),'Existing run has different settings')
        cfg=read(conf)
    else:
        require(not any(folder.iterdir()),'Unrecognized files in output directory')
        write_json(conf,cfg)
    reseed(seed)
    model=build(cfg['job'],weight).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg['epochs'])
    hist=[]
    last=folder/'last.pt'
    best=folder/'best.pt'
    if last.exists():
        ck=torch.load(last,map_location='cpu',weights_only=True)
        require(ck['config']==cfg,'Checkpoint configuration mismatch')
        hist=ck['history']
        require(len(hist)==ck['epoch']==ck['scheduler']['last_epoch'],'Broken recovery history')
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        sched.load_state_dict(ck['scheduler'])
        del ck
        # A stop between committing last.pt and best.pt can be repaired from last.pt.
        selected=min(hist,key=lambda h:h['loss'])['epoch']
        if selected==len(hist):
            atomic_save(dict(model=model.state_dict(),epoch=selected,config=cfg),best)
        else:
            prev=torch.load(best,map_location='cpu',weights_only=True)
            require(prev['epoch']==selected and prev['config']==cfg,'Missing matching best.pt')
            del prev
        print('Recovered',cfg['job'],'seed',seed,'after epoch',len(hist),flush=True)
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(len(hist)+1,cfg['epochs']+1):
        start=time.monotonic()
        order,order_hash=schedule(n,seed,epoch)
        key=seed*10000+epoch
        reseed(key)
        loader=DataLoader(train,batch_size=batch,sampler=order,drop_last=False,pin_memory=True,
                          generator=torch.Generator().manual_seed(key),num_workers=workers)
        model.train()
        loss_sum=correct=seen=updates=0
        lr=opt.param_groups[0]['lr']
        for x,y in loader:
            x,y=x.cuda(non_blocking=True),y.cuda(non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits=model(x)
            loss=torch.nn.functional.cross_entropy(logits,y)
            value=loss.item()
            require(math.isfinite(value),'Nonfinite loss')
            loss.backward()
            opt.step()
            loss_sum+=value*len(y)
            correct+=int((logits.detach().argmax(1)==y).sum().item())
            seen+=len(y)
            updates+=1
        require(seen==n and updates==math.ceil(n/batch),'Epoch did not include every image')
        sched.step()
        h=dict(epoch=epoch,observations=seen,updates=updates,order_sha256=order_hash,
               lr=lr,loss=loss_sum/n,online_joint_accuracy=correct/n,
               gpu=torch.cuda.get_device_name(0),seconds=round(time.monotonic()-start,2),
               peak_mib=round(torch.cuda.max_memory_allocated()/2**20,2))
        hist.append(h)
        atomic_save(dict(config=cfg,model=model.state_dict(),epoch=epoch,history=hist,
                         optimizer=opt.state_dict(),scheduler=sched.state_dict()),last)
        if min(hist,key=lambda v:v['loss'])['epoch']==epoch:
            atomic_save(dict(model=model.state_dict(),epoch=epoch,config=cfg),best)
        write_json(folder/'history.json',hist)
        print(cfg['job'],seed,'epoch',epoch,'/',cfg['epochs'],h,flush=True)
        if stop_after==epoch:
            return
    validate_history(cfg,hist)
    write_json(folder/'history.json',hist)
    final=folder/'final.pt'
    atomic_save(dict(model=model.state_dict(),epoch=len(hist),config=cfg),final)
    del opt,sched,model
    torch.cuda.empty_cache()
    ck=torch.load(final,map_location='cpu',weights_only=True)
    require(ck['config']==cfg and ck['epoch']==cfg['epochs'],'Final checkpoint metadata mismatch')
    model=build(cfg['job'],weight)
    model.load_state_dict(ck['model'],strict=True)
    del ck
    loader=DataLoader(plain,batch_size=batch,shuffle=False,drop_last=False,
                      pin_memory=True,num_workers=workers)
    p=predict(model.cuda().eval(),loader,'cuda')
    require(p.shape==(n,22) and np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-5),
            'Invalid in-sample scores')
    y=np.asarray(plain.y)
    measures=metrics(y,p)
    # There is no validation partition for threshold selection.
    measures.pop('threshold',None)
    measures.pop('validation_threshold',None)
    report=dict(kind=cfg['kind'],seed=seed,job=cfg['job'],checkpoint='final.pt',
                best_training_loss_epoch=min(hist,key=lambda h:h['loss'])['epoch'],
                final_reload_passed=True,observations=n,metrics=measures)
    write_json(folder/'training_metrics.json',report)
    pred=folder/'training_predictions.csv'
    with pred.open('w',newline='',encoding='utf8') as f:
        writer=csv.writer(f)
        writer.writerow(['sha256','region','status','positive_probability','winning_class']+LABELS)
        for r,v in zip(rows,p):
            writer.writerow([r['sha256'],r['region'],r['status'],float(v[1::2].sum()),
                             LABELS[int(v.argmax())],*map(float,v)])
    write_json(folder/'checksums.json',{name:sha(folder/name) for name in FILES})

def verify(folder,cfg):
    sums=read(folder/'checksums.json')
    require(set(sums)==set(FILES),'Missing outputs')
    for fname,expected in sums.items():
        require(sha(folder/fname)==expected,'Damaged output '+str(folder/fname))
    require(same_config(read(folder/'config.json'),cfg),'Run metadata mismatch')
    hist=read(folder/'history.json')
    validate_history(cfg,hist)
    rep=read(folder/'training_metrics.json')
    require(rep['kind']==cfg['kind'] and rep['seed']==cfg['seed'] and rep['job']==cfg['job']
            and rep['observations']==cfg['train_size'] and rep['final_reload_passed']
            and rep['best_training_loss_epoch']==min(hist,key=lambda v:v['loss'])['epoch'],
            'Training receipt mismatch')
    result=dict(job=cfg['job'],kind=cfg['kind'],seed=cfg['seed'],images=cfg['train_size'],
        epochs=len(hist),updates=sum(h['updates'] for h in hist),best_loss_epoch=rep['best_training_loss_epoch'],
        seconds=round(sum(h['seconds'] for h in hist),2),peak_mib=max(h['peak_mib'] for h in hist),
        final_sha256=sums['final.pt'],checksums_sha256=sha(folder/'checksums.json'))
    for m in ('joint_accuracy','joint_macro_f1','macro_region_auroc','overall_auroc','brier'):
        v=rep['metrics'][m]
        require(math.isfinite(v) and 0<=v<=1,'Invalid apparent performance')
        result['train_'+m]=v
    return result

def run(job,root,work,rev,local=None,restore=None,workers=2):
    require(torch.cuda.is_available(),'GPU required')
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    group=work/stem(job)
    if restore is not None and not group.exists():
        require(restore.name==group.name and restore.is_dir(),'Point RESTORE at the matching saved job directory')
        shutil.copytree(restore,group)
    group.mkdir(parents=True,exist_ok=True)
    rows=manifest(root)
    print(KIND,job,'N =',len(rows),'no holdout. Checking every image digest.',flush=True)
    train=Images(root,rows,True)
    # Reuse decoded pixels for the deterministic in-sample pass.
    plain=Images(root,[],False)
    plain.pixels=train.pixels
    plain.y=train.y
    weight,digest=weights(JOBS[job][0],local)
    write_json(group/'coverage.json',dict(kind=KIND,manifest_sha256=RELEASE,images=N,
               train_val=18651,official_test_in_training=3066,augmented=8644,held_out=0,
               class_counts={c:train.y.count(i) for i,c in enumerate(LABELS)}))
    results=[]
    for idx,seed in enumerate(SEEDS,1):
        print('PHASE 14',job.upper(),idx,'of 3, seed',seed,flush=True)
        cfg=configure(job,seed,rev)
        require(cfg['weights_sha256']==digest,'Unexpected initialization')
        folder=group/f'seed{seed}'
        if not (folder/'checksums.json').is_file():
            fit(cfg,rows,train,plain,weight,folder,workers)
        row=verify(folder,cfg)
        results.append(row)
        table(group/'seeds.csv',results)
        print('VERIFIED ALL-IMAGE SEED',job,seed,row,flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    require(len({r['final_sha256'] for r in results})==3,'Repeated final checkpoint')
    aggregate={}
    for k in results[0]:
        if k.startswith('train_'):
            values=[r[k] for r in results]
            aggregate[k]=dict(mean=statistics.mean(values),sample_sd=statistics.stdev(values))
    write_json(group/'summary.json',dict(kind=KIND,job=job,revision=rev,seeds=list(SEEDS),
        seeds_csv_sha256=sha(group/'seeds.csv'),training_only=aggregate))
    print('VERIFIED PHASE 14 GROUP',job.upper(),list(SEEDS),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job',required=True,choices=JOBS)
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--work',required=True,type=Path)
    parser.add_argument('--revision',required=True)
    parser.add_argument('--weights-dir',type=Path)
    parser.add_argument('--restore',type=Path)
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    run(args.job,args.root,args.work,args.revision,args.weights_dir,args.restore,args.workers)
