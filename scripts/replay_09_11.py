"""Replay each best checkpoint against the exact ordered validation set. No test inputs."""
from pathlib import Path
import csv, io, hashlib, json, zipfile, traceback, time
import numpy as np
import torch
from train_baseline import Images,split_rows,LABELS,SPLIT,metrics,predict as flat_predict
from train_pilot import build_flat,RegionalModel,RegionalHead,predict
from cross_backbone import SPECS,build_cross,locate_weights
from build_group_a import BASE, JOBS, PARAMS, REV

def runs():
    for label,arm,s in JOBS:
        stem=f'{label}_{arm}_seed{s}'
        yield dict(id=label,phase='09',stem=stem,method=arm,seed=s,revision=REV,
            notebook=f'notebooks/{stem}.ipynb',parameters=PARAMS[arm],archive_prefix=f'{arm}-seed{s}',backbone='efficientnet_b3')
    for ph in ('10','11'):
        with (BASE/'notebooks'/('phase'+ph)/'runs.csv').open(encoding='utf8') as f:
            yield from csv.DictReader(f)

def dest(r):
    return BASE/'artifacts'/('pilot_seed'+str(r['seed']))/r['stem']

def model_for(net,arm):
    if net in SPECS:
        weights=locate_weights(net,BASE/'artifacts'/SPECS[net].filename)
        return build_cross(net,arm,weights,RegionalHead)
    assert net=='efficientnet_b3'
    return (RegionalModel if arm=='uniform' else build_flat)(arm,BASE/'artifacts/efficientnet_b3_rwightman-b3899882.pth')

def replay(r,batches,va,y):
    folder=dest(r)
    folder.mkdir(parents=True,exist_ok=True)
    arm=r['method']
    pr=r['archive_prefix']+'/'
    with zipfile.ZipFile(BASE/'output'/(r['stem']+'.zip')) as z:
        sums=json.loads(z.read(pr+'checksums.json'))
        out=folder/'replay.json'
        if out.exists() and json.loads(out.read_text())['sums']==sums and (folder/'best.pt').is_file():
            return 'prior replay'
        def checked(k):
            data=z.read(pr+k)
            assert hashlib.sha256(data).hexdigest()==sums[k]
            return data
        cfg=json.loads(checked('config.json'))
        saved=json.loads(checked('metrics.json'))
        data=checked('best.pt')
        ck=torch.load(io.BytesIO(data),map_location='cpu',weights_only=True)
        rows=list(csv.DictReader(io.StringIO(checked('validation_predictions.csv').decode())))
    assert ck['config']==cfg and ck['epoch']==saved['best_epoch']
    assert cfg['commit']==r['revision'] and cfg['arm']==arm and cfg['seed']==int(r['seed'])
    assert cfg['split_sha256']==SPLIT and cfg['test_size']==0 and cfg.get('backbone','efficientnet_b3')==r['backbone']
    assert [i['sha256'] for i in va]==[i['sha256'] for i in rows]
    probs=np.array([[float(row[k]) for k in cfg['class_order']] for row in rows],dtype=np.float32)
    model=model_for(r['backbone'],arm)
    model.load_state_dict(ck['model'],strict=True)
    model.cuda().eval()
    infer=predict if arm in ('independent','wide','uniform') else flat_predict
    with torch.inference_mode():
        result=infer(model,batches,'cuda')
    diff=float(np.abs(result-probs).max())
    changes=int(np.sum(probs.argmax(1)!=result.argmax(1)))
    score=metrics(y,result)['macro_region_auroc']
    assert diff<.001 and abs(score-saved['metrics']['macro_region_auroc'])<.0001,(diff,changes,score)
    best=folder/'best.pt'
    if best.exists():
        assert hashlib.sha256(best.read_bytes()).hexdigest()==sums['best.pt']
    else:
        best.write_bytes(data)
    rec=dict(sums=sums,replayed=len(rows),max_abs_probability_delta=diff,winner_changes=changes,replay_macro=score)
    out.write_text(json.dumps(rec,indent=2))
    return (diff,changes,score)

if __name__=='__main__':
    torch.set_num_threads(3)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    root=BASE.parent/'MultiBoneX_V2/dataset'
    _,va=split_rows(root)
    validation=Images(root,va,False)
    y=np.array(validation.y)
    batches=[(torch.stack([validation[i][0] for i in range(j,min(j+32,len(va)))]).cuda(),None)
             for j in range(0,len(va),32)]
    failures=[]
    for i,r in enumerate(runs(),1):
        start=time.time()
        try:
            print(i,r['id'],replay(r,batches,va,y),round(time.time()-start,1),flush=True)
        except Exception:
            traceback.print_exc()
            failures.append(r['id'])
    print('Failed',failures,flush=True)
    assert not failures
