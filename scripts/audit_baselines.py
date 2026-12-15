"""Verify saved baseline versions and replay validation without loading test images."""
from pathlib import Path
import numpy as np, csv, json, zipfile, shutil, hashlib
from train_baseline import SPLIT, LABELS, split_rows, Images, DataLoader, network, torch, predict, metrics
BASE=Path(__file__).resolve().parents[1]
RUNS=BASE/'artifacts'/'baselines'
JOBS=['03a_cbam22','03b_flat22','03c_binary']
def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: check(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,atol=2e-7,rtol=1e-6)
def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()
def code(p):
    return [''.join(c['source']).strip() for c in json.loads(p.read_bytes())['cells'] if c['cell_type']=='code']
def archive(name,va):
    arm=name.split('_')[1]
    dest=RUNS/name
    dest.mkdir(parents=True,exist_ok=True)
    ip=BASE/'output'/(name+'.ipynb')
    assert code(ip)==code(BASE/'notebooks'/ip.name)
    assert 'VERIFIED DEVELOPMENT RUN' in ip.read_text(encoding='utf8')
    shutil.copy2(ip,dest/'executed.ipynb')
    archive=ip.with_suffix('.zip')
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        prefix=arm+'-seed17/'
        sums=json.loads(z.read(prefix+'checksums.json'))
        assert set(sums)=={'best.pt','last.pt','metrics.json','config.json','validation_predictions.csv','history.json'}
        for fn in [*sums,'checksums.json']:
            content=z.read(prefix+fn)
            if fn in sums: assert hashlib.sha256(content).hexdigest()==sums[fn]
            (dest/fn).write_bytes(content)
        (dest/'training.log').write_bytes(z.read(prefix[:-1]+'.log'))
    cfg,report,history=[json.loads((dest/(n+'.json')).read_text()) for n in ['config','metrics','history']]
    assert (cfg['arm'],cfg['seed'],cfg['test_size'],cfg['validation_size'],cfg['train_size'],cfg['quick'])==(arm,17,0,1826,7306,False)
    assert cfg['commit']=='f8e09c3dca165d97d091869836b54f655255d33a' and cfg['split_sha256']==SPLIT==report['split_sha256']
    assert report['best_reload_passed'] and report['best_epoch']==max(history,key=lambda x:x['macro_region_auroc'])['epoch']
    assert len(history)==report['epochs_run']
    pred=list(csv.DictReader((dest/'validation_predictions.csv').open()))
    assert len(pred)==len(va)
    for r,v in zip(pred,va):
        assert all(r[k]==v[k] for k in ['sha256','family','region','status'])
    probs=np.array([[float(r[k]) for k in cfg['class_order']] for r in pred],dtype=np.float32)
    np.testing.assert_allclose(probs.sum(1),1,atol=1e-6)
    np.testing.assert_allclose(probs[:,1::2].sum(1),[float(x['positive_probability']) for x in pred],atol=1e-7)
    y=np.array([LABELS.index(v['region']+'_'+v['status']) for v in va])
    check(report['metrics'],metrics(y,probs))
    receipt=dict(input_zip_sha256=digest(archive),executed_sha256=digest(ip),hashes_verified=True,source_match=True,metrics_match=True)
    (dest/'audit.json').write_text(json.dumps(receipt,indent=2))
    print(name,'checksums, split identity, metrics passed',flush=True)
    return dest,arm,probs,report,receipt

def main():
    torch.set_num_threads(3)
    root=BASE.parent/'MultiBoneX_V2/dataset'
    _,va=split_rows(root)
    jobs=[archive(n,va) for n in JOBS]
    loader=DataLoader(Images(root,va,False),batch_size=32)
    for dest,arm,probs,report,receipt in jobs:
        ck=torch.load(dest/'best.pt',map_location='cpu',weights_only=True)
        assert ck['epoch']==report['best_epoch']
        model=network(arm,BASE/'artifacts/efficientnet_b3_rwightman-b3899882.pth')
        model.load_state_dict(ck['model'])
        replay=predict(model.to('cuda'),loader,'cuda')
        diff=np.abs(probs-replay)
        receipt.update(max_abs_probability_delta=float(diff.max()),winner_changes=int((replay.argmax(1)!=probs.argmax(1)).sum()),
            replayed=len(replay),replay_macro=metrics(np.array(loader.dataset.y),replay)['macro_region_auroc'])
        (dest/'audit.json').write_text(json.dumps(receipt,indent=2))
        print(arm,receipt,flush=True)
        del ck,model

if __name__=='__main__': main()
