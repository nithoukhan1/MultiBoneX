"""Verify the 72 Kaggle returns without extracting a second copy of optimizer state."""
import csv, io, json, hashlib, zipfile, traceback, shutil, math
import numpy as np
from replay_09_11 import BASE,runs,dest,SPLIT,LABELS,split_rows,metrics,torch,SPECS
from audit_pilot import check,code,pair_schedule

def sha(data):
    return hashlib.sha256(data).hexdigest()

def audit(r,va,y,plans):
    stem=r['stem']
    ip=BASE/'output'/(stem+'.ipynb')
    orig=BASE/r['notebook']
    assert 'source_sha256' not in r or r['source_sha256']==sha(orig.read_text(encoding='utf8').encode())
    assert code(orig)==code(ip)
    doc=json.loads(ip.read_bytes())
    outputs=[o for c in doc['cells'] for o in c.get('outputs',[])]
    assert not any(o['output_type']=='error' for o in outputs)
    transcript=''.join(''.join(o.get('text',[])) for o in outputs)
    marker='VERIFIED PILOT RUN' in transcript
    if not marker:
        assert r['id']=='11d05' and 'Finished validation_only cbam22' in transcript
        assert doc['cells'][-1].get('execution_count') is None
    folder=dest(r)
    folder.mkdir(parents=True,exist_ok=True)
    pr=r['archive_prefix']+'/'
    zipped=ip.with_suffix('.zip').read_bytes()
    payload=io.BytesIO(zipped)
    with zipfile.ZipFile(payload) as z:
        assert len(z.namelist())==len(set(z.namelist()))
        sums=json.loads(z.read(pr+'checksums.json'))
        assert set(sums)=={'best.pt','last.pt','metrics.json','config.json','validation_predictions.csv','history.json'}
        for fn in z.namelist():
            if fn==pr+'checksums.json':continue
            b=z.read(fn) # also checks CRC
            if fn==pr[:-1]+'.log':
                assert b'Finished validation_only' in b
                (folder/'training.log').write_bytes(b)
            elif fn.startswith(pr) and fn[len(pr):] in sums:
                name=fn[len(pr):]
                assert sha(b)==sums[name]
                if name=='last.pt':
                    last=torch.load(io.BytesIO(b),map_location='cpu',weights_only=True)
                    final={k:last[k] for k in ('epoch','chosen','history','config')}
                    del last
                elif name!='best.pt':
                    (folder/name).write_bytes(b)
            del b
        assert set(pr+n for n in sums).issubset(z.namelist())
        assert pr[:-1]+'.log' in z.namelist()
        (folder/'checksums.json').write_bytes(z.read(pr+'checksums.json'))
    shutil.copy2(ip,folder/'executed.ipynb')
    archive_sha=sha(zipped)
    del zipped,payload
    cfg,report,hist=[json.loads((folder/(n+'.json')).read_text()) for n in ('config','metrics','history')]
    arm=r['method']
    seed=int(r['seed'])
    net=r['backbone']
    assert final==dict(epoch=report['epochs_run'],chosen=report['best_epoch'],history=hist,config=cfg)
    assert cfg['parameters']==int(r['parameters']) and cfg.get('backbone','efficientnet_b3')==net
    assert cfg['weights_sha256']==(SPECS[net].sha if net in SPECS else 'b3899882250c22946d0229d266049fcd133c169233530b36b9ffa7983988362f')
    assert (cfg['arm'],cfg['seed'],cfg['test_size'],cfg['validation_size'],cfg['train_size'],cfg['quick'])==(arm,seed,0,1826,7306,False)
    assert cfg['class_order']==(['negative','positive'] if arm=='binary' else list(LABELS))
    assert cfg['joint_target_order']==list(LABELS) and cfg['lr']==cfg['weight_decay']==.0001
    assert cfg['commit']==r['revision'] and cfg['split_sha256']==SPLIT==report['split_sha256']
    assert cfg['epochs']==35 and cfg['patience']==7 and cfg['batch']==32 and cfg['precision']=='float32'
    assert cfg['ranking_weight']==0 and cfg['sampler']=='same-region disjoint pairs v1'
    assert report['kind']=='validation_only' and report['arm']==arm and report['best_reload_passed']
    assert report['best_epoch']==max(hist,key=lambda e:e['macro_region_auroc'])['epoch']
    assert len(hist)==report['epochs_run']==min(35,report['best_epoch']+7)
    for i,ep in enumerate(hist,1):
        assert ep['epoch']==i and (ep['plan_sha256'],ep['pairs_by_region'])==plans[seed+i]
        assert math.isclose(ep['lr'],.0001*(1+math.cos(math.pi*(i-1)/35))/2,rel_tol=1e-6)
        loss=ep['component_losses']
        expected=(loss['anatomy']+loss['status'] if arm in ('independent','wide','uniform') else
                  loss['binary_cross_entropy_2logits' if arm=='binary' else 'joint_cross_entropy'])
        assert math.isclose(expected,ep['train_loss'],rel_tol=1e-5) and math.isfinite(ep['validation_loss'])
    with (folder/'validation_predictions.csv').open() as f:
        pred=list(csv.DictReader(f))
    assert len(pred)==len(va)
    assert all(all(r1[k]==v[k] for k in ('sha256','family','region','status')) for r1,v in zip(pred,va))
    probs=np.array([[float(row[k]) for k in cfg['class_order']] for row in pred],dtype=np.float32)
    assert np.all((probs>=0)&(probs<=1))
    np.testing.assert_allclose(probs.sum(1),1,atol=1e-6)
    np.testing.assert_allclose(probs[:,1::2].sum(1),[float(row['positive_probability']) for row in pred],atol=1e-7)
    assert [cfg['class_order'][k] for k in probs.argmax(1)]==[row['winning_class'] for row in pred]
    check(report['metrics'],metrics(y,probs))
    best=hist[report['best_epoch']-1]
    assert abs(best['macro_region_auroc']-report['metrics']['macro_region_auroc'])<1e-5
    np.testing.assert_allclose(-np.log(probs[np.arange(len(y)),y%2 if arm=='binary' else y].clip(1e-12)).mean(),
                               best['validation_loss'],rtol=1e-5)
    audit=dict(input_zip_sha256=archive_sha,executed_sha256=sha(ip.read_bytes()),source_match=True,
        kaggle_marker=marker,hashes_verified=True,metrics_match=True,history_verified=True,
        last_in_zip=pr+'last.pt',archive=ip.with_suffix('.zip').name)
    (folder/'archive_audit.json').write_text(json.dumps(audit,indent=2))
    return marker

if __name__=='__main__':
    torch.set_num_threads(2)
    tr,va=split_rows(BASE.parent/'MultiBoneX_V2/dataset')
    y=np.array([LABELS.index(v['region']+'_'+v['status']) for v in va])
    plans={}
    for seed in (17,41,73):
        for i in range(1,36):
            plan,cnt=pair_schedule(tr,32,seed+i)
            assert sum(cnt.values())==3094
            plans[seed+i]=sha(json.dumps(plan,separators=(',',':')).encode()),cnt
    failed=[]
    for i,r in enumerate(runs(),1):
        try:
            print(i,r['id'],'marker',audit(r,va,y,plans),'passed',flush=True)
        except Exception:
            traceback.print_exc()
            failed.append(r['id'])
    print('Failures',failed)
    assert not failed
