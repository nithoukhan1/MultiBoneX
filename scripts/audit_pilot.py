"""Verify saved pilot versions and replay validation without loading test images."""
from pathlib import Path
import numpy as np, csv, json, zipfile, shutil, hashlib
from train_baseline import SPLIT, LABELS, split_rows, Images, DataLoader, torch, metrics
from train_pilot import RegionalModel as network, predict, pair_schedule
REV='4f0def350310983712d33b7bb831a90a20bbb54b'
BASE=Path(__file__).resolve().parents[1]
JOBS=['04a_late','04b_early','04c_late_rank','04d_early_rank','04e_independent']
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
def archive(name,va,seed=17,revision=REV):
    arm=name.split('_',1)[1].removesuffix(f'_seed{seed}')
    dest=BASE/'artifacts'/f'pilot_seed{seed}'/name
    dest.mkdir(parents=True,exist_ok=True)
    ip=BASE/'output'/(name+'.ipynb')
    expected=code(BASE/'notebooks'/ip.name)
    returned=code(ip)
    setup='current'
    if name.startswith('07') and returned!=expected:
        # Phase 07 originally inherited the 06a fixed path before mount discovery was added.
        expected[0]=expected[0].replace('ROOT_OVERRIDE = None\n','')
        expected[1]=code(BASE/'notebooks/06a_shared_seed17.ipynb')[1].replace('-seed17',f'-seed{seed}')
        setup='original_fixed_path'
    assert returned==expected
    outputs=[o for c in json.loads(ip.read_bytes())['cells'] for o in c.get('outputs',[])]
    assert not any(o['output_type']=='error' for o in outputs)
    assert any('VERIFIED PILOT RUN' in ''.join(o.get('text',[])) for o in outputs)
    shutil.copy2(ip,dest/'executed.ipynb')
    archive=ip.with_suffix('.zip')
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        prefix=f'{arm}-seed{seed}/'
        sums=json.loads(z.read(prefix+'checksums.json'))
        assert set(sums)=={'best.pt','last.pt','metrics.json','config.json','validation_predictions.csv','history.json'}
        for fn in [*sums,'checksums.json']:
            content=z.read(prefix+fn)
            if fn in sums: assert hashlib.sha256(content).hexdigest()==sums[fn]
            (dest/fn).write_bytes(content)
        (dest/'training.log').write_bytes(z.read(prefix[:-1]+'.log'))
    cfg,report,history=[json.loads((dest/(n+'.json')).read_text()) for n in ['config','metrics','history']]
    assert (cfg['arm'],cfg['seed'],cfg['test_size'],cfg['validation_size'],cfg['train_size'],cfg['quick'])==(arm,seed,0,1826,7306,False)
    assert cfg['class_order']==(['negative','positive'] if arm=='binary' else list(LABELS))
    assert cfg['joint_target_order']==list(LABELS) and cfg['lr']==cfg['weight_decay']==.0001
    assert cfg['weights_sha256']==digest(BASE/'artifacts/efficientnet_b3_rwightman-b3899882.pth')
    assert report['kind']=='validation_only' and report['arm']==arm
    assert cfg['commit']==revision and cfg['split_sha256']==SPLIT==report['split_sha256']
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
    receipt=dict(input_zip_sha256=digest(archive),executed_sha256=digest(ip),hashes_verified=True,source_match=True,launcher=setup,metrics_match=True)
    (dest/'audit.json').write_text(json.dumps(receipt,indent=2))
    print(name,'checksums, split identity, metrics passed',flush=True)
    return dest,arm,probs,report,receipt

def main(seed=17,include_independent=False,capacity=False,cbam=False,wide=False,group_a=False):
    torch.set_num_threads(3)
    root=BASE.parent/'MultiBoneX_V2/dataset'
    tr,va=split_rows(root)
    names=JOBS if seed==17 else [f'05a_late_seed{seed}',f'05b_early_seed{seed}']
    if seed==41 and include_independent:
        names.append('05c_independent_seed41')
    if group_a:
        from build_group_a import JOBS as extra, REV as revision, PARAMS
        jobs=[archive(f'{label}_{arm}_seed{s}',va,s,revision) for label,arm,s in extra]
    elif wide:
        from build_wide import JOBS as extra, REV as revision
        jobs=[archive(f'{label}_wide_seed{s}',va,s,revision) for label,s in extra]
    elif cbam:
        from build_matched_cbam import JOBS as extra, REV as revision
        jobs=[archive(f'{label}_cbam22_seed{s}',va,s,revision) for label,s in extra]
    elif capacity:
        from build_capacity import JOBS as extra, REV as revision
        jobs=[archive(f'{label}_{arm}_seed{s}',va,s,revision) for label,arm,s in extra]
    else:
        jobs=[archive(n,va,seed) for n in names]
    plans={}
    for dest,arm,probs,report,receipt in jobs:
        cfg=json.loads((dest/'config.json').read_text())
        seed=cfg['seed']
        if capacity or cbam or wide or group_a:
            if group_a:
                assert cfg['parameters']==PARAMS[arm] and seed==17
            elif wide:
                assert cfg['parameters']==10843284 and cfg['arm']=='wide'
            elif cbam:
                assert cfg['parameters']==11025056 and cfg['arm']=='cbam22'
            else:
                assert cfg['parameters']==10843284 and cfg['arm'] in ('shared','independent')
            last=torch.load(dest/'last.pt',map_location='cpu',weights_only=True)
            assert last['config']==cfg and last['epoch']==report['epochs_run']
            assert last['chosen']==report['best_epoch'] and last['history']==json.loads((dest/'history.json').read_text())
            del last
        assert cfg['epochs']==35 and cfg['patience']==7 and cfg['batch']==32 and cfg['precision']=='float32'
        assert cfg['ranking_weight']==(.1 if arm.endswith('_rank') else 0)
        assert report['epochs_run']==min(35,report['best_epoch']+7)
        for i,ep in enumerate(json.loads((dest/'history.json').read_text()),1):
            if wide or (group_a and arm=='uniform'):
                parts=ep['component_losses']
                np.testing.assert_allclose(parts['anatomy']+parts['status'],ep['train_loss'],rtol=1e-5)
            if group_a and arm=='binary':
                np.testing.assert_allclose(ep['component_losses']['binary_cross_entropy_2logits'],ep['train_loss'],rtol=1e-5)
            if cbam or (group_a and arm in ('flat22','se22')):
                np.testing.assert_allclose(ep['component_losses']['joint_cross_entropy'],ep['train_loss'],rtol=1e-5)
            if (seed,i) not in plans:
                plan,cnt=pair_schedule(tr,32,i+seed)
                assert sum(cnt.values())==3094
                plans[seed,i]=(hashlib.sha256(json.dumps(plan,separators=(',',':')).encode()).hexdigest(),cnt)
            assert ep['epoch']==i and (ep['plan_sha256'],ep['pairs_by_region'])==plans[seed,i]
            np.testing.assert_allclose(ep['lr'],.0001*(1+np.cos(np.pi*(i-1)/35))/2,rtol=1e-6)
    print('Schedules and stopping checks verified',len(plans),flush=True)
    loader=DataLoader(Images(root,va,False),batch_size=32)
    for dest,arm,probs,report,receipt in jobs:
        ck=torch.load(dest/'best.pt',map_location='cpu',weights_only=True)
        assert ck['epoch']==report['best_epoch'] and ck['config']==json.loads((dest/'config.json').read_text())
        if cbam or (group_a and arm!='uniform'):
            from train_pilot import build_flat as build
            from train_baseline import predict as infer
        else:
            build,infer=network,predict
        model=build(arm,BASE/'artifacts/efficientnet_b3_rwightman-b3899882.pth')
        model.load_state_dict(ck['model'])
        replay=infer(model.to('cuda'),loader,'cuda')
        diff=np.abs(probs-replay)
        receipt.update(max_abs_probability_delta=float(diff.max()),winner_changes=int((replay.argmax(1)!=probs.argmax(1)).sum()),
            replayed=len(replay),replay_macro=metrics(np.array(loader.dataset.y),replay)['macro_region_auroc'])
        assert receipt['max_abs_probability_delta']<.001 and abs(receipt['replay_macro']-report['metrics']['macro_region_auroc'])<.0001
        (dest/'audit.json').write_text(json.dumps(receipt,indent=2))
        print(arm,receipt,flush=True)
        del ck,model

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,choices=[17,41],default=17)
    parser.add_argument('--include-independent',action='store_true')
    phase=parser.add_mutually_exclusive_group()
    phase.add_argument('--capacity',action='store_true',help='Audit all four phase 06 jobs instead of the older pilots')
    phase.add_argument('--cbam',action='store_true',help='Audit the three matched phase 07 CBAM jobs')
    phase.add_argument('--wide',action='store_true',help='Audit the three phase 08 wide scorer jobs')
    phase.add_argument('--group-a',action='store_true',help='Audit all four phase 09 seed-17 baselines')
    args=parser.parse_args()
    main(args.seed,args.include_independent,args.capacity,args.cbam,args.wide,args.group_a)
