"""Check four three-seed Kaggle archives and replay all selected checkpoints on validation."""
import csv, hashlib, io, json, math, shutil, statistics, tempfile, zipfile
from pathlib import Path
import numpy as np
import torch
import phase12 as p
from audit_pilot import check, code
from build_phase12 import BASE, HASHES, REV, DEST
from cross_backbone import build_cross, locate_weights, SPECS
from train_pilot import RegionalHead, RegionalModel, Images, LABELS, metrics, predict, split_rows, pair_schedule

PRIVATE = BASE/'artifacts/phase12'
ROOT = BASE.parent/'MultiBoneX_V2/dataset'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def keep(path, data):
    if path.exists():
        assert p.digest(path)==sha(data), f'Different evidence exists at {path}'
    else:
        path.write_bytes(data)


def run():
    assert __debug__
    torch.set_num_threads(3)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    for name,value in HASHES.items():
        assert sha((BASE/name).read_text(encoding='utf8').encode())==value
    tr,va=split_rows(ROOT)
    val=Images(ROOT,va,False)
    y=np.array(val.y)
    batches=[(torch.stack([val[i][0] for i in range(j,min(j+32,len(va)))]).cuda(),None)
             for j in range(0,len(va),32)]
    plans={}
    with (DEST/'runs.csv').open() as f:
        manifest={r['id']:r for r in csv.DictReader(f)}
    verified=[]
    for job,(net,arm) in p.JOBS.items():
        stem=p.stem(job)
        group=PRIVATE/stem
        group.mkdir(exist_ok=True,parents=True)
        launcher=DEST/(stem+'.ipynb')
        ip=BASE/'output'/launcher.name
        archive=ip.with_suffix('.zip')
        print('Checking',job,flush=True)
        assert code(launcher)==code(ip)
        doc=json.loads(ip.read_bytes())
        cells=[c for c in doc['cells'] if c['cell_type']=='code']
        outputs=[o for c in cells for o in c['outputs']]
        assert all(c['execution_count'] for c in cells) and not any(o['output_type']=='error' for o in outputs)
        transcript=''.join(''.join(o.get('text',[])) for o in outputs)
        assert f'VERIFIED PHASE 12 GROUP {job.upper()}' in transcript and REV in transcript
        receipt=dict(archive_sha256=p.digest(archive),notebook_sha256=p.digest(ip),source_match=True,
                     notebook_completed=True,revision=REV)
        keep(group/'executed.ipynb',ip.read_bytes())
        with zipfile.ZipFile(archive) as z:
            names={stem+'/'+k for k in ['summary.json','seeds.csv']}
            for seed in p.SEEDS:
                names.add(f'{stem}/seed{seed}.log')
                names.update(f'{stem}/seed{seed}/{k}' for k in p.ARTIFACTS|{'checksums.json'})
            assert set(z.namelist())==names and len(z.namelist())==len(names)
            for name in ['summary.json','seeds.csv']:
                keep(group/name,z.read(stem+'/'+name))
            summary=json.loads((group/'summary.json').read_bytes())
            with (group/'seeds.csv').open(newline='') as f:
                rows=list(csv.DictReader(f))
            assert summary['seeds_csv_sha256']==p.digest(group/'seeds.csv')
            assert summary['seeds']==[int(r['seed']) for r in rows]==list(p.SEEDS)
            assert summary['job']==job and summary['kind']=='validation_only'
            assert summary['revision']==REV and summary['split_sha256']==p.SPLIT
            for key in p.METRICS:
                values=[float(r[key]) for r in rows]
                check(summary['metrics'][key],dict(mean=statistics.mean(values), sample_sd=statistics.stdev(values)))
            for seed,row in zip(p.SEEDS,rows):
                rid=f'{job}_seed{seed}'
                r=manifest[rid]
                assert r['source_sha256']==sha(launcher.read_text(encoding='utf8').encode())
                assert r['revision']==REV and r['backbone']==net and r['method']==arm
                assert f'VERIFIED PHASE 12 SEED {job} {seed}' in transcript
                prefix=r['archive_prefix']
                assert prefix==f'{stem}/seed{seed}'
                log=z.read(prefix+'.log')
                assert b'Finished validation_only' in log
                keep(group/f'seed{seed}.log',log)
                folder=PRIVATE/prefix
                folder.mkdir(exist_ok=True)
                with tempfile.TemporaryDirectory(dir=PRIVATE) as d:
                    tmp=Path(d)
                    for name in p.ARTIFACTS|{'checksums.json'}:
                        with z.open(prefix+'/'+name) as src,(tmp/name).open('wb') as dst:
                            shutil.copyfileobj(src,dst)
                    verified_row=p.verify(tmp,job,seed,REV)
                    assert {k:str(v) for k,v in verified_row.items()}==row
                    cfg,hist,report=[json.loads((tmp/(n+'.json')).read_bytes()) for n in ('config','history','metrics')]
                    assert cfg['class_order']==cfg['joint_target_order']==LABELS and cfg['sampler']=='same-region disjoint pairs v1'
                    last=torch.load(tmp/'last.pt',map_location='cpu',weights_only=True)
                    assert last['config']==cfg and last['history']==hist and last['epoch']==len(hist)
                    assert last['chosen']==report['best_epoch'] and last['scheduler']['last_epoch']==len(hist)
                    del last
                    for f in tmp.iterdir():
                        if f.name=='last.pt':continue
                        if (folder/f.name).exists():
                            assert p.digest(folder/f.name)==p.digest(f)
                        else:
                            f.rename(folder/f.name)
                for ep in hist:
                    k=seed+ep['epoch']
                    if k not in plans:
                        plan,counts=pair_schedule(tr,32,k)
                        plans[k]=(sha(json.dumps(plan,separators=(',',':')).encode()),counts)
                    assert plans[k]==(ep['plan_sha256'],ep['pairs_by_region'])
                    assert math.isclose(ep['lr'],.0001*(1+math.cos(math.pi*(ep['epoch']-1)/35))/2,rel_tol=1e-6)
                    loss=ep['component_losses']
                    assert math.isclose(loss['anatomy']+loss['status'],ep['train_loss'],rel_tol=1e-5)
                with (folder/'validation_predictions.csv').open() as f:
                    pred=list(csv.DictReader(f))
                assert all(all(a[k]==b[k] for k in ('region','status','family','sha256')) for a,b in zip(va,pred))
                probs=np.array([[float(row[k]) for k in LABELS] for row in pred],dtype=np.float32)
                assert [LABELS[i] for i in probs.argmax(1)]==[q['winning_class'] for q in pred]
                np.testing.assert_allclose(probs[:,1::2].sum(1),[float(q['positive_probability']) for q in pred],atol=1e-7)
                check(report['metrics'],metrics(y,probs))
                np.testing.assert_allclose(-np.log(probs[np.arange(len(y)),y].clip(1e-12)).mean(),
                        hist[report['best_epoch']-1]['validation_loss'],rtol=1e-5)
                ck=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
                assert ck['epoch']==report['best_epoch'] and ck['config']==cfg
                check(ck['score'],report['metrics'])
                if net=='convnext_tiny':
                    w=locate_weights(net,BASE/'artifacts'/SPECS[net].filename)
                    model=build_cross(net,arm,w,RegionalHead,final_grid=True)
                else:
                    w=BASE/'artifacts/efficientnet_b3_rwightman-b3899882.pth'
                    assert p.digest(w)==cfg['weights_sha256']
                    model=RegionalModel(arm,w,final_grid=True)
                model.load_state_dict(ck['model'],strict=True)
                with torch.inference_mode():
                    replay=predict(model.cuda().eval(),batches,'cuda')
                del ck,model
                changes=int((replay.argmax(1)!=probs.argmax(1)).sum())
                diff=float(np.max(np.abs(replay-probs)))
                auc=metrics(y,replay)['macro_region_auroc']
                assert diff<.001 and abs(auc-report['metrics']['macro_region_auroc'])<.0001
                info=dict(**receipt,id=rid,checkpoint=(folder/'best.pt').relative_to(BASE).as_posix(),
                          replayed=len(y),winner_changes=changes,max_abs_probability_delta=diff,
                          replay_macro=auc,hashes_verified=True,metrics_match=True,**verified_row)
                (folder/'audit.json').write_text(json.dumps(info,indent=2))
                verified.append(info)
                print(rid,changes,diff,auc,flush=True)
    assert len({r['best_sha256'] for r in verified})==len(verified)==12
    with (PRIVATE/'verified_checkpoints.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(verified[0]))
        writer.writeheader()
        writer.writerows(verified)
    print('Verified 12 unique checkpoints',sum(r['replayed'] for r in verified),'predictions')


if __name__=='__main__':
    run()
