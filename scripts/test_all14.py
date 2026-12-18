"""Training-only fixtures for Phase 14. No official test images are scored or fitted here."""
from pathlib import Path
import tempfile
from unittest.mock import patch
import gc
import torch
import train_all14 as t
from train_baseline import split_rows

BASE=Path(__file__).resolve().parents[1]
ROOT=BASE.parent/'MultiBoneX_V2/dataset'
ART=BASE/'artifacts'

def main():
    rows=t.manifest(ROOT)
    assert len(rows)==21717 and len(t.JOBS)==15
    assert len(set(t.stem(j) for j in t.JOBS))==15
    for s in t.SEEDS:
        for e in range(1,t.EPOCHS+1):
            plan,_=t.schedule(len(rows),s,e)
            assert len(plan)==len(set(plan))==21717 and len(plan)%32==21
            assert sum(rows[i]['partition']=='test' for i in plan)==3066
    print('PASS full-release schedules for all three seeds and 12 epochs',flush=True)
    train,_=split_rows(ROOT)
    sample=[next(r for r in train if r['region']+'_'+r['status']==c) for c in t.LABELS]
    assert len(sample)==22 and all(r['relative_path'].startswith('train_val/') for r in sample)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    aug=t.Images(ROOT,sample,True)
    plain=t.Images(ROOT,sample,False)
    configure=t.configure
    def fixture(job,seed,rev):
        cfg=configure(job,seed,rev)
        cfg.update(train_size=22,epochs=2,batch=4,kind='fixture_only',from_official_test=0,from_train_val=22,
                   offline_augmented=0,manifest_sha256='fixture')
        return cfg
    with tempfile.TemporaryDirectory(dir=ART) as d:
        for job,(net,arm,count) in t.JOBS.items():
            t.reseed(17)
            w,_=t.weights(net,ART)
            model=t.build(job,w).cuda().train()
            x=torch.stack([aug[i][0] for i in range(4)]).cuda()
            out=model(x)
            assert tuple(out.shape)==(4,22)
            torch.nn.functional.cross_entropy(out,torch.arange(4,device='cuda')).backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            print('PASS forward/backward',job,net,arm,count,flush=True)
            del model,out,x
            gc.collect()
            torch.cuda.empty_cache()
        j='14c4'
        folder=Path(d)/t.stem(j)/'seed17'
        w,_=t.weights(t.JOBS[j][0],ART)
        cfg=fixture(j,17,'smoke')
        t.fit(cfg,sample,aug,plain,w,folder,0,stop_after=1)
        with patch.object(t,'manifest',return_value=sample),patch.object(t,'configure',side_effect=fixture):
            t.run(j,ROOT,Path(d),'smoke',ART,workers=0)
            assert t.read(folder.parent/'summary.json')['seeds']==[17,41,73]
            with patch.object(t,'fit',side_effect=AssertionError('unneeded fit')):
                t.run(j,ROOT,Path(d),'smoke',ART,workers=0)
        # Compare a fresh two-epoch fit with the resumed one.
        other=Path(d)/'fresh'
        t.fit(cfg,sample,aug,plain,w,other,0)
        a,b=[torch.load(p/'final.pt',map_location='cpu',weights_only=True)['model'] for p in (folder,other)]
        assert all(torch.equal(a[k],b[k]) for k in a)
        (other/'training_metrics.json').write_bytes(b'{}')
        try:
            t.verify(other,cfg)
        except RuntimeError as exc:
            assert 'Damaged output' in str(exc)
        else:
            raise AssertionError('Corrupt file accepted')
        print('PASS three seeds, checkpoint parity, resume, completed-seed reuse and corruption guard')

if __name__=='__main__':
    main()
