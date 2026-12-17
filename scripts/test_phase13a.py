"""Phase 13A training-only checks. Compare with 12B before fitting on small fixtures."""
import csv
import gc
import hashlib
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
import torch
from test_phase12 import ART, ROOT, build, smoke
from train_pilot import split_rows, pair_schedule
import phase12 as runner


def probe(seed):
    uniform=build('convnext_tiny','uniform',seed,True)
    learned=build('convnext_tiny','independent',seed,True)
    state=learned.state_dict()
    assert all(torch.equal(value,state[key]) for key,value in uniform.state_dict().items())
    extra=state.keys()-uniform.state_dict().keys()
    assert len(extra)==33 and all(k.startswith('head.scorers.') for k in extra)
    assert not hasattr(uniform.head,'scorers')
    assert sum(v.numel() for v in uniform.parameters())==runner.spec('13a')[0]==27948108
    assert sum(v.numel() for v in learned.parameters())==28039628
    del learned,state
    uniform.eval()
    x=torch.randn(2,3,224,224)
    captured=[]
    uniform.head.local.register_forward_hook(lambda mod,args,z:captured.append(z))
    a,t=uniform(x)
    grid=captured[0]
    assert grid.shape==(2,128,7,7)
    grid.retain_grad()
    # Independently reconstruct the same 49-way weighted sum and conditional classifier.
    with torch.no_grad():
        tokens=grid.flatten(2).transpose(1,2)
        mean=torch.full((2,11,49),1/49)@tokens
        reference=uniform.head.status(torch.cat((mean,uniform.head.emb.weight.expand(2,-1,-1)),2))
        torch.testing.assert_close(t,reference.squeeze(2),rtol=1e-5,atol=1e-5)
        q=t.sigmoid()
        joint=(a.softmax(1).unsqueeze(-1)*torch.stack([1-q,q],-1)).flatten(1)
        assert joint.shape==(2,22)
        torch.testing.assert_close(joint.sum(1),torch.ones(2))
    (a.sum()+t.sum()).backward()
    assert grid.grad.norm()>0
    torch.testing.assert_close(grid.grad,grid.grad[:,:,:1,:1].expand_as(grid.grad),rtol=0,atol=0)
    assert all(m.weight.grad.norm()>0 for m in [uniform.head.anatomy,uniform.head.local,
                                               uniform.head.emb,uniform.head.status[0]])
    assert any(v.grad is not None and v.grad.norm()>0 for v in uniform.encoder.last.parameters())
    print('PASS shared initialization, equal weights and gradients, 22 probabilities',seed,flush=True)


def main():
    torch.set_num_threads(3)
    tr,va=split_rows(ROOT)
    assert len(tr)==7306 and len(va)==1826
    for seed in runner.SEEDS:
        plan,cnt=pair_schedule(tr,32,seed+1)
        assert sum(cnt.values())==3094
        assert hashlib.sha256(json.dumps(plan,separators=(',',':')).encode()).hexdigest()==runner.FIRST[seed]
        args=runner.command('13a',seed,'fixture',ROOT,Path('seed'+str(seed)))
        assert args[args.index('--arm')+1]=='uniform' and args[args.index('--backbone')+1]=='convnext_tiny'
        assert args[args.index('--batch')+1]=='32' and args[args.index('--epochs')+1]=='35'
        probe(seed)
        gc.collect()
    with tempfile.TemporaryDirectory(dir=ART) as tmp, patch.object(runner,'run_seed',smoke):
        summary=runner.run_all('13a','fixture',ROOT,Path(tmp))
        group=Path(tmp)/runner.stem('13a')
        assert summary['seeds']==[17,41,73]
        assert json.loads((group/'summary.json').read_text())==summary
        with (group/'seeds.csv').open() as f:
            assert [int(r['seed']) for r in csv.DictReader(f)]==list(runner.SEEDS)
        for seed in runner.SEEDS:
            ck=torch.load(group/f'seed{seed}'/'best.pt',weights_only=True,map_location='cpu')
            assert ck['config']['attention_scorers']==0
            assert not any('scorers' in k for k in ck['model'])
            initial=build('convnext_tiny','uniform',seed,True).state_dict()
            for key in ['head.emb.weight','head.local.weight','head.anatomy.weight','head.status.0.weight']:
                assert not torch.equal(ck['model'][key],initial[key])
    print('PASS Phase 13A training-only GPU checks, all three seeds')


if __name__=='__main__':
    main()
