"""Training-only GPU checks and independent mathematical tests of 13B-E."""
import gc, json, tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from train_pilot import RegionalHead, train
from cross_backbone import build_cross
from test_phase12 import ART, ROOT, WEIGHTS
import phase12 as p
import residual13 as r


def math_checks():
    torch.manual_seed(17)
    head=r.residual_head(RegionalHead)('independent',768,768)
    h=torch.randn(7,49,128,requires_grad=True)
    g=torch.randn(7,768,requires_grad=True)
    labels=torch.tensor([0,1,4,5,20,21,9])
    a,t,b,_=head.classify(h,g)
    w=head.attention(h)
    v=head.readout.weight
    z=r.correction(torch.full_like(w,1/49),h,v)
    assert z.abs().max()==0 and (t-b).abs().max()<=1.000001
    torch.testing.assert_close(t-b,(((w@h)-h.mean(1,keepdim=True))*v).sum(-1).tanh(),atol=1e-6,rtol=1e-5)
    for arm in r.MODES:
        rank,swaps=r.ranking(head,h,b,labels,3,arm)
        expected=[]; count=0
        with torch.no_grad():
            for i in [0,2,4]:
                k=labels[i]//2
                own=t[i+1,k]-t[i,k]
                unif=b[i+1,k]-b[i,k]
                def swapped(j,donor):
                    d=w[donor,k]@h[j]-h[j].mean(0)
                    return b[j,k]+(d@v[k]).tanh()
                exchange=swapped(i+1,i)-swapped(i,i+1)
                if arm=='residual_swap' and exchange>unif:
                    count+=1
                ref={'residual_rank':0.,'residual_uniform':unif,'residual_swap':max(unif,exchange)}.get(arm,0.)
                expected.append(0. if arm=='residual' else max(0.,float(.1+ref-own)))
        assert abs(rank.item()-sum(expected)/3)<1e-5 and swaps.item()==count
        assert r.ranking(head,h,b,labels,0,arm)[0].item()==0
        if arm!='residual':
            head.zero_grad(set_to_none=True)
            rank.backward()
            assert h.grad is None and g.grad is None
            assert all(q.grad is None for n,q in head.named_parameters() if not n.startswith('scorers.'))
            assert sum(q.grad.abs().sum() for q in head.scorers.parameters())>0
    try:
        r.ranking(head,h,b,labels.flip(0),3,'residual_swap')
    except ValueError:
        pass
    else:
        raise AssertionError('Bad pair accepted')
    print('PASS exact uniform zero, bound, hand-computed margins, exchanged maps, gradient isolation and invalid pairs',flush=True)


def fit(job,seed,rev,root,group):
    net,arm=p.RESIDUAL_JOBS[job]
    folder=group/f'seed{seed}'
    args=SimpleNamespace(root=root,out=folder,manifest=None,arm=arm,seed=seed,epochs=35,
        backbone=net,final_grid=True,weights=WEIGHTS[net],batch=4,workers=0,quick=True,
        commit=rev,resume=None,stop_after=1)
    train(args)
    result=p.verify(folder,job,seed,rev,fixture=True)
    torch.manual_seed(seed)
    model=build_cross(net,'independent',WEIGHTS[net],r.residual_head(RegionalHead),final_grid=True)
    ck=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
    for k in ['head.readout.weight','head.scorers.0.0.weight','head.anatomy.weight','head.status.0.weight','head.local.weight']:
        assert not torch.equal(model.state_dict()[k],ck['model'][k]),k
    model.load_state_dict(ck['model'],strict=True)
    del ck,model
    if job=='13e' and seed==17:
        args.resume=folder/'last.pt'
        args.stop_after=2
        args.out=group/'resumed'
        train(args)
        resumed=args.out
        args.out=group/'uninterrupted'
        args.resume=None
        train(args)
        pair=[torch.load(path/'last.pt',map_location='cpu',weights_only=True) for path in (resumed,args.out)]
        assert pair[0]['epoch']==pair[1]['epoch']==2
        assert all(torch.equal(v,pair[1]['model'][k]) for k,v in pair[0]['model'].items())
        print('PASS resumed model equal to uninterrupted after two epochs')
    print('PASS training fixture',job,seed,flush=True)
    return result


if __name__=='__main__':
    torch.set_num_threads(3)
    math_checks()
    for job in p.RESIDUAL_JOBS:
        with tempfile.TemporaryDirectory(dir=ART) as tmp, patch.object(p,'run_seed',fit):
            summary=p.run_all(job,'fixture',ROOT,Path(tmp))
            assert summary['seeds']==[17,41,73]
            assert json.loads((Path(tmp)/p.stem(job)/'summary.json').read_text())==summary
        gc.collect()
        torch.cuda.empty_cache()
    print('PASS all 12 Phase 13B-E training-only checks')
