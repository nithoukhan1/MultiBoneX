"""Reduced development-only tests. No validation or test images enter this fixture."""
from train_pilot import *
from types import SimpleNamespace
import tempfile
from itertools import chain

base=Path(__file__).resolve().parents[1]
root=base.parent/'MultiBoneX_V2/dataset'
weights=base/'artifacts/efficientnet_b3_rwightman-b3899882.pth'
tr,_=split_rows(root)
for epoch in range(1,36):
    plan,counts=pair_schedule(tr,32,17+epoch)
    assert len(plan)==229
    for ids,n in plan:
        for i,j in zip(ids[:2*n:2],ids[1:2*n:2]):
            assert tr[i]['region']==tr[j]['region'] and tr[i]['family']!=tr[j]['family']
            assert tr[i]['status']=='negative' and tr[j]['status']=='positive'
    assert sum(counts.values())==3094
print('Full schedule passed across 35 epochs',counts)
assert objective(torch.zeros(2,11),torch.zeros(2,11),torch.tensor([0,1]),1,0.1)[1][-1].item()>0
torch.set_num_threads(2)
y=torch.tensor([0,1])
x=torch.randn(2,3,224,224)
for arm in ('late','early','late_rank','early_rank','independent'):
    torch.manual_seed(17)
    m=RegionalModel(arm,weights)
    cache=[]
    if arm!='independent':
        handle=m.score.register_forward_hook(lambda module,inp,out:cache.append(out.detach()))
    a,t=m(x)
    loss,_=objective(a,t,y,1,.1 if arm.endswith('_rank') else 0)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    if arm!='independent':
        handle.remove()
        assert cache[0].size(1)==(11 if arm.startswith('early') else 1)
    if arm.startswith('early'):
        assert (cache[0][:,0].softmax(1)-cache[0][:,1].softmax(1)).abs().max().item()>0
    del m,a,t,loss
with tempfile.TemporaryDirectory(dir=base/'artifacts') as tmp:
    plans=[]
    for arm in ('late','early','late_rank','early_rank','independent'):
        folder=Path(tmp)/arm
        args=SimpleNamespace(root=root,out=folder,manifest=None,seed=17,quick=True,arm=arm,weights=weights,
            commit='fixture',epochs=2,batch=32,workers=0,resume=None,stop_after=1)
        train(args)
        stats=json.loads((folder/'history.json').read_text())
        plans.append(stats[0]['plan_sha256'])
        assert json.loads((folder/'metrics.json').read_text())['best_reload_passed']
        if arm=='early_rank':
            args.resume=folder/'last.pt'
            args.stop_after=None
            train(args)
            assert len(json.loads((folder/'history.json').read_text()))==2
    assert len(set(plans))==1
print('PASS all pilot configurations, matched batches, reload and resume')
