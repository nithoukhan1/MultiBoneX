"""Exercise the real final-grid trainer on 44 training images, using 22 other training images for reload checks."""
import gc
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from train_pilot import RegionalModel, RegionalHead, train
from cross_backbone import build_cross
import phase12 as p

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parent/'MultiBoneX_V2/dataset'
ART = BASE/'artifacts'
WEIGHTS = {'convnext_tiny': ART/'convnext_tiny-983f1562.pth',
           'efficientnet_b3': ART/'efficientnet_b3_rwightman-b3899882.pth'}


def build(net, arm, seed, final):
    torch.manual_seed(seed)
    if net == 'convnext_tiny':
        return build_cross(net, arm, WEIGHTS[net], RegionalHead, final_grid=final)
    return RegionalModel(arm, WEIGHTS[net], final_grid=final)


def probe(net, seed):
    x = torch.rand(2,3,224,224)
    for final in [False, True]:
        wide = build(net, 'wide', seed, final)
        independent = build(net, 'independent', seed, final)
        state = wide.state_dict()
        assert all(torch.equal(v,state[k]) for k,v in independent.state_dict().items())
        assert sum(q.numel() for q in wide.parameters()) == (p.SPECS[net][0] if final else
                (27990476 if net=='convnext_tiny' else 10843284))
        for model in (wide, independent):
            h = getattr(model,'head',model)
            saved = []
            h.local.register_forward_hook(lambda m,i,o: saved.append(o.detach()))
            h.status.register_forward_pre_hook(lambda m,i: saved.append(i[0].detach()))
            a,t = model.eval()(x)
            assert saved[0].shape[-2:] == ((7,7) if final else (14,14))
            with torch.no_grad():
                tokens = saved[0].flatten(2).transpose(1,2)
                scores = torch.cat([s(tokens) for s in h.scorers],2).transpose(1,2)
                if h.mode == 'wide':
                    scores = scores.sum(1,keepdim=True)/(11**.5)
                w = scores.softmax(-1).expand(-1,11,-1)
                torch.testing.assert_close(w.sum(-1),torch.ones(2,11))
                torch.testing.assert_close(saved[1][:,:,:128],w@tokens)
                assert (a.shape == t.shape == (2,11))
            t.sum().backward()
            assert all(s[0].weight.grad.norm() > 0 for s in h.scorers)
            assert h.local.weight.grad.norm() > 0
            if final:
                last = model.encoder.last if net=='convnext_tiny' else model.encoder[-1]
                assert any(v.grad is not None and v.grad.norm()>0 for v in last.parameters())
        print('PASS grids, initialization, attention and gradients',net,seed,final,flush=True)


def smoke(job, seed, rev, root, group):
    net,arm = p.FINAL_JOBS[job]
    folder = group/f'seed{seed}'
    cmd = p.command(job,seed,rev,root,folder)
    assert '--final-grid' in cmd and '--quick' not in cmd and '--resume' not in cmd
    assert ('--backbone' in cmd) == (net == 'convnext_tiny')
    assert cmd[cmd.index('--seed')+1] == str(seed)
    args = SimpleNamespace(root=root,out=folder,manifest=None,arm=arm,seed=seed,epochs=35,
               backbone=net if net=='convnext_tiny' else None, final_grid=True, weights=WEIGHTS[net],
               batch=4,workers=0,quick=True,commit=rev,resume=None,stop_after=1)
    train(args)
    row = p.verify(folder,job,seed,rev,fixture=True)
    model = build(net,arm,seed,True)
    ck = torch.load(folder/'best.pt',weights_only=True,map_location='cpu')
    model.load_state_dict(ck['model'],strict=True)
    assert ck['epoch']==1
    try:
        p.verify(folder,job,41 if seed==17 else 17,rev,fixture=True)
    except RuntimeError as exc:
        assert 'unexpected seed' in str(exc)
    else:
        raise AssertionError('Accepted mismatched seed')
    print('PASS fixture',job,seed,flush=True)
    return row


if __name__ == '__main__':
    torch.set_num_threads(3)
    for net in WEIGHTS:
        for seed in p.SEEDS:
            probe(net,seed)
            gc.collect()
    for job in p.JOBS:
        with tempfile.TemporaryDirectory(dir=ART) as tmp, patch.object(p,'run_seed',smoke):
            result = p.run_all(job,'fixture',ROOT,Path(tmp))
            group = Path(tmp)/p.stem(job)
            assert json.loads((group/'summary.json').read_text())==result
            assert len((group/'seeds.csv').read_text().splitlines())==4
            assert result['seeds']==[17,41,73]
            assert all((group/f'seed{s}'/'best.pt').is_file() for s in p.SEEDS)
        gc.collect()
        torch.cuda.empty_cache()
    print('PASS all 12 training-only fixtures and four three-seed summaries')
