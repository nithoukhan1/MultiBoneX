"""Training-only checks for the 11-scorer shared-map control."""
import torch
from pathlib import Path
from train_pilot import RegionalModel

weights=Path(__file__).resolve().parents[1]/'artifacts'/'efficientnet_b3_rwightman-b3899882.pth'

def check(seed):
    torch.manual_seed(seed)
    ind=RegionalModel('independent',weights)
    torch.manual_seed(seed)
    shared=RegionalModel('shared',weights)
    torch.manual_seed(seed)
    wide=RegionalModel('wide',weights)
    assert sum(p.numel() for p in shared.parameters())==10843284
    assert all(torch.equal(v,shared.state_dict()[k]) for k,v in ind.state_dict().items())
    assert sum(p.numel() for p in wide.parameters())==10843284
    assert all(torch.equal(v,wide.state_dict()[k]) for k,v in ind.state_dict().items())
    features=[]
    def capture(module,inputs):
        features.append(inputs[0].detach().clone())
    ind.status.register_forward_pre_hook(capture)
    shared.status.register_forward_pre_hook(capture)
    wide.status.register_forward_pre_hook(capture)
    grids=[]
    wide.local.register_forward_hook(lambda module,inputs,out: grids.append(out.detach()))
    x=torch.rand(3,3,224,224)
    with torch.no_grad():
        ind.eval()(x)
    _,t=shared.eval()(x)
    pooled=features[0][:,:,:128].mean(1,keepdim=True).expand(-1,11,-1)
    torch.testing.assert_close(pooled,features[1][:,:,:128],rtol=1e-5,atol=1e-6)
    assert torch.equal(features[0][:,:,128:],features[1][:,:,128:])
    t[:,0].sum().backward()
    assert all(s[0].weight.grad.norm()>0 for s in shared.scorers)
    _,t=wide.eval()(x)
    # Independent direct computation with one 704-unit hidden layer.
    with torch.no_grad():
        grid=grids[0].flatten(2).transpose(1,2)
        weights1=torch.cat([s[0].weight for s in wide.scorers])
        bias1=torch.cat([s[0].bias for s in wide.scorers])
        weights2=torch.cat([s[2].weight for s in wide.scorers],dim=1)/(11**0.5)
        score=torch.tanh(grid@weights1.T+bias1)@weights2.T
        pooled=(score.transpose(1,2).softmax(-1)@grid).expand(-1,11,-1)
        torch.testing.assert_close(pooled,features[2][:,:,:128],rtol=1e-5,atol=1e-6)
        assert torch.equal(features[0][:,:,128:],features[2][:,:,128:])
    t[:,0].sum().backward()
    assert all(s[0].weight.grad.norm()>0 for s in wide.scorers)
    print(seed,'same initialization, mean map, wide scorer, intact embeddings and gradients OK')

if __name__=='__main__':
    torch.set_num_threads(3)
    for seed in (17,41,73):
        check(seed)
