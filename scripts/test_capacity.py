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
    assert sum(p.numel() for p in shared.parameters())==10843284
    assert all(torch.equal(v,shared.state_dict()[k]) for k,v in ind.state_dict().items())
    features=[]
    def capture(module,inputs):
        features.append(inputs[0].detach().clone())
    ind.status.register_forward_pre_hook(capture)
    shared.status.register_forward_pre_hook(capture)
    x=torch.rand(3,3,224,224)
    with torch.no_grad():
        ind.eval()(x)
    _,t=shared.eval()(x)
    pooled=features[0][:,:,:128].mean(1,keepdim=True).expand(-1,11,-1)
    torch.testing.assert_close(pooled,features[1][:,:,:128],rtol=1e-5,atol=1e-6)
    assert torch.equal(features[0][:,:,128:],features[1][:,:,128:])
    t[:,0].sum().backward()
    assert all(s[0].weight.grad.norm()>0 for s in shared.scorers)
    print(seed,'same initialization, averaged pooling, intact embeddings and gradients OK')

if __name__=='__main__':
    torch.set_num_threads(3)
    for seed in (17,41,73):
        check(seed)
