"""ConvNeXt-Tiny conditional status correction and paired ranking, Phases 13B-E."""
import torch
from torch import nn
from torch.nn import functional as F

MODES = {'residual':'none', 'residual_rank':'ordinary',
         'residual_uniform':'uniform', 'residual_swap':'uniform_or_exchange'}
BOUND, MARGIN, WEIGHT = 1.0, 0.1, 0.1
PARTS = ['anatomy','baseline_status','corrected_status','rank_unweighted']


def configure(arm):
    ranked = MODES[arm] != 'none'
    return dict(status_pooling='centered_residual', spatial_locations=49, attention_scorers=11,
                correction_bound=BOUND, baseline_weight=.5, corrected_weight=.5,
                ranking_reference=MODES[arm], ranking_margin=MARGIN if ranked else 0.,
                ranking_weight=WEIGHT if ranked else 0., ranking_scope='scorers_only' if ranked else 'none')


def residual_head(base):
    class ResidualHead(base):
        def __init__(self, arm, local_channels, global_channels):
            super().__init__('independent',local_channels,global_channels)
            self.readout = nn.Linear(128,11,bias=False)

        def attention(self,h):
            scores = torch.cat([scorer(h) for scorer in self.scorers],2).transpose(1,2)
            return scores.float().softmax(-1)

        def classify(self,h,global_features):
            if h.shape[1:] != (49,128):
                raise ValueError('Expected 49 projected features of width 128')
            a = self.anatomy(global_features).float()
            mean = h.mean(1,keepdim=True).expand(-1,11,-1)
            emb = self.emb.weight.expand(len(h),-1,-1)
            b = self.status(torch.cat([mean,emb],dim=-1)).squeeze(-1).float()
            w = self.attention(h)
            c = correction(w,h,self.readout.weight)
            if self.training:
                return a,b+c,b,h
            return a,b+c
    return ResidualHead


def correction(weights,features,readout):
    # Center before pooling so exactly uniform weights give an exact zero.
    diff = (weights - 1./features.size(1)) @ features
    return BOUND*torch.tanh((diff*readout).sum(-1)/BOUND)


def gap(scores):
    # pair_schedule places the negative example first.
    return scores[1::2] - scores[::2]


def ranking(head,h,baseline,labels,npairs,arm):
    mode = MODES[arm]
    zero = h.new_zeros(())
    if mode=='none' or not npairs:
        return zero,zero
    size = 2*npairs
    y = labels[:size]
    if len(y)!=size or not torch.all((y[::2]%2==0) & (y[1::2]==y[::2]+1)):
        raise ValueError('Pairs must be negative then positive for the same region')
    idx = torch.arange(size,device=h.device)
    reg = y//2
    # Only the scorer sees auxiliary gradients. Supervised losses still update all paths.
    x = h[:size].detach()
    b = baseline.detach()[idx,reg]
    v = head.readout.weight.detach()[reg,None,:]
    w = head.attention(x)[idx,reg,None,:]
    own = gap(b + correction(w,x,v).squeeze(1))
    reference = torch.zeros_like(own) if mode=='ordinary' else gap(b)
    swaps = zero
    if mode=='uniform_or_exchange':
        # Exchange adjacent maps, retaining each recipient's features and embedding.
        exchanged = w.detach()[idx ^ 1]
        other = gap(b + correction(exchanged,x,v).squeeze(1))
        swaps = (other > reference).float().sum()
        reference = torch.maximum(reference,other)
    return F.relu(MARGIN+reference-own).mean(),swaps


def objective(head,outputs,labels,npairs,arm):
    anatomy,corrected,base,h = outputs
    reg = labels//2
    idx = torch.arange(len(labels),device=labels.device)
    target = (labels%2).float()
    region_loss = F.cross_entropy(anatomy,reg)
    plain_loss = F.binary_cross_entropy_with_logits(base[idx,reg],target)
    final_loss = F.binary_cross_entropy_with_logits(corrected[idx,reg],target)
    rank,swaps = ranking(head,h,base,labels,npairs,arm)
    loss = region_loss + .5*(plain_loss+final_loss) + WEIGHT*rank
    parts = torch.stack([region_loss,plain_loss,final_loss,rank]).detach()
    return loss,parts,swaps
