"""Phase 11 feature adapters and pinned torchvision ImageNet-1K initialization."""
import hashlib
from pathlib import Path
import re
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models, ops
from train_baseline import CBAM, LABELS, require


class Spec(NamedTuple):
    local: int
    final: int
    filename: str
    sha: str


SPECS = {
    'densenet121': Spec(1024,1024,'densenet121-a639ec97.pth','a639ec97d7c33b07ae66f0b5fb7d0192f95a3b11b7576c66c0126c2a727c4395'),
    'resnet50': Spec(1024,2048,'resnet50-0676ba61.pth','0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a'),
    'convnext_tiny': Spec(384,768,'convnext_tiny-983f1562.pth','983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d'),
    'swin_t': Spec(384,768,'swin_t-704ceda3.pth','704ceda373461b0a224fcdddd75cd2a5e9f8064512ed47adbddef7f343fd147b')
}
METHODS = ('wide','independent','flat22','se22','cbam22')


def locate_weights(name, explicit=None):
    spec = SPECS[name]
    path = Path(explicit) if explicit else Path(torch.hub.get_dir())/'checkpoints'/spec.filename
    if not explicit and not path.is_file():
        path.parent.mkdir(parents=True,exist_ok=True)
        torch.hub.download_url_to_file('https://download.pytorch.org/models/'+spec.filename,
                                       path,hash_prefix=spec.sha,progress=False)
    require(hashlib.sha256(path.read_bytes()).hexdigest()==spec.sha,'Invalid weights for '+name)
    return path


def pretrained(name, path):
    model = getattr(models,name)(weights=None)
    state = torch.load(path,map_location='cpu',weights_only=True)
    if name=='densenet121':
        # The official DenseNet-121 checkpoint predates the modern norm1/conv1 names.
        state = {re.sub(r'(denselayer\d+\.(?:norm|relu|conv))\.([12])\.',r'\1\2.',k):v
                 for k,v in state.items()}
    model.load_state_dict(state,strict=True)
    return model


class Encoder(nn.Module):
    """Return channels-first grids, retaining the stock normalization and pooling order."""
    def __init__(self,name,base):
        super().__init__()
        self.name = name
        self.spec = SPECS[name]
        self.norm = nn.Identity()
        if name=='resnet50':
            self.first=nn.Sequential(base.conv1,base.bn1,base.relu,base.maxpool,
                                     base.layer1,base.layer2,base.layer3)
            self.last=base.layer4
        elif name=='densenet121':
            layers=list(base.features.children())
            self.first=nn.Sequential(*layers[:9])  # through denseblock3
            self.last=nn.Sequential(*layers[9:],nn.ReLU(inplace=False))
        else:
            self.first=base.features[:6]
            self.last=base.features[6:]
            if name=='swin_t':
                self.norm=base.norm
            else:
                self.norm=base.classifier[0]

    def forward(self,x):
        h=self.first(x)
        g=self.last(h)
        if self.name=='swin_t':
            # Swin stages and the final LayerNorm operate on NHWC tensors.
            h=h.permute(0,3,1,2)
            g=self.norm(g).permute(0,3,1,2)
        require(tuple(h.shape[1:])==(self.spec.local,14,14),'Unexpected intermediate representation')
        require(tuple(g.shape[1:])==(self.spec.final,7,7),'Unexpected final representation')
        return h,g

    def pool(self,g):
        pooled=F.adaptive_avg_pool2d(g,1)
        if self.name=='convnext_tiny':
            pooled=self.norm(pooled)
        return pooled.flatten(1)


class ComparisonModel(nn.Module):
    def __init__(self,encoder,arm,head_type,final_grid=False):
        super().__init__()
        if arm not in METHODS and not (arm=='uniform' and final_grid and encoder.name=='convnext_tiny'):
            raise ValueError('Unsupported backbone method '+arm)
        self.encoder=encoder
        self.regional=arm in ('wide','independent','uniform')
        self.final_grid=final_grid
        require(not final_grid or self.regional,'Final grid requires a regional head')
        dim=encoder.spec.final
        if self.regional:
            self.head=head_type(arm,dim if final_grid else encoder.spec.local,dim)
        else:
            # Initialize the linear classifier before any optional gate, identically by seed.
            self.head=nn.Linear(dim,len(LABELS))
            if arm=='se22':
                self.gate=ops.SqueezeExcitation(dim,dim//16)
            elif arm=='cbam22':
                self.gate=CBAM(dim)
            else:
                self.gate=nn.Identity()

    def forward(self,x):
        h,g=self.encoder(x)
        if not self.regional:
            return self.head(self.encoder.pool(self.gate(g)))
        tokens=self.head.local(g if self.final_grid else h).flatten(2).transpose(1,2)
        return self.head.classify(tokens,self.encoder.pool(g))


def build_cross(name,arm,verified_path,head_type,final_grid=False):
    encoder=Encoder(name,pretrained(name,verified_path))
    return ComparisonModel(encoder,arm,head_type,final_grid=final_grid)
