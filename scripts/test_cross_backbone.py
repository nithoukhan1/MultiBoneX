"""Offline GPU checks on training-only fixtures. Never score validation or official test images."""
from pathlib import Path
from types import SimpleNamespace
import csv, hashlib, json, tempfile, gc
import numpy as np
import torch
from train_pilot import train, RegionalHead, predict, split_rows, Images, LABELS, DataLoader
from train_baseline import predict as predict_flat
from cross_backbone import SPECS, METHODS, locate_weights, build_cross, pretrained, Encoder

BASE=Path(__file__).resolve().parents[1]
ROOT=BASE.parent/'MultiBoneX_V2/dataset'
ART=BASE/'artifacts'

def signature(module):
    h=hashlib.sha256()
    for k,v in module.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def check_native(name,weights):
    net=pretrained(name,weights).eval()
    x=torch.randn(1,3,224,224)
    with torch.no_grad():
        native=net(x)
        encoder=Encoder(name,net).eval()
        h,g=encoder(x)
        linear={'resnet50':'fc','densenet121':'classifier','swin_t':'head','convnext_tiny':'classifier'}[name]
        fc=getattr(net,linear)
        if name=='convnext_tiny': fc=fc[-1]
        torch.testing.assert_close(native,fc(encoder.pool(g)),rtol=1e-5,atol=1e-5)
        print(name,'native logits reproduced',h.shape,g.shape,flush=True)

def check_one(name,arm,weights,reference,loader,plans):
    torch.manual_seed(17)
    model=build_cross(name,arm,weights,RegionalHead)
    key='regional' if model.regional else 'flat'
    init=signature(model.head)
    assert reference.setdefault(key,init)==init
    initial={k:signature(m) for k,m in model.named_children() if k!='encoder'}
    with tempfile.TemporaryDirectory(dir=ART) as tmp:
        out=Path(tmp)
        args=SimpleNamespace(root=ROOT,out=out,manifest=None,arm=arm,backbone=name,seed=17,epochs=35,
                weights=weights,batch=4,workers=0,quick=True,commit='fixture',resume=None,stop_after=1)
        train(args)
        cfg=json.loads((out/'config.json').read_text())
        assert cfg['backbone']==name and cfg['arm']==arm and cfg['weights_sha256']==SPECS[name].sha
        assert cfg['train_size']==44 and cfg['test_size']==cfg['validation_size']==0
        report=json.loads((out/'metrics.json').read_text())
        assert report['best_reload_passed'] and report['kind']=='training_fixture_only'
        plans.add(json.loads((out/'history.json').read_text())[0]['plan_sha256'])
        for f,d in json.loads((out/'checksums.json').read_text()).items():
            assert hashlib.sha256((out/f).read_bytes()).hexdigest()==d
        ck=torch.load(out/'best.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(ck['model'])
        for k,v in initial.items():
            if k=='gate' and arm=='flat22':continue
            assert v!=signature(getattr(model,k)),(name,arm,k)
        probs=(predict if model.regional else predict_flat)(model.cuda(),loader,'cuda')
        rows=list(csv.DictReader((out/'validation_predictions.csv').open()))
        np.testing.assert_allclose(probs,[[float(r[k]) for k in LABELS] for r in rows],atol=1e-6)
        np.testing.assert_allclose(probs.sum(1),1,atol=1e-6)
        print('PASS',name,arm,cfg['parameters'],report['peak_mib'],flush=True)
        return cfg['parameters']

def main():
    torch.set_num_threads(3)
    tr,_=split_rows(ROOT)
    probe=[[r for r in tr if r['region']+'_'+r['status']==c][2] for c in LABELS]
    loader=DataLoader(Images(ROOT,probe,False),batch_size=4)
    plans=set()
    matrix={}
    for name,spec in SPECS.items():
        weights=locate_weights(name,ART/spec.filename)
        check_native(name,weights)
        reference={}
        matrix[name]={}
        for arm in METHODS:
            matrix[name][arm]=check_one(name,arm,weights,reference,loader,plans)
            gc.collect()
            torch.cuda.empty_cache()
        assert matrix[name]['wide']==matrix[name]['independent']
    assert len(plans)==1
    (ART/'phase11_fixture_params.json').write_text(json.dumps(matrix,indent=2))
    print('PASS all Phase 11 fixtures',flush=True)

if __name__=='__main__':main()
