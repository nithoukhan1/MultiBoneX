"""Local Phase 09 GPU checks using only training fixtures for forward passes."""
from pathlib import Path
import tempfile, json, hashlib, csv
from types import SimpleNamespace
import torch
from train_pilot import train, RegionalModel, build_flat, split_rows, pair_schedule, LABELS, Images, metrics
from train_baseline import DataLoader, predict as predict_flat
from train_pilot import predict as predict_joint
import numpy as np

BASE=Path(__file__).resolve().parents[1]
ROOT=BASE.parent/'MultiBoneX_V2/dataset'
WEIGHTS=BASE/'artifacts/efficientnet_b3_rwightman-b3899882.pth'

def main():
    torch.set_num_threads(2)
    tr,_=split_rows(ROOT)
    plan,counts=pair_schedule(tr,32,18)
    first=hashlib.sha256(json.dumps(plan,separators=(',',':')).encode()).hexdigest()
    assert first=='ca562bb9a7c9e1febcc6085fd2df685cd4358ff0abff81d1b353ebcaeac8a08b'
    assert sum(counts.values())==3094
    probe=[[r for r in tr if r['region']+'_'+r['status']==c][2] for c in LABELS]
    loader=DataLoader(Images(ROOT,probe,False),batch_size=8)
    torch.manual_seed(17)
    reference=RegionalModel('independent',WEIGHTS)
    torch.manual_seed(17)
    uniform=RegionalModel('uniform',WEIGHTS)
    for k,val in uniform.state_dict().items():
        assert torch.equal(val,reference.state_dict()[k])
    evidence=[]
    uniform.local.register_forward_hook(lambda m,i,o:evidence.append(o.detach()))
    uniform.status.register_forward_pre_hook(lambda m,i:evidence.append(i[0].detach()))
    with torch.no_grad():
        uniform.eval()(torch.randn(2,3,224,224))
    torch.testing.assert_close(evidence[0].mean((2,3))[:,None].expand(-1,11,-1),evidence[1][:,:,:128])
    assert evidence[0].shape[-2:]==(14,14)
    del reference,uniform
    plans=set()
    for arm in ('flat22','se22','binary','uniform'):
        with tempfile.TemporaryDirectory(dir=BASE/'artifacts') as temp:
            out=Path(temp)
            opts=SimpleNamespace(root=ROOT,out=out,manifest=None,arm=arm,seed=17,epochs=35,
                weights=WEIGHTS,batch=8,workers=0,quick=True,commit='fixture',resume=None,stop_after=1)
            train(opts)
            cfg=json.loads((out/'config.json').read_text())
            report=json.loads((out/'metrics.json').read_text())
            assert cfg['train_size']==44 and cfg['test_size']==cfg['validation_size']==0
            assert report['kind']=='training_fixture_only' and report['best_reload_passed']
            assert cfg['class_order']==(['negative','positive'] if arm=='binary' else LABELS)
            assert ('joint_accuracy' in report['metrics'])==(arm!='binary')
            plans.add(json.loads((out/'history.json').read_text())[0]['plan_sha256'])
            for name,digest in json.loads((out/'checksums.json').read_text()).items():
                assert hashlib.sha256((out/name).read_bytes()).hexdigest()==digest
            torch.manual_seed(17)
            model=(RegionalModel if arm=='uniform' else build_flat)(arm,WEIGHTS)
            state=torch.load(out/'best.pt',map_location='cpu',weights_only=True)
            if arm=='se22':
                key=f'features.{len(model.features)-1}.fc1.weight'
                assert not torch.equal(model.state_dict()[key],state['model'][key])
            model.load_state_dict(state['model'])
            probs=(predict_joint if arm=='uniform' else predict_flat)(model.cuda(),loader,'cuda')
            recorded=list(csv.DictReader((out/'validation_predictions.csv').open()))
            assert len(recorded)==22 and [r['sha256'] for r in recorded]==[r['sha256'] for r in probe]
            np.testing.assert_allclose(probs,[[float(row[k]) for k in cfg['class_order']] for row in recorded],atol=1e-6)
            score=metrics(np.arange(22),probs)
            targets=np.arange(22)%2 if arm=='binary' else np.arange(22)
            np.testing.assert_allclose(-np.log(probs[np.arange(22),targets].clip(1e-12)).mean(),
                                       json.loads((out/'history.json').read_text())[0]['validation_loss'])
            assert abs(score['macro_region_auroc']-state['score']['macro_region_auroc'])<1e-6
            print(arm,cfg['parameters'],'parameters, train/reload/prediction checks passed',flush=True)
            del state,model
    assert len(plans)==1
    print('PASS. Four training-only checks, identical batches. Full seed-17 batch schedule starts with',first)

if __name__=='__main__':main()
