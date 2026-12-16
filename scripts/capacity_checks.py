"""Exploratory interventions on frozen checkpoints, validation images only."""
import csv,json
from pathlib import Path
import numpy as np
import torch
from train_pilot import RegionalModel, split_rows, Images, DataLoader, metrics, predict
from check_pooling import evaluate

BASE=Path(__file__).resolve().parents[1]
OUT=BASE/'results'/'capacity'
JOBS=[(17,'06a_shared_seed17'),(17,'04e_independent'),(41,'06b_shared_seed41'),
      (41,'05c_independent_seed41'),(73,'06d_shared_seed73'),(73,'06c_independent_seed73')]

def write(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def main():
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True,parents=True)
    root=BASE.parent/'MultiBoneX_V2/dataset'
    _,va=split_rows(root)
    assert len(va)==1826
    data=Images(root,va,False)
    loader=DataLoader(data,batch_size=32)
    swaps=[r for r in csv.DictReader((BASE/'results/replication_seed41/pooling.csv').open()) if r['model']=='independent']
    assert [r['seed'] for r in swaps]==['17','41']
    swaps.append(evaluate(loader,73,'06c_independent_seed73'))
    write('swaps.csv',swaps)
    print('Map swap',swaps[-1],flush=True)
    # Apply a single fixed black frame before the original input normalization.
    for im in data.pixels:
        assert im.shape==(224,224)
        im[:11,:]=im[-11:,:]=0
        im[:,:11]=im[:,-11:]=0
    rows=[]
    for seed,job in JOBS:
        d=BASE/'artifacts'/f'pilot_seed{seed}'/job
        ck=torch.load(d/'best.pt',map_location='cpu',weights_only=True)
        cfg=ck['config']
        assert cfg['seed']==seed and cfg['test_size']==0
        net=RegionalModel(cfg['arm'],BASE/'artifacts/efficientnet_b3_rwightman-b3899882.pth')
        net.load_state_dict(ck['model'])
        prob=predict(net.cuda(),loader,'cuda')
        original=json.loads((d/'metrics.json').read_text())['metrics']['macro_region_auroc']
        masked=metrics(np.asarray(data.y),prob)['macro_region_auroc']
        rows.append(dict(seed=seed,arm=cfg['arm'],original=original,masked=masked,
                         loss_pp=100*(original-masked)))
        print(rows[-1],flush=True)
        del net,ck
    write('borders.csv',rows)

if __name__=='__main__':main()
