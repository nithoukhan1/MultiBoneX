"""Exploratory validation diagnostics on the six frozen phase 07 comparison checkpoints."""
import json
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
from compare_capacity import BASE, CBAM_JOBS, write, read_rows

OUT=BASE/'results'/'matched_cbam'

def borders():
    import torch
    from train_baseline import network, split_rows, Images, DataLoader, predict, metrics
    torch.set_num_threads(3)
    root=BASE.parent/'MultiBoneX_V2/dataset'
    _,va=split_rows(root)
    data=Images(root,va,False)
    assert len(data)==1826
    for im in data.pixels:
        assert im.shape==(224,224)
        im[:11,:]=im[-11:,:]=0
        im[:,:11]=im[:,-11:]=0
    loader=DataLoader(data,batch_size=32)
    existing=read_rows(BASE/'results/capacity/borders.csv')
    rows=[]
    for seed,job in CBAM_JOBS[::2]:
        d=BASE/'artifacts'/f'pilot_seed{seed}'/job
        state=torch.load(d/'best.pt',map_location='cpu',weights_only=True)
        assert state['config']['seed']==seed and state['config']['arm']=='cbam22'
        model=network('cbam22',BASE/'artifacts/efficientnet_b3_rwightman-b3899882.pth')
        model.load_state_dict(state['model'])
        p=predict(model.cuda(),loader,'cuda')
        score=metrics(np.array(data.y),p)['macro_region_auroc']
        ref=next(r for r in existing if r['arm']=='independent' and int(r['seed'])==seed)
        rows.append(dict(seed=seed,cbam22=score,independent=float(ref['masked']),
            delta_pp=100*(float(ref['masked'])-score)))
        print('Border mask',rows[-1],flush=True)
        del model,state
    write(OUT,'borders.csv',rows)

def diagnostics():
    pairs=[]
    predictions={}
    routing=[]
    for idx,(seed,job) in enumerate(CBAM_JOBS):
        d=BASE/'artifacts'/f'pilot_seed{seed}'/job
        cfg=json.loads((d/'config.json').read_text())
        data=read_rows(d/'validation_predictions.csv')
        labels=cfg['class_order']
        ids=[tuple(r[k] for k in ('sha256','region','status','family')) for r in data]
        if idx==0:
            reference,order=ids,labels
            y=np.array([labels.index(r['region']+'_'+r['status']) for r in data])
            assert len(y)==1826
        assert reference==ids and order==labels
        def macro(score):
            return np.mean([roc_auc_score(y[y//2==i]%2,score[y//2==i]) for i in range(11)])
        p=np.array([[float(r[c]) for c in labels] for r in data])
        predictions[seed,cfg['arm']]=p
        pair=p.reshape(-1,11,2)
        mass=pair.sum(2)
        def conditional(g):
            k=np.arange(len(y))
            assert (mass[k,g]>0).all()
            return macro(pair[k,g,1]/mass[k,g])
        routing.append(dict(seed=seed,arm=cfg['arm'],soft=macro(np.array([float(r['positive_probability']) for r in data])),
                            hard=conditional(mass.argmax(1)),known_region_oracle=conditional(y//2)))
        if idx%2:
            a=predictions[seed,'cbam22'].argmax(1)==y
            b=p.argmax(1)==y
            pairs.append(dict(seed=seed,both_correct=(a&b).sum(),only_cbam_correct=(a&~b).sum(),
                only_independent_correct=(~a&b).sum(),both_wrong=(~a&~b).sum()))
    write(OUT,'joint_errors.csv',pairs)
    write(OUT,'routing.csv',routing)
    # Equal-weight probability averages, with two forward passes in every group.
    from itertools import combinations
    rows=[]
    for (s1,m1),(s2,m2) in combinations(predictions,2):
        p=(predictions[s1,m1]+predictions[s2,m2])/2
        pred=p.argmax(1)
        group=m1 if m1==m2 else ('mixed_same_seed' if s1==s2 else 'mixed_different_seeds')
        rows.append(dict(group=group,model1=m1,seed1=s1,model2=m2,seed2=s2,
            macro_auc=macro(p[:,1::2].sum(axis=1)),joint_accuracy=np.mean(pred==y),
            joint_macro_f1=f1_score(y,pred,average='macro')))
    assert len(rows)==15
    write(OUT,'pair_averages.csv',rows)
    for group in sorted(set(r['group'] for r in rows)):
        print(group,[round(np.mean([r[k] for r in rows if r['group']==group]),5)
            for k in ('macro_auc','joint_accuracy','joint_macro_f1')],flush=True)

if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    diagnostics()
    borders()
