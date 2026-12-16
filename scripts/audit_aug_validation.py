"""Development-only stress test of adding all aug_ files to the existing train split.
Private candidate list. Positive matches are similarity flags, not proof of lineage.
"""
import csv, hashlib, json
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parent / 'MultiBoneX_V2' / 'dataset'
OUT = BASE / 'artifacts' / 'phase09_audit'
SPLIT = BASE / 'artifacts/local_check/V2/V2_split.csv'
cv2.setNumThreads(1)

def features(row):
    p = row['relative_path']
    assert p.startswith('train_val/') and row['split'] in ('validation','offline_aug')
    data = (ROOT/p).read_bytes()
    assert hashlib.sha256(data).hexdigest() == row['sha256']
    image = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_GRAYSCALE)
    assert image.shape == (224,224)
    pts,d = cv2.SIFT_create(nfeatures=80,contrastThreshold=.015).detectAndCompute(image,None)
    return p,image,np.float32([k.pt for k in pts]),d

def search(aug, refs, desc, labels, local):
    p,img,xy,d = aug
    if d is None or len(d)<8 or len(desc)<2:
        return []
    hits=defaultdict(list)
    for a,b in cv2.BFMatcher().knnMatch(d,desc,k=2):
        if a.distance < .75*b.distance:
            hits[labels[a.trainIdx]].append((a.queryIdx,local[a.trainIdx]))
    out=[]
    for j,pairs in hits.items():
        if len(pairs)<8: continue
        ref,v,pt,_ = refs[j]
        x,y = np.array(pairs).T
        src,tgt = pt[y],xy[x]
        mat,inliers=cv2.estimateAffinePartial2D(src,tgt,method=cv2.RANSAC,ransacReprojThreshold=2.0)
        if mat is None or inliers.sum()<8: continue
        good=src[inliers.ravel()==1]
        if cv2.contourArea(cv2.convexHull(good)) < .025*224**2: continue
        transform=lambda z:cv2.warpAffine(z,mat,(224,224))
        mask=(transform(np.ones_like(v)*255)==255)
        mask[:8]=mask[-8:]=False
        mask[:,:8]=mask[:,-8:]=False
        if mask.mean()<.55:continue
        a,b=transform(v)[mask],img[mask]
        if min(a.std(),b.std())<5:continue
        corr=float(np.corrcoef(a,b)[0,1])
        if corr>=.97:
            out.append((p,ref,len(pairs),int(inliers.sum()),round(corr,6)))
    return out

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    assert hashlib.sha256(SPLIT.read_bytes()).hexdigest()=='7bea5dfc28d475c1d085c530a9a117f4e6e7edfb0bb927c90fd544cf5e267fc8'
    groups=defaultdict(lambda:defaultdict(list))
    for row in csv.DictReader(SPLIT.open(encoding='utf-8-sig')):
        if row['split'] in ('validation','offline_aug'):
            groups[row['region'],row['status']][row['split']].append(row)
    matches=[]
    with ThreadPoolExecutor(5) as pool:
        for key,part in sorted(groups.items(),key=lambda x:-len(x[1]['offline_aug'])):
            if not part['offline_aug']: continue
            refs=[x for x in pool.map(features,part['validation']) if x[3] is not None]
            desc=np.concatenate([v[3] for v in refs])
            labels=np.concatenate([np.full(len(v[3]),i) for i,v in enumerate(refs)])
            local=np.concatenate([np.arange(len(v[3])) for v in refs])
            def one(row):
                return search(features(row),refs,desc,labels,local)
            pairs=[q for r in pool.map(one,part['offline_aug']) for q in r]
            matches.extend(pairs)
            print(key,len(part['offline_aug']),len(pairs),flush=True)
    with (OUT/'private_aug_validation.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['aug','validation','matches','inliers','correlation'])
        w.writerows(matches)
    stats=dict(opencv=cv2.__version__,pairs=len(matches),unique_aug=len(set(q[0] for q in matches)),
               unique_validation=len(set(q[1] for q in matches)),
               per_region_pairs=dict(Counter(q[0].split('/')[1] for q in matches)),
               pairs_at_099=sum(q[-1]>=.99 for q in matches))
    print(stats)
    (OUT/'aug_validation_summary.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':
    main()
