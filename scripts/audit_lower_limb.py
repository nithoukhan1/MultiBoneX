"""Further exploratory development-only scan of lower limb augmentations, allowing affine changes and reflection."""
from audit_aug_validation import (cv2,np,OUT,SPLIT,features,ThreadPoolExecutor,defaultdict,csv,Counter,json,hashlib,ROOT)

def extract(im):
    k,d=cv2.SIFT_create(nfeatures=170,contrastThreshold=.012).detectAndCompute(im,None)
    if d is not None: d=np.sqrt(d/np.maximum(1,d.sum(axis=1,keepdims=True)))
    return np.float32([a.pt for a in k]),d

def load(r):
    p=r['relative_path']
    assert p.startswith('train_val/') and r['split'] in ('offline_aug','validation')
    data=(ROOT/p).read_bytes()
    assert hashlib.sha256(data).hexdigest()==r['sha256']
    im=cv2.imdecode(np.frombuffer(data,np.uint8),0)
    return p,im,*extract(im)

def scan(aug,refs,desc,labels,local):
    p,img,xy,d=aug
    if d is None or len(d)<6:return []
    hits=defaultdict(list)
    for a,b in cv2.BFMatcher().knnMatch(d,desc,k=2):
        if a.distance<.86*b.distance:
            hits[labels[a.trainIdx]].append((a.queryIdx,local[a.trainIdx]))
    out=[]
    for j,pairs in hits.items():
        if len(pairs)<6: continue
        ref,v,pt,_=refs[j]
        x,y=np.array(pairs).T
        src,tgt=pt[y],xy[x]
        mat,inliers=cv2.estimateAffine2D(src,tgt,method=cv2.RANSAC,ransacReprojThreshold=3.0)
        if mat is None or inliers.sum()<6:continue
        good=src[inliers.ravel()==1]
        if len(set(map(tuple,good)))<5 or cv2.contourArea(cv2.convexHull(good))<.02*224**2:continue
        scales=np.linalg.svd(mat[:,:2],compute_uv=False)
        if min(scales)<.50 or max(scales)>1.8:continue
        try:
            _,mat=cv2.findTransformECC(v,img,mat.astype(np.float32),cv2.MOTION_AFFINE,
                  (cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,25,1e-5),None,5)
        except cv2.error: continue
        warp=lambda z:cv2.warpAffine(z,mat,(224,224))
        mask=warp(np.full_like(v,255))==255
        mask[:8]=mask[-8:]=False
        mask[:,:8]=mask[:,-8:]=False
        if mask.mean()<.55:continue
        a,b=warp(v)[mask],img[mask]
        if min(a.std(),b.std())<5:continue
        corr=float(np.corrcoef(a,b)[0,1])
        if corr>=.97:
            out.append((p,ref,int(j%2),int(inliers.sum()),round(corr,6)))
    return out

def main():
    assert hashlib.sha256(SPLIT.read_bytes()).hexdigest()=='7bea5dfc28d475c1d085c530a9a117f4e6e7edfb0bb927c90fd544cf5e267fc8'
    groups=defaultdict(lambda:defaultdict(list))
    for r in csv.DictReader(SPLIT.open(encoding='utf-8-sig')):
        if r['region'].startswith('Leg') and r['split'] in ('validation','offline_aug'):
            groups[r['region'],r['status']][r['split']].append(r)
    matches=[]
    with ThreadPoolExecutor(5) as pool:
        for key,part in sorted(groups.items(),key=lambda x:len(x[1]['validation'])):
            refs=[]
            for p,v,k,d in pool.map(load,part['validation']):
                fv=cv2.flip(v,1)
                refs.extend([(p,v,k,d),(p,fv,*extract(fv))])
            desc=np.concatenate([v[3] for v in refs if v[3] is not None])
            labels=np.concatenate([np.full(len(v[3]),i) for i,v in enumerate(refs) if v[3] is not None])
            local=np.concatenate([np.arange(len(v[3])) for v in refs if v[3] is not None])
            def one(row):
                return scan(load(row),refs,desc,labels,local)
            pairs=[q for r in pool.map(one,part['offline_aug']) for q in r]
            matches.extend(pairs)
            print(key,len(part['offline_aug']),len(pairs),flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'private_lower_limb.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['aug','validation','flipped','inliers','correlation'])
        w.writerows(matches)
    stats=dict(opencv=cv2.__version__,pairs=len(matches),unique_aug=len(set(q[0] for q in matches)),
               unique_validation=len(set(q[1] for q in matches)),
               per_region_pairs=dict(Counter(q[0].split('/')[1] for q in matches)),
               pairs_at_099=sum(q[-1]>=.99 for q in matches))
    print(stats)
    (OUT/'lower_limb_summary.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':
    main()
