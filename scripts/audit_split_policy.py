"""Reproduce V2 development exclusions from published metadata. No test pixels or predictions."""
import csv, json, hashlib
from collections import Counter, defaultdict, deque
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]
V2=BASE.parent/'MultiBoneX_V2'
OUT=BASE/'results'/'split_policy'

def read(file):
    with file.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def reachable(graph,roots):
    d=dict.fromkeys(sorted(roots),0)
    q=deque(d)
    while q:
        a=q.popleft()
        for b in graph[a]:
            if b not in d:
                d[b]=d[a]+1
                q.append(b)
    return d

def save(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    release={i['relative_path']:i['sha256'] for i in read(V2/'metadata/MultiBoneX_V2_SHA256_Manifest.csv')}
    file=BASE/'artifacts/local_check/V2/V2_split.csv'
    assert hashlib.sha256(file.read_bytes()).hexdigest()=='7bea5dfc28d475c1d085c530a9a117f4e6e7edfb0bb927c90fd544cf5e267fc8'
    rows=read(file)
    assert release=={i['relative_path']:i['sha256'] for i in rows}
    part={i['relative_path']:i['split'] for i in rows}
    paths=set(part)
    test={p for p in paths if p.startswith('test/')}
    aug={p for p in paths if p.split('/')[-1].lower().startswith('aug_')}
    dev=paths-test-aug
    assert (len(test),len(aug),len(dev))==(3066,8644,10007)
    edges=[(i['file_1'],i['file_2'],int(i['phash_hamming_distance'])) for i in
           read(V2/'reports/duplicate_analysis/perceptual_near_duplicate_candidates.csv')]
    thresholds=[]
    for limit in range(7):
        graph=defaultdict(set)
        cross=[]
        for a,b,k in edges:
            if k>limit:continue
            graph[a].add(b)
            graph[b].add(a)
            if (a in test)!=(b in test):
                cross.append((a,b) if a in test else (b,a))
        d=reachable(graph,test)
        linked=set(d)&dev
        direct={p for t,p in cross}
        thresholds.append(dict(max_distance=limit,cross_pairs=len(cross),direct_test=len(set(t for t,p in cross)),
          direct_unprefixed=len(direct&dev),direct_aug=len(direct&aug),indirect_unprefixed=len(linked-direct),
          all_linked_unprefixed=len(linked),all_linked_aug=len(aug&set(d))))
    assert linked=={p for p in paths if part[p]=='test_link'}
    save('distance_sensitivity.csv',thresholds)
    regions=[]
    for r in sorted(set(i['region'] for i in rows)):
        group={p for p in paths if p.split('/')[1]==r}
        counts=Counter(part[p] for p in group)
        regions.append(dict(region=r,unprefixed=len(dev&group),augmented=len(aug&group),direct=len(dev&group&direct),
          indirect=len((linked-direct)&group),removed_negative=len([p for p in linked&group if '/negative/' in p]),
          removed_positive=len([p for p in linked&group if '/positive/' in p]),train=counts['train'],
          validation=counts['validation'],test=counts['test']))
    save('by_region.csv',regions)
    # Read only development files. Extensions and byte signatures can differ.
    formats=Counter()
    for p in sorted(paths-test):
        data=(V2/'dataset'/p).read_bytes()
        assert hashlib.sha256(data).hexdigest()==release[p]
        kind='JPEG' if data.startswith(bytes.fromhex('ffd8ff')) else 'PNG' if data.startswith(bytes.fromhex('89504e470d0a1a0a')) else 'other'
        formats[p.split('/')[1],p.split('/')[2],p in aug,kind]+=1
    save('development_formats.csv',[dict(region=r,status=s,prefixed=a,format=k,images=n)
                                    for (r,s,a,k),n in sorted(formats.items())])
    inv={}
    for v in ['V1','V2']:
        data=read(BASE/'artifacts/inventory'/(v+'.csv'))
        if v=='V2':assert release=={i['path']:i['sha256'] for i in data}
        a=[i for i in data if i['path'].startswith('test/')]
        b=[i for i in data if not i['path'].startswith('test/')]
        inv[v]=dict(test=len(a),development=len(b),aug_dev=sum('/aug_' in i['path'] for i in b))
        for k in ('sha256','gray_sha256'):
            key=lambda i: (i[k],i['width'],i['height'])
            common=set(map(key,a))&set(map(key,b))
            inv[v][k]=dict(shared_identities=len(common),test_files=sum(key(i) in common for i in a),
                       dev_files=sum(key(i) in common for i in b))
    families=Counter(i['family'] for i in rows if i['split']=='test_link')
    no_aug=reachable({p:graph[p]-aug for p in paths},test)
    summary=dict(inventory=inv,edges=len(edges),cross_different_region=sum(a.split('/')[1]!=b.split('/')[1] for a,b in cross),
      cross_different_status=sum(a.split('/')[2]!=b.split('/')[2] for a,b in cross),
      direct_test_related_pairs_by_distance=dict(sorted(Counter(k for a,b,k in edges if (a in test)!=(b in test)).items())),
      linked_by_hops=dict(sorted(Counter(d[p] for p in linked).items())),linked_families=len(families),
      largest_five_families_removed_counts=sorted(families.values(),reverse=True)[:5],
      only_via_aug=len(linked-set(no_aug)),linked_dev_to_test_total=len(set(d)-test),
      validation_aug_pairs=sum({part[a],part[b]}=={'offline_aug','validation'} for a,b,k in edges),
      direct_validation_aug_matches_same_label=sum({part[a],part[b]}=={'offline_aug','validation'} and
                                             a.split('/')[1:3]==b.split('/')[1:3] for a,b,k in edges))
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':
    main()
