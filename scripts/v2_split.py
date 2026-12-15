"""Deterministic conservative provisional split using the supplied V2 candidate pairs."""
from release_checks import Path, Counter, defaultdict, sha, io, csv, json, write_json

def make_split(rows,edges,seed,out):
    out=Path(out)
    paths={p for p,n,h in rows}
    if len(paths)!=21717 or len({h for p,n,h in rows})!=len(paths):
        raise ValueError('Unexpected V2 image identity')
    parents={p:p for p in paths}
    def find(p):
        while parents[p]!=p:
            parents[p]=parents[parents[p]]
            p=parents[p]
        return p
    for a,b in edges:
        x,y=sorted((find(a),find(b)))
        parents[y]=x
    testgroups={find(p) for p in paths if p.startswith('test/')}
    groups=defaultdict(list)
    assignment={}
    def label(p):
        return '/'.join(p.split('/')[1:3])
    for p in sorted(paths):
        part,region,status,name=p.split('/')
        if part=='test':
            assignment[p]='test'
        elif part!='train_val':
            raise ValueError('Unknown partition')
        elif name.lower().startswith('aug_'):
            assignment[p]='offline_aug'
        elif find(p) in testgroups:
            assignment[p]='test_link'
        else:
            groups[find(p)].append(p)
    totals=Counter(label(p) for group in groups.values() for p in group)
    if len(totals)!=22:
        raise ValueError('Missing eligible labels')
    val=Counter()
    # Largest groups first. Stable seeded order for ties, including singletons.
    for key in sorted(groups,key=lambda k:(-len(groups[k]),sha(f'{seed}|{k}'.encode()))):
        counts=Counter(label(p) for p in groups[key])
        gain=sum(((5*val[c]-totals[c])**2-(5*(val[c]+n)-totals[c])**2)/totals[c] for c,n in counts.items())
        if gain>0:
            val.update(counts)
        for p in groups[key]:
            assignment[p]='validation' if gain>0 else 'train'
    labels={s:Counter(label(p) for p in paths if assignment[p]==s) for s in ('train','validation','test')}
    if not all(set(v)==set(totals) for v in labels.values()):
        raise ValueError('Incomplete label coverage')
    family_sets=[{find(p) for p in paths if assignment[p]==s} for s in labels]
    if sum(map(len,family_sets))!=len(set.union(*family_sets)):
        raise ValueError('Family overlaps split')
    counts=Counter(assignment.values())
    if counts['test']!=3066 or counts['offline_aug']!=8644:
        raise ValueError('Unexpected test or augmentation count')
    info=dict(status='provisional',rule='All supplied candidate edges, including offline augmentation bridges',
              seed=seed,pairs=len(edges),counts=counts,labels=labels,
              linked_families_across_included_splits=0,
              edge_digest=sha(json.dumps(edges,separators=(',',':')).encode()))
    manifest=io.StringIO(newline='')
    writer=csv.writer(manifest,lineterminator='\n')
    writer.writerow(['relative_path','sha256','region','status','family','split'])
    for p,n,h in sorted(rows):
        writer.writerow([p,h,*p.split('/')[1:3],sha(find(p).encode()),assignment[p]])
    blob=manifest.getvalue().encode()
    info['manifest_sha256']=sha(blob)
    (out/'V2_split.csv').write_bytes(blob)
    write_json(out/'V2_split_report.json',info)
    return info
