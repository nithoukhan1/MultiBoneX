"""Shared, standard-library-only notebook functions. Counts, bytes and hashes preserve multiplicity."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, defaultdict
from datetime import datetime, timezone
import os, csv, gzip, hashlib, json, platform, io, base64, zlib

def sha(data):
    return hashlib.sha256(data).hexdigest()

def discover(mount, tag):
    required={'train_val','test'} if tag=='V2' else {'train','valid','test'}
    mount=Path(mount)
    todo=[mount]
    hits=[]
    for depth in range(5):
        following=[]
        for folder in todo:
            if not folder.is_dir():
                continue
            dirs=[p for p in folder.iterdir() if p.is_dir() and not p.name.startswith('.')]
            if required.issubset({p.name for p in dirs}):
                hits.append(folder)
            else:
                following.extend(dirs)
        todo=following
    if len(hits)!=1:
        raise ValueError(f'Expected one {tag} image root under {mount}. Found {len(hits)}. Check the attachment and version.')
    return hits[0]

def scan(root):
    def stop(e):
        raise e
    def measure(p):
        data=(root/p).read_bytes()
        return (p,len(data),sha(data))
    paths=sorted((Path(d)/n).relative_to(root).as_posix()
          for d,_,names in os.walk(root,onerror=stop) for n in names
          if n.lower().endswith(('.png','.jpg','.jpeg','.bmp','.tiff','.tif','.webp')))
    if not paths:
        raise ValueError('No images found')
    rows=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i in range(0,len(paths),1000):
            rows.extend(pool.map(measure,paths[i:i+1000]))
            if len(rows)%5000==0 or len(rows)==len(paths):
                print('Read',len(rows),'of',len(paths),flush=True)
    return rows

def signature(rows):
    return sha(''.join(f'{p}\t{size}\t{h}\n' for p,size,h in sorted(rows)).encode())

def summarize(rows):
    groups=defaultdict(list)
    for p,size,h in rows:
        groups['/'.join(p.split('/')[:2])].append((p,size,h))
    return dict(images=len(rows),bytes=sum(size for _,size,_ in rows),
                sha256=signature(rows),contents=signature([('',n,h) for _,n,h in rows]),
                assignments=signature([(p.rsplit('/',1)[0],n,h) for p,n,h in rows]),
                groups={k:signature(v) for k,v in groups.items()})

def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,sort_keys=True),encoding='utf8')

def verify(mount,tag,expected,out):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    root=discover(mount,tag)
    print('Selected',root)
    rows=scan(root)
    actual=summarize(rows)
    passed=actual==expected
    content=actual['contents']==expected['contents']
    labels=actual['assignments']==expected['assignments']
    changes=[k for k in sorted(set(actual['groups'])|set(expected['groups']))
             if expected['groups'].get(k)!=actual['groups'].get(k)]
    if passed:
        reason='exact image tree match'
    elif labels:
        reason='same files with same folder assignments, but filenames differ'
    elif content:
        reason='same image contents and multiplicities, but folder assignments or names differ'
    else:
        reason='image contents or copy counts differ'
    result=dict(dataset=tag,root=str(root),utc=datetime.now(timezone.utc).isoformat(),
                python=platform.python_version(),passed=passed,diagnosis=reason,
                content_match=content,folder_assignment_match=labels,changed_groups=changes,
                actual={k:v for k,v in actual.items() if k!='groups'},
                expected={k:v for k,v in expected.items() if k!='groups'})
    write_json(out/(tag+'_receipt.json'),result)
    print(json.dumps(result,indent=2))
    if not passed:
        # Keep only hashes for private offline reconciliation.
        with gzip.open(out/(tag+'_diff_input.csv.gz'),'wt',encoding='utf8',newline='') as f:
            w=csv.writer(f)
            w.writerow(['path_sha256','parent_sha256','image_sha256','bytes'])
            for p,n,h in rows:
                w.writerow([sha(p.encode()),sha(p.rsplit('/',1)[0].encode()),h,n])
        print('HOLD. Review receipt and private diff input. No split generated.')
    return result,rows
