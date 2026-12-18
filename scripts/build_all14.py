"""Build the 15 Kaggle launchers and their 45-row run register."""
import hashlib
import json
from pathlib import Path
import zipfile
import nbformat as nb
import train_all14 as t

BASE=Path(__file__).resolve().parents[1]
DEST=BASE/'notebooks/phase14'
REV='1d5e41386feda70977072fbbe303d2d7ed78aa9c'
HASHES={'scripts/train_baseline.py': 'b128f8f9b34eab2947219a86db16af3ba259c0acfb173e9e2b7ad07d67f07ac9',
        'scripts/release_checks.py': '7ff1db982bbfff95c2482195beb19980ce834c7e25bbf58ad5ea095ef8a67190',
        'scripts/v2_split.py': '3dc2f5b0eef83e2c2f4ce58841f4efc9ec1ba145fdd8047ccae2e2194544bab8',
        'scripts/cross_backbone.py': '928f760ef62dcc1cb9a408b036c94da5deff0c94a39bd848499dc2196d923048',
        'scripts/kaggle_v2.py': '4edc27fafb4326fffa3e17a7a22137f6a9faed1fde94bf418efcaa3adc201798',
        'scripts/train_all14.py': 'e301449233c1875949f65b417e6cfe0844906cec3b2bf5eb07393e8df70081fe'}
NAMES=['EfficientNet-B3','DenseNet-121','ResNet-50','ConvNeXt-Tiny','Swin Transformer Tiny']
METHODS=['standard head','extra squeeze-and-excitation (SE)','extra convolutional block attention (CBAM)']

SETUP="""
import json, os, subprocess, sys, tempfile, urllib.request
import torch
if not torch.cuda.is_available():
    raise RuntimeError('Select a GPU accelerator before running this notebook.')
ROOT=find_v2(root=ROOT_OVERRIDE)
WORK=Path('/kaggle/working')
CODE=Path(tempfile.mkdtemp(prefix='mbx14-'))/'repo'
try:
    subprocess.run(['git','clone','--no-checkout','--single-branch','--branch','study/v2-baselines',
                    'https://github.com/nithoukhan1/MultiBoneX.git',str(CODE)],check=True,timeout=120,
                   env=dict(os.environ,GIT_TERMINAL_PROMPT='0'))
    subprocess.run(['git','checkout','--detach',REV],cwd=CODE,check=True,timeout=45)
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=CODE,text=True).strip()!=REV:
        raise RuntimeError('Wrong trainer revision')
except (subprocess.SubprocessError,FileNotFoundError):
    print('Git clone unavailable. Fetching the pinned scripts directly.')
    CODE=Path(tempfile.mkdtemp(prefix='mbx14-source-'))
    (CODE/'scripts').mkdir()
    for name in CODE_HASHES:
        url=f'https://raw.githubusercontent.com/nithoukhan1/MultiBoneX/{REV}/{name}'
        with urllib.request.urlopen(url,timeout=60) as stream:
            (CODE/name).write_bytes(stream.read())
for name,digest in CODE_HASHES.items():
    if hashlib.sha256((CODE/name).read_bytes()).hexdigest()!=digest:
        raise RuntimeError('Code digest mismatch for '+name)
print('Verified',REV,torch.cuda.get_device_name(0),RUN,SEEDS)
"""

LAUNCH="""
command=[sys.executable,'-u',str(CODE/'scripts/train_all14.py'),'--job',JOB,
         '--root',str(ROOT),'--work',str(WORK),'--revision',REV,'--workers','2']
if RESTORE is not None:
    command.extend(['--restore',str(RESTORE)])
if WEIGHTS_DIR is not None:
    command.extend(['--weights-dir',str(WEIGHTS_DIR)])
print('Training on all 21,717 V2 images including the official test images. No holdout.')
with (WORK/(RUN+'.log')).open('a',encoding='utf8') as log:
    with subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                          text=True,errors='replace',bufsize=1) as proc:
        for line in proc.stdout:
            print(line,end='',flush=True)
            log.write(line)
            log.flush()
        status=proc.wait()
        if status:
            raise subprocess.CalledProcessError(status,command)
"""

CHECK="""
import pandas as pd
folder=WORK/RUN
summary=json.loads((folder/'summary.json').read_bytes())
coverage=json.loads((folder/'coverage.json').read_bytes())
scores=folder/'seeds.csv'
df=pd.read_csv(scores)
kind='training_only_all_v2_including_official_test'
if not (summary['kind']==coverage['kind']==kind and summary['job']==JOB and summary['revision']==REV
        and summary['seeds']==df.seed.tolist()==SEEDS and df.job.eq(JOB).all() and df.kind.eq(kind).all()
        and coverage['images']==21717 and coverage['train_val']==18651 and coverage['held_out']==0
        and coverage['official_test_in_training']==3066 and coverage['augmented']==8644
        and df.images.eq(21717).all() and df.epochs.eq(12).all() and df.updates.eq(8148).all()
        and df.final_sha256.nunique()==3
        and hashlib.sha256(scores.read_bytes()).hexdigest()==summary['seeds_csv_sha256']):
    raise RuntimeError('Job, coverage or seed verification failed')
for row in df.itertuples():
    d=folder/f'seed{row.seed}'
    cfg=json.loads((d/'config.json').read_bytes())
    if not (cfg['job']==JOB and cfg['backbone']==BACKBONE and cfg['arm']==ARM and cfg['seed']==row.seed
            and cfg['commit']==REV and cfg['held_out_size']==cfg['validation_size']==0
            and hashlib.sha256((d/'checksums.json').read_bytes()).hexdigest()==row.checksums_sha256
            and (d/'final.pt').is_file()):
        raise RuntimeError('Seed output verification failed')
print('Training diagnostics only. These are in-sample scores.')
print(df[['seed','images','epochs','train_joint_accuracy','train_joint_macro_f1','train_macro_region_auroc']].to_string(index=False))
print('VERIFIED PHASE 14 COMPLETE',JOB.upper(),RUN,SEEDS)
print('Save the output archive as',RUN+'.zip','and the executed notebook as',RUN+'.ipynb')
"""

def notebook(job):
    model,arm,_=t.JOBS[job]
    run=t.stem(job)
    name=NAMES[t.BACKBONES.index(model)]
    method=METHODS[t.ARMS.index(arm)]
    intro=f"""# {job.upper()} • {name} with {method}

**Full MultiBoneX V2 training only.** This 22-class model sees all 21,717 images including 3,066 official test images. There is no validation or test set. Scores describe training fit only.

1. Attach the nithoukhan1/multibonex dataset with V2 metadata. Select one GPU and turn Internet on.
2. Choose Save Version → Save & Run All. Seeds 17, 41 and 73 run sequentially with fresh initialization. Other Phase 14 notebooks can run independently.
3. Keep both {run}.zip and {run}.ipynb after the final verification line.

Each fit uses 12 epochs, batch size 32, 224 × 224 inputs, AdamW and cosine decay. Use final.pt for the fixed-budget model. The optional best.pt tracks training loss only."""
    config=f"""JOB={job!r}
BACKBONE={model!r}
ARM={arm!r}
RUN={run!r}
SEEDS={list(t.SEEDS)}
REV={REV!r}
CODE_HASHES={json.dumps(HASHES,indent=4)}
ROOT_OVERRIDE=None  # Optional path to the V2 dataset folder containing train_val and test.
RESTORE=None  # Optional path to this job's unzipped saved folder from your own previous run.
WEIGHTS_DIR=None  # Optional directory with the pinned ImageNet file. Default downloads it."""
    locator=(BASE/'scripts/kaggle_v2.py').read_text(encoding='utf8').replace('phase 06','Phase 14')
    md,code=nb.v4.new_markdown_cell,nb.v4.new_code_cell
    cells=[md(intro),code(config),md('## Find V2 and verify the pinned GitHub code'),
           code(locator+'\n'+SETUP.strip()),md('## Train three independent models'),code(LAUNCH.strip()),
           md('## Check coverage and print training diagnostics'),code(CHECK.strip())]
    for i,cell in enumerate(cells):
        cell.id=f'{job}-{i}'
        if cell.cell_type=='code':
            compile(cell.source,f'{job}-cell{i}','exec')
    doc=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':dict(name='python3',display_name='Python 3',language='python')})
    nb.validate(doc)
    path=DEST/(run+'.ipynb')
    path.write_bytes((nb.writes(doc).rstrip()+'\n').encode())
    return path

def bundle(name,paths,root):
    target=DEST.parent/name
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as out:
        for p in paths:
            out.write(p,p.relative_to(root).as_posix())
    with zipfile.ZipFile(target) as z:
        assert len(z.namelist())==len(paths) and z.testzip() is None
        for p in paths:
            assert z.read(p.relative_to(root).as_posix())==p.read_bytes()
    print('Verified',target.name,len(paths),'files')

def main():
    for path,digest in HASHES.items():
        if hashlib.sha256((BASE/path).read_text(encoding='utf8').encode()).hexdigest()!=digest:
            raise RuntimeError('Restore the pinned source before rebuilding '+path)
    DEST.mkdir(parents=True,exist_ok=True)
    paths,records=[],[]
    for job,(model,arm,params) in t.JOBS.items():
        p=notebook(job)
        paths.append(p)
        for seed in t.SEEDS:
            records.append(dict(run_id=f'{job}_seed{seed}',job=job,seed=seed,backbone=model,arm=arm,
                parameters=params,images=21717,epochs=12,notebook=p.name,notebook_sha256=t.sha(p),
                revision=REV,archive_prefix=t.stem(job)+f'/seed{seed}'))
    assert len(paths)==15 and len({x['run_id'] for x in records})==45
    t.table(DEST/'runs.csv',records)
    progress=BASE/'artifacts/phase14/progress.csv'
    progress.parent.mkdir(parents=True,exist_ok=True)
    if not progress.exists():
        t.table(progress,[dict(run_id=x['run_id'],notebook=x['notebook'],status='Prepared',notes='') for x in records])
    bundle('Phase14_Kaggle_15.zip',paths,DEST)
    extra=[BASE/p for p in [*HASHES,'scripts/build_all14.py','scripts/test_all14.py',
                           'scripts/test_all14_launchers.py','notebooks/phase14/README.md']]
    bundle('Phase14_Complete.zip',paths+[DEST/'runs.csv']+extra,BASE)

if __name__=='__main__':
    main()
