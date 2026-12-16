"""Build all 68 independent Kaggle development jobs and their immutable run list."""
import csv
import hashlib
from pathlib import Path
import nbformat as nb
from build_group_a import BASE, JOBS, REV, PARAMS, HASHES, TITLES, DETAILS

REV11='1a059eca03dd8518ec8c49e37375c9d513cfbd95'
HASHES11={**HASHES,
    'scripts/train_pilot.py':'21972f0f4ab25d8e856d2c979a26eb891dacdf98d9ab4576611e0eea68b32aaa',
    'scripts/cross_backbone.py':'e75c6e75078245610909ebaa262b8a2c4a65f0e6ab093a44464125298f6531e8'}
FIRST={17:'ca562bb9a7c9e1febcc6085fd2df685cd4358ff0abff81d1b353ebcaeac8a08b',
       41:'f5f21ba30e08337aa4e83159fd6ff4458260918668bc76d426d440b6be86286c',
       73:'a76114f66a481062287003ddd9bb469bc47c8ec9a638d5cff222bfc2bab873a3'}
NAMES={'densenet121':'DenseNet-121','resnet50':'ResNet-50','convnext_tiny':'ConvNeXt-Tiny','swin_t':'Swin Transformer Tiny'}
ARMS=('wide','independent','flat22','se22','cbam22')
COUNTS={
    'densenet121':(7208940,7208940,6976406,7108566,7107576),
    'resnet50':(23774380,23774380,23553110,24079574,24077496),
    'convnext_tiny':(27990476,27990476,27837046,27911590,27910872),
    'swin_t':(27689702,27689702,27536272,27610816,27610098)}
METHODS={**TITLES,'wide':'Wide shared spatial attention','independent':'Independent regional attention',
         'cbam22':'22 classes with channel and spatial attention (CBAM)'}
SPLIT='7bea5dfc28d475c1d085c530a9a117f4e6e7edfb0bb927c90fd544cf5e267fc8'

def jobs():
    for i,seed in enumerate((41,73)):
        for j,(_,arm,_) in enumerate(JOBS):
            label='10'+'abcdefgh'[4*i+j]
            yield label,'efficientnet_b3',arm,seed,PARAMS[arm]
    for letter,name in zip('abcd',NAMES):
        for i,seed in enumerate(FIRST):
            for j,arm in enumerate(ARMS):
                yield f'11{letter}{5*i+j+1:02d}',name,arm,seed,COUNTS[name][j]

def make(template,label,net,arm,seed,params):
    phase=label[:2]
    cross=phase=='11'
    family=NAMES[net] if cross else 'EfficientNet-B3'
    variant=net+'_' if cross else ''
    stem=f'{label}_{variant}{arm}_seed{seed}'
    folder=BASE/'notebooks'/('phase'+phase)
    if cross: folder=folder/net
    prefix=f'{net}-{arm}-seed{seed}' if cross else f'{arm}-seed{seed}'
    revision=REV11 if cross else REV
    hashes=HASHES11 if cross else HASHES
    doc=nb.from_dict(template)
    detail=('This is a matched 22-class comparison. Keep the same training and validation partition for every method.'
            if cross else DETAILS[arm])
    doc.cells[0].source=f"""# {label} | {family} · {METHODS[arm]}

{detail}

Training seed {seed}. Use one fresh private Kaggle notebook with nithoukhan1/multibonex from Phase 09, one GPU and internet enabled. Use Save Version and Run All. No earlier checkpoints or external datasets are required.

The trainer uses 7,306 training images and 1,826 validation images. Official test images stay closed. Save the private executed notebook and complete ZIP with the stem **{stem}**."""
    doc.cells[1].source=(f"ARM = {arm!r}\nBACKBONE = {net!r}\nSEED = {seed}\nREV = {revision!r}\n"
                         f"RUN = {prefix!r}\nMANIFEST = None\nRESUME = None\nROOT_OVERRIDE = None\nCODE_HASHES = {hashes!r}")
    setup=doc.cells[2].source.replace("DEST=WORK/(ARM+'-seed17')","DEST=WORK/RUN").replace("phase 08","phase 09")
    doc.cells[2].source=setup+"\nprint('Backbone',BACKBONE,'seed',SEED,'output',RUN)"
    command=doc.cells[3].source.replace("ARM+'-seed17.log'","RUN+'.log'").replace("'--seed','17'","'--seed',str(SEED)")
    if cross:
        command=command.replace('if MANIFEST:',"command+=['--backbone',BACKBONE]\nif MANIFEST:")
    doc.cells[3].source=command
    losses=("{'anatomy','status','rank_unweighted'}" if arm in ('wide','independent','uniform') else
            "{'binary_cross_entropy_2logits'}" if arm=='binary' else "{'joint_cross_entropy'}")
    checks=doc.cells[4].source.replace("cfg['seed']==17","cfg['seed']==SEED").replace(
        '10730046',str(params)).replace("{'joint_cross_entropy'}",losses).replace(FIRST[17],FIRST[seed])
    checks=checks.replace("print('VERIFIED PILOT RUN'", """assert cfg.get('backbone','efficientnet_b3')==BACKBONE
assert summary['best_epoch']==max(logs,key=lambda e:e['macro_region_auroc'])['epoch']
assert cfg['lr']==cfg['weight_decay']==0.0001
print('VERIFIED PILOT RUN'""")
    doc.cells[4].source=checks
    for i,cell in enumerate(doc.cells):
        cell.id=f'{label}-{arm}-{i}'
        if cell.cell_type=='code':
            assert not cell.outputs and cell.execution_count is None
            compile(cell.source,stem,'exec')
    assert 'DEST=WORK/RUN' in setup and "RUN+'.log'" in command
    assert "'--seed',str(SEED)" in command and ('--backbone' in command)==cross
    assert str(params) in checks and FIRST[seed] in checks and losses in checks and '==SEED' in checks
    assert SPLIT in checks and 'VERIFIED PILOT RUN' in checks
    nb.validate(doc)
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/(stem+'.ipynb')
    nb.write(doc,path)
    return dict(id=label,phase=phase,backbone=net,method=arm,seed=seed,parameters=params,stem=stem,
                notebook=path.relative_to(BASE).as_posix(),archive_prefix=prefix,revision=revision,
                source_sha256=hashlib.sha256(path.read_text(encoding='utf8').encode()).hexdigest())

def build():
    import copy
    template=nb.read(BASE/'notebooks/09a_flat22_seed17.ipynb',as_version=4)
    rows=[make(copy.deepcopy(template),*job) for job in jobs()]
    for field in ('id','stem','notebook','archive_prefix'):
        assert len(set(r[field] for r in rows))==68
    for phase in ['10','11']:
        batch=[r for r in rows if r['phase']==phase]
        with (BASE/'notebooks'/('phase'+phase)/'runs.csv').open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(batch)
        print('Phase',phase,len(batch),'notebooks',sum(r['parameters']*16 for r in batch)/1e9,'GB raw checkpoints, approximate')

if __name__=='__main__':build()
