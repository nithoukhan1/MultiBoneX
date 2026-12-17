"""Generate one three-seed ConvNeXt-Tiny uniform pooling control for Kaggle."""
import csv
import hashlib
import nbformat as nb
from build_phase12 import BASE, SETUP, REPORT, LAUNCH, HASHES as PREVIOUS, pinned_source
from phase12 import FINAL_JOBS, SEEDS, spec, stem

JOB = '13a'
DEST = BASE/'notebooks/phase13'
REV = '2cbca714fa4aec1a2d34154c44d8a0c43634060b'
HASHES = {
    **PREVIOUS,
    'scripts/train_pilot.py': 'f57f8560740d5695c16c709f7dd2607003a47f9e52182bf71d3ff280ce88a53a',
    'scripts/cross_backbone.py': '928f760ef62dcc1cb9a408b036c94da5deff0c94a39bd848499dc2196d923048',
    'scripts/phase12.py': '83eeaba2123c72739633f20468a603ed23ff8588878da1d84ee37e897ac7c5b8',
}
RUN = stem(JOB)
PATH = DEST/(RUN+'.ipynb')
REFERENCE = BASE/'results/phase12/runs.csv'
# Digest of the UTF-8 table normalized to LF on both Windows and Kaggle.
REFERENCE_HASH = 'f4c91102fcb712e7dac4840f07196e5884d65fd38d3b217dcb2d6ad6de3b4243'
COMPARE = """
# These are the audited 12B validation metrics, matched by training seed.
# The reference is only used after training and checkpoint selection have finished.
ref = pd.DataFrame(REFERENCE_12B).set_index('seed')
current = rows.set_index('seed').loc[ref.index,ref.columns]
comparison = []
for seed in SEEDS:
    for metric in ref.columns:
        learned, uniform = ref.loc[seed,metric], current.loc[seed,metric]
        scale = 1 if metric=='brier' else 100
        comparison.append(dict(seed=seed, metric=metric, attention_12b=learned, uniform_13a=uniform,
                               delta=(learned-uniform)*scale, unit='Brier' if metric=='brier' else 'percentage points'))
table = pd.DataFrame(comparison)
table.to_csv(group/'12b_minus_13a.csv',index=False)
print('Mean validation scores and differences by matched seed. Lower Brier is better.')
display(table.groupby(['metric','unit'],sort=False)[['attention_12b','uniform_13a','delta']].mean().round(5))
print('12B minus 13A for each seed')
display(table.pivot(index='seed',columns='metric',values='delta').round(5))
print('VERIFIED PHASE 13A COMPLETE', RUN, list(SEEDS))
"""


def source(name):
    return pinned_source(name,REV,HASHES)


def reference():
    data=REFERENCE.read_text(encoding='utf8')
    assert hashlib.sha256(data.encode()).hexdigest()==REFERENCE_HASH
    result=[]
    for r in csv.DictReader(data.splitlines()):
        if r['id'].startswith('12b_seed'):
            assert r['backbone']=='convnext_tiny' and r['method']=='independent_7'
            result.append(dict(seed=int(r['seed']),macro_region_auroc=float(r['auc']),
                               joint_macro_f1=float(r['f1']),joint_accuracy=float(r['accuracy']),
                               brier=float(r['brier'])))
    assert [r['seed'] for r in result]==list(SEEDS)
    return result


def build():
    assert len(REV)==40
    for name in HASHES:
        source(name)
    net,arm=FINAL_JOBS[JOB]
    intro=f"""# Phase 13A · ConvNeXt-Tiny with uniform spatial pooling

How much does learned attention add to Phase 12B? Train an independent control with equal weights on the 49 final feature locations. Keep the same projection, eleven anatomical embeddings, anatomical classifier and conditional status classifier.

1. Attach **nithoukhan1/multibonex**, the same V2 release as 12B. Use a private notebook with internet and a GPU. No earlier model files are needed.
2. Use **Save Version → Save & Run All** once. Each seed starts from ImageNet weights in its own process.
3. After **VERIFIED PHASE 13A COMPLETE**, save the full output ZIP and executed notebook as **{RUN}.zip** and **{RUN}.ipynb**.

The 7,306 training and 1,826 validation images follow the original split. The 3,066 official test images stay closed. Each fit uses 224 × 224 images, batch 32, AdamW with a cosine schedule, 35 epochs maximum and patience 7. Mean within-region status AUROC selects each checkpoint."""
    cfg=(f"JOB = {JOB!r}\nBACKBONE = {net!r}\nARM = {arm!r}\nSEEDS = {SEEDS!r}\n"
         f"RUN = {RUN!r}\nREV = {REV!r}\nROOT_OVERRIDE = None\nCODE_HASHES = {HASHES!r}")
    locator=(BASE/'scripts/kaggle_v2.py').read_text(encoding='utf8').replace('phase 06','phase 12B')
    setup=SETUP.replace("runner['JOBS']","runner['FINAL_JOBS']")
    launch=LAUNCH.replace('PHASE 12 GROUP','PHASE 13 GROUP')
    report=REPORT.strip()+'\nREFERENCE_12B = '+repr(reference())+'\n'+COMPARE.strip()
    md,code=nb.v4.new_markdown_cell,nb.v4.new_code_cell
    notebook=nb.v4.new_notebook(cells=[
        md(intro),code(cfg),code(locator.rstrip()+'\n'+setup),
        md('## Train and verify seeds 17, 41 and 73\n\nA failed check stops the sequence. In the same workspace, a rerun verifies completed seeds before continuing.'),
        code(launch.strip()),
        md('## Compare learned and uniform pooling\n\nScores are fractions. Differences are 12B minus 13A, in percentage points except for raw Brier differences. Positive AUROC, F1 or accuracy differences favor 12B. A positive Brier difference favors 13A.'),
        code(report)],metadata={'kernelspec':dict(display_name='Python 3',language='python',name='python3')})
    for i,c in enumerate(notebook.cells):
        c.id=f'{JOB}-{i}'
        if c.cell_type=='code':
            compile(c.source,RUN,'exec')
    nb.validate(notebook)
    DEST.mkdir(parents=True,exist_ok=True)
    nb.write(notebook,PATH)
    sha=hashlib.sha256(PATH.read_text(encoding='utf8').encode()).hexdigest()
    rows=[dict(id=f'{JOB}_seed{s}',phase='13',backbone=net,method=arm,seed=s,parameters=spec(JOB)[0],
               stem=RUN,notebook=PATH.relative_to(BASE).as_posix(),archive_prefix=f'{RUN}/seed{s}',
               revision=REV,source_sha256=sha) for s in SEEDS]
    if (DEST/'runs.csv').exists():
        with (DEST/'runs.csv').open(encoding='utf8',newline='') as stream:
            rows.extend(r for r in csv.DictReader(stream) if not r['id'].startswith(JOB+'_'))
    with (DEST/'runs.csv').open('w',encoding='utf8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(PATH.name,sha)


if __name__=='__main__':
    build()
