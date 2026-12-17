"""Package the original 13A notebook and build matched 13B–E Kaggle launchers."""
import csv
import hashlib
import zipfile
import nbformat as nb
import build_phase13a as prior
from build_phase12 import BASE, REPORT, pinned_source
from phase12 import RESIDUAL_JOBS, SEEDS, spec, stem

DEST = prior.DEST
PACKAGE = DEST.parent/'Phase13_Kaggle.zip'
REV = 'ee9d97115d6e3a62dcb1ae0d58a400586a1b7d63'
HASHES = {
    **prior.HASHES,
    'scripts/train_pilot.py':'dc8868bcd0bb3c9023dd65241fe821c3112f373bf65629f9ff781b814694fb43',
    'scripts/phase12.py':'8ca85c4aea35c7443c6c146fe3d86efe3098adf6242d2e30e67e1d45368866c8',
    'scripts/residual13.py':'836110307a600ba0f879daa57a7fc65ff02d54b29ae945103435d0e7809a097a',
}
TITLES = {
    '13b': ('Residual anatomical attention',
            'Train both the uniform baseline and its attention correction without pairwise ranking. Compare with 13A and 12B.'),
    '13c': ('Residual anatomical attention with ordinary ranking',
            'Encourage each positive score to exceed its paired negative score by 0.1 logits. Compare with 13B.'),
    '13d': ('Residual anatomical attention with uniform-reference ranking',
            'Encourage attention to increase the positive–negative gap by 0.1 logits over equal pooling on the same features. Compare with 13C.'),
    '13e': ('Residual anatomical attention with uniform and exchanged references',
            'Ask the original maps to beat the larger of the uniform and exchanged-map gaps by 0.1 logits. Compare with 13D. The history records how often exchange sets a higher target.'),
}


def source(name):
    return pinned_source(name,REV,HASHES)


def digest(path):
    return hashlib.sha256(path.read_text(encoding='utf8').encode()).hexdigest()


def build():
    for name in HASHES:
        source(name)
    if not prior.PATH.exists():
        prior.build()
    with (DEST/'runs.csv').open(encoding='utf8') as stream:
        rows=[r for r in csv.DictReader(stream) if r['id'].startswith('13a_')]
    assert [int(r['seed']) for r in rows]==list(SEEDS)
    assert all(r['source_sha256']==digest(prior.PATH) and r['revision']==prior.REV for r in rows)
    paths=[prior.PATH]
    for job,(net,arm) in RESIDUAL_JOBS.items():
        name=stem(job)
        path=DEST/(name+'.ipynb')
        paths.append(path)
        title,detail=TITLES[job]
        label=job.upper()
        doc=nb.read(prior.PATH,as_version=4)
        doc.cells[0].source=f"""# Phase {label} · {title}

{detail}

ConvNeXt-Tiny projects 49 locations to 128 features each. Each region has a baseline status score and a bounded correction from the difference between learned and uniform pooling. Only training uses the known region for status supervision. Prediction uses one image.

1. Attach **nithoukhan1/multibonex** with the same V2 input as 12B. Enable GPU and internet. No previous model files are needed.
2. Choose **Save Version → Save & Run All** once in a private notebook. This runs three independent fits in sequence.
3. After **VERIFIED PHASE {label} COMPLETE**, save the output ZIP and executed notebook as **{name}.zip** and **{name}.ipynb**.

The split has 7,306 training and 1,826 validation images. The official test stays closed. Each fit uses ImageNet initialization, 224 × 224 inputs, batch 32, AdamW with cosine scheduling, up to 35 epochs and patience 7. Mean within-region status AUROC selects the best checkpoint."""
        doc.cells[1].source=(f"JOB = {job!r}\nBACKBONE = {net!r}\nARM = {arm!r}\nSEEDS = {SEEDS!r}\n"
                             f"RUN = {name!r}\nREV = {REV!r}\nROOT_OVERRIDE = None\nCODE_HASHES = {HASHES!r}")
        doc.cells[5].source=f"""## Compare with the original independent attention model

Differences below are **12B minus {label}**. A negative difference favors {label} for AUROC, macro F1 and accuracy (percentage points). A positive difference favors {label} for Brier score (raw units). Compare the other Phase 13 controls separately after all three seeds have finished."""
        comparison=prior.COMPARE.replace('uniform','candidate').replace('13a',job).replace('13A',label)
        doc.cells[6].source=REPORT.strip()+'\nREFERENCE_12B = '+repr(prior.reference())+'\n'+comparison.strip()
        for i,c in enumerate(doc.cells):
            c.id=f'{job}-{i}'
            if c.cell_type=='code':
                compile(c.source,name,'exec')
        nb.validate(doc)
        nb.write(doc,path)
        sha=digest(path)
        rows.extend(dict(id=f'{job}_seed{s}',phase='13',backbone=net,method=arm,seed=s,parameters=spec(job)[0],
                         stem=name,notebook=path.relative_to(BASE).as_posix(),archive_prefix=f'{name}/seed{s}',
                         revision=REV,source_sha256=sha) for s in SEEDS)
        print(path.name,sha)
    with (DEST/'runs.csv').open('w',encoding='utf8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    with zipfile.ZipFile(PACKAGE,'w',zipfile.ZIP_DEFLATED) as bundle:
        for path in paths:
            bundle.write(path,path.name)
    print(PACKAGE.name,len(paths),'notebooks',len(rows),'independent fits')


if __name__=='__main__':
    build()
