"""Create four three-seed Kaggle notebooks from the pinned Phase 12 trainer."""
import csv
import hashlib
from pathlib import Path
import nbformat as nb
from phase12 import JOBS, SEEDS, SPECS, stem

BASE = Path(__file__).resolve().parents[1]
DEST = BASE/'notebooks/phase12'
REV = 'af837427c4ffd1988f6a55d85065c535c574ce41'
HASHES = {
    'scripts/train_baseline.py': 'b128f8f9b34eab2947219a86db16af3ba259c0acfb173e9e2b7ad07d67f07ac9',
    'scripts/release_checks.py': '7ff1db982bbfff95c2482195beb19980ce834c7e25bbf58ad5ea095ef8a67190',
    'scripts/v2_split.py': '3dc2f5b0eef83e2c2f4ce58841f4efc9ec1ba145fdd8047ccae2e2194544bab8',
    'scripts/train_pilot.py': 'ac9a1bc6f80199b5b4e635a724270944d4802529fc28f5ce562e0a8cec45223e',
    'scripts/cross_backbone.py': '5036e972d7d5db5d54b465ecc6593c4042cd2fc4eb27ac17641cb53ff2de3fc8',
    'scripts/phase12.py': 'bd0cdb55b32e6ae99d77c221ba05fd3e2f79350cbc694cfee3934aa90622e2dc',
}
NETWORK = {'convnext_tiny':'ConvNeXt-Tiny', 'efficientnet_b3':'EfficientNet-B3'}
METHOD = {'wide':'Wide shared attention', 'independent':'Independent regional attention'}

SETUP = """
import json, os, runpy, subprocess, tempfile
import torch

if not torch.cuda.is_available():
    raise RuntimeError('Enable a GPU before starting this notebook.')
ROOT = find_v2(root=ROOT_OVERRIDE)
WORK = Path('/kaggle/working')
CODE = Path(tempfile.mkdtemp(prefix='mbx12-'))/'repo'
try:
    subprocess.run(['git','clone','--no-checkout','--single-branch','--branch','study/v2-baselines',
                    'https://github.com/nithoukhan1/MultiBoneX.git',str(CODE)], check=True, timeout=120,
                   env=dict(os.environ,GIT_TERMINAL_PROMPT='0'))
    subprocess.run(['git','checkout','--detach',REV],cwd=CODE,check=True,timeout=30)
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=CODE,text=True).strip()!=REV:
        raise RuntimeError('Wrong checkout')
except (subprocess.SubprocessError,FileNotFoundError):
    import urllib.request
    print('Clone unavailable. Downloading the same pinned source files.')
    CODE=Path(tempfile.mkdtemp(prefix='mbx12-source-'))
    (CODE/'scripts').mkdir()
    for filename in CODE_HASHES:
        url=f'https://raw.githubusercontent.com/nithoukhan1/MultiBoneX/{REV}/{filename}'
        with urllib.request.urlopen(url,timeout=60) as response:
            (CODE/filename).write_bytes(response.read())
for filename,digest in CODE_HASHES.items():
    if hashlib.sha256((CODE/filename).read_bytes()).hexdigest()!=digest:
        raise RuntimeError('Unexpected code digest for '+filename)

runner = runpy.run_path(str(CODE/'scripts/phase12.py'))
if runner['JOBS'][JOB] != (BACKBONE, ARM) or runner['SEEDS'] != SEEDS or runner['stem'](JOB) != RUN:
    raise RuntimeError('Inconsistent job settings.')
print('Verified',REV,'on',torch.cuda.get_device_name(0))
print(RUN, 'seeds',SEEDS,'output',WORK/RUN)
"""

LAUNCH = """
summary = runner['run_all'](JOB, REV, ROOT, WORK)
if summary['seeds'] != list(SEEDS) or summary['revision'] != REV or summary['job'] != JOB:
    raise RuntimeError('Incomplete results. Check the seed logs.')
print('VERIFIED PHASE 12 GROUP', JOB.upper(), summary['seeds'])
"""

REPORT = """
import pandas as pd
from IPython.display import display
group = WORK/RUN
if runner['digest'](group/'seeds.csv') != summary['seeds_csv_sha256']:
    raise RuntimeError('Unexpected seed summary digest')
rows = pd.read_csv(group/'seeds.csv')
if rows.seed.tolist() != list(SEEDS):
    raise RuntimeError('Missing or unexpected seed')
display(rows[['seed','best_epoch','epochs','macro_region_auroc','joint_macro_f1',
              'joint_accuracy','anatomy_accuracy','overall_auroc','brier','seconds','peak_mib']])
print('Validation means and sample standard deviations across three independent fits')
display(pd.DataFrame(summary['metrics']).T)
print('Save the complete Kaggle output ZIP and executed notebook as',RUN+'.zip','and',RUN+'.ipynb')
"""

def pinned_source(name,revision=REV,hashes=HASHES):
    """Resolve historical launcher dependencies after later trainers change."""
    expected=hashes[name]
    for path in (BASE/name, BASE/'artifacts'/'pinned'/revision/name):
        if path.is_file():
            data=path.read_text(encoding='utf8').encode()
            if hashlib.sha256(data).hexdigest()==expected:
                return data
    from urllib.request import urlopen
    url=f'https://raw.githubusercontent.com/nithoukhan1/MultiBoneX/{revision}/{name}'
    with urlopen(url,timeout=60) as stream:
        data=stream.read()
    if hashlib.sha256(data).hexdigest()!=expected:
        raise RuntimeError('Unexpected source digest for '+name+' at '+revision)
    return data


def build():
    assert len(REV)==40
    for name in HASHES:
        pinned_source(name)
    locator = (BASE/'scripts/kaggle_v2.py').read_text(encoding='utf8').replace('phase 06','phase 11')
    DEST.mkdir(parents=True,exist_ok=True)
    rows = []
    for job,(net,arm) in JOBS.items():
        run = stem(job)
        desc = ('One spatial distribution is shared across all eleven region candidates.' if arm=='wide'
                else 'Each of the eleven region candidates learns its own spatial distribution.')
        intro = f"""# {job.upper()} · {NETWORK[net]} · {METHOD[arm]}

The status classifier uses the final 7 × 7 feature grid. {desc}

1. Import privately in Kaggle. Attach **nithoukhan1/multibonex** from Phase 11. Select one GPU and enable internet.
2. Use **Save Version → Save & Run All**. Seeds **17 → 41 → 73** run sequentially. Each starts from ImageNet weights in a new process. No previous outputs are needed.
3. Wait for **VERIFIED PHASE 12 GROUP {job.upper()}**. Save the executed notebook and the complete output ZIP under **{run}**.

Each fit uses 7,306 training and 1,826 validation images, a batch of 32, a maximum of 35 epochs and patience of 7. The official test remains closed."""
        config = (f"JOB = {job!r}\nBACKBONE = {net!r}\nARM = {arm!r}\nSEEDS = {SEEDS!r}\n"
                  f"RUN = {run!r}\nREV = {REV!r}\nROOT_OVERRIDE = None\nCODE_HASHES = {HASHES!r}")
        md,code = nb.v4.new_markdown_cell,nb.v4.new_code_cell
        notebook = nb.v4.new_notebook(cells=[
            md(intro),code(config),code(locator.rstrip()+'\n'+SETUP),
            md('## Train and verify three independent models\n\nEach seed has separate checkpoints, predictions and logs. A failed verification stops the sequence.'),
            code(LAUNCH.strip()),md('## Review the three validation results'),code(REPORT.strip())],
            metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
        for i,cell in enumerate(notebook.cells):
            cell.id = f'{job}-{i}'
            if cell.cell_type=='code':
                compile(cell.source,run,'exec')
        nb.validate(notebook)
        path = DEST/(run+'.ipynb')
        nb.write(notebook,path)
        sha = hashlib.sha256(path.read_text(encoding='utf8').encode()).hexdigest()
        for seed in SEEDS:
            rows.append(dict(id=f'{job}_seed{seed}',phase='12',backbone=net,method=arm,seed=seed,
                             parameters=SPECS[net][0],stem=run,notebook=path.relative_to(BASE).as_posix(),
                             archive_prefix=f'{run}/seed{seed}',revision=REV,source_sha256=sha))
    assert len({r['archive_prefix'] for r in rows}) == 12
    with (DEST/'runs.csv').open('w', encoding='utf8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print('Prepared',len(JOBS),'notebooks and',len(rows),'training runs')


if __name__ == '__main__':
    build()
