"""Re-run the earlier CBAM 22-class network under the paired float32 pilot protocol."""
from hashlib import sha256
from pathlib import Path
import nbformat as nb
BASE=Path(__file__).resolve().parents[1]
REV='94b806a133c855c65a1f6a3564d5c28a1c781015'
JOBS=[('07a',17),('07b',41),('07c',73)]

def build():
    resolver=(BASE/'scripts/kaggle_v2.py').read_text(encoding='utf8').rstrip()
    hashes={f'scripts/{f}.py':sha256((BASE/'scripts'/f'{f}.py').read_text(encoding='utf8').encode()).hexdigest()
            for f in ('release_checks','v2_split','train_baseline','train_pilot')}
    # Keep the phase 07 training commit reproducible as subsequent arms are added.
    hashes['scripts/train_pilot.py']='49ff0b48c9177801e5123da1a70df5d7e0cf29fd78065e0cbfe252cc086e6c4d'
    for label,seed in JOBS:
        name=f'{label}_cbam22_seed{seed}'
        doc=nb.read(BASE/'notebooks/06a_shared_seed17.ipynb',as_version=4)
        doc.cells[0].source=f"""# {label} | EfficientNet-B3 with CBAM and a 22-class head

Training seed {seed}. Match the split, batch plan, full precision and stopping rule of the independent attention runs. This uses the same 22-way model as 03a with cross-entropy. The architecture and parameter count differ from the regional model.

Attach the same MultiBoneX version as phase 06. Use one GPU, internet enabled and a fresh private Kaggle session. Leave MANIFEST and RESUME unset for a new run. Save Version and Run All. Keep the complete private ZIP and executed notebook under the name {name}. No earlier checkpoint or BoneFract input is needed. The official test set stays closed."""
        doc.cells[0].source+="\n\nInput discovery runs before cloning. Attach nithoukhan1/multibonex using Add Input. Leave ROOT_OVERRIDE unset unless multiple V2 copies are listed. The trainer verifies the original split and development image hashes."
        doc.cells[1].source=f"ARM = 'cbam22'\nREV = {REV!r}\nMANIFEST = None\nRESUME = None\nROOT_OVERRIDE = None\nCODE_HASHES = {hashes!r}"
        setup=doc.cells[2].source
        doc.cells[2].source=(setup[:setup.index("ROOT=Path(")] + resolver +
            "\n\nROOT=find_v2(manifest=MANIFEST, root=globals().get('ROOT_OVERRIDE'))\n" + setup[setup.index("WORK=Path("):])
        for i,c in enumerate(doc.cells):
            c.id=f'{label}-cbam22-{i}'
            if c.cell_type=='code':
                c.source=(c.source.replace('-seed17',f'-seed{seed}').replace("'--seed','17'",f"'--seed','{seed}'")
                          .replace("cfg['seed']==17",f"cfg['seed']=={seed}").replace('10843284','11025056'))
                if i==4:
                    c.source=c.source.replace("print('Epoch one batch schedule'", """assert all('joint_cross_entropy' in ep['component_losses'] for ep in logs)
assert summary['epochs_run']==min(35,summary['best_epoch']+7)
print('Epoch one batch schedule'""")
                compile(c.source,name,'exec')
        assert f"'--seed','{seed}'" in doc.cells[3].source and f"cfg['seed']=={seed}" in doc.cells[4].source
        assert f"'-seed{seed}'" in doc.cells[2].source and f"'-seed{seed}.log'" in doc.cells[3].source
        assert '11025056' in doc.cells[4].source and 'joint_cross_entropy' in doc.cells[4].source
        nb.validate(doc)
        nb.write(doc,BASE/'notebooks'/(name+'.ipynb'))
        if seed==41:
            (BASE/'notebooks/07b_setup_cell.txt').write_text(doc.cells[2].source,encoding='utf8')
        print(name)
if __name__=='__main__':build()
