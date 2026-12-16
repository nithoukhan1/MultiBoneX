"""Build the three wide shared scorer control notebooks from the verified CBAM launchers."""
from hashlib import sha256
from pathlib import Path
import nbformat as nb
BASE=Path(__file__).resolve().parents[1]
REV='795ee459f2b64f106cf9190cadbbd420ae493bf3'
JOBS=[('08a',17),('08b',41),('08c',73)]

def build():
    hashes={f'scripts/{f}.py':sha256((BASE/'scripts'/f'{f}.py').read_text(encoding='utf8').encode()).hexdigest()
            for f in ('release_checks','v2_split','train_baseline','train_pilot')}
    hashes['scripts/train_pilot.py']='0d88b8c30245b26dad7330e33a572f01930dc5d1065d555294fc7904498095a6'
    for label,seed in JOBS:
        name=f'{label}_wide_seed{seed}'
        doc=nb.read(BASE/f'notebooks/07{label[-1]}_cbam22_seed{seed}.ipynb',as_version=4)
        doc.cells[0].source=f"""# {label} | One wide shared spatial scorer

Training seed {seed}. This development control combines 11 blocks of 64 hidden units into one spatial score before normalization. All candidate regions receive the same map. Initialization, parameter count, split, training and checkpoint selection match independent attention.

Attach nithoukhan1/multibonex as in phase 07. Keep ROOT_OVERRIDE, MANIFEST and RESUME unset for a fresh run unless the setup reports multiple valid roots. Use one GPU, internet enabled, a private notebook and Save Version with Run All. Save the private ZIP and executed notebook as {name}. No previous checkpoint or external input is needed. The official test set remains closed."""
        doc.cells[1].source=f"ARM = 'wide'\nREV = {REV!r}\nMANIFEST = None\nRESUME = None\nROOT_OVERRIDE = None\nCODE_HASHES = {hashes!r}"
        doc.cells[4].source=doc.cells[4].source.replace("11025056","10843284").replace(
                "'joint_cross_entropy' in ep['component_losses']", "set(ep['component_losses'])=={'anatomy','status','rank_unweighted'}")
        for i,c in enumerate(doc.cells):
            c.id=f'{label}-wide-{i}'
            if c.cell_type=='code':
                assert not c.outputs
                compile(c.source,name,'exec')
        assert 'ROOT=find_v2(' in doc.cells[2].source and f"'-seed{seed}'" in doc.cells[2].source
        assert f"'--seed','{seed}'" in doc.cells[3].source and f"cfg['seed']=={seed}" in doc.cells[4].source
        assert '10843284' in doc.cells[4].source and 'rank_unweighted' in doc.cells[4].source
        nb.validate(doc)
        nb.write(doc,BASE/'notebooks'/(name+'.ipynb'))
        print(name)
if __name__=='__main__':build()
