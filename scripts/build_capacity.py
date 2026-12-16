"""Build parameter-matched Kaggle experiments from the verified 05c launcher."""
from pathlib import Path
from hashlib import sha256
import nbformat as nb
BASE=Path(__file__).resolve().parents[1]
REV='2c7e7fa787e5ed41b74e7954d9ac00492d2923df'
JOBS=[('06a','shared',17),('06b','shared',41),('06c','independent',73),('06d','shared',73)]

def build():
    hashes={f'scripts/{f}.py':sha256((BASE/'scripts'/f'{f}.py').read_text(encoding='utf8').encode()).hexdigest()
            for f in ('release_checks','v2_split','train_baseline','train_pilot')}
    # Keep phase 06 pinned to its original trainer when newer arms are added.
    hashes['scripts/train_pilot.py']='894479b97221d0e346365778bd4db982205b2341ff3262dd3e824367444c2793'
    for label,arm,seed in JOBS:
        doc=nb.read(BASE/'notebooks/05c_independent_seed41.ipynb',as_version=4)
        name=f'{label}_{arm}_seed{seed}'
        title='11 scorers with one shared mean attention map' if arm=='shared' else '11 region-specific attention maps'
        doc.cells[0].source=f"""# {label} | {title}

MultiBoneX V2 validation experiment, training seed {seed}. Use the same dataset version as 05c, one GPU, internet enabled, and a fresh private Kaggle session. Save Version and Run All. No BoneFract input or earlier checkpoint is needed. Keep the executed notebook and the entire output ZIP under the name {name}.

Each model uses 10,843,284 parameters. Both variants retain the regional embedding at classification. The shared arm averages the eleven normalized maps for every candidate during training and evaluation. All runs use float32, batch 32, up to 35 epochs and patience seven. Leave MANIFEST and RESUME unset for fresh runs. The official test set stays closed."""
        doc.cells[1].source=f"ARM = {arm!r}\nREV = {REV!r}\nMANIFEST = None\nRESUME = None\nCODE_HASHES = {hashes!r}"
        for i,c in enumerate(doc.cells):
            c.id=f'{label}-{arm}-{i}'
            if c.cell_type=='code':
                c.source=(c.source.replace('-seed41',f'-seed{seed}').replace("'--seed','41'",f"'--seed','{seed}'")
                          .replace("cfg['seed']==41",f"cfg['seed']=={seed}"))
                if i==4:
                    c.source=c.source.replace("assert cfg['precision']", "assert cfg['parameters']==10843284 and cfg['epochs']==35 and cfg['patience']==7\nassert cfg['precision']")
                compile(c.source,name,'exec')
        assert f"'--seed','{seed}'" in doc.cells[3].source and f"cfg['seed']=={seed}" in doc.cells[4].source
        assert f"'-seed{seed}'" in doc.cells[2].source and f"'-seed{seed}.log'" in doc.cells[3].source
        assert "10843284" in doc.cells[4].source
        nb.validate(doc)
        nb.write(doc,BASE/'notebooks'/(name+'.ipynb'))
        print(name)
if __name__=='__main__':build()
