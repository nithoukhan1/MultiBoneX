"""Change only training seed and run name. Keep cohort split and training procedure unchanged."""
import nbformat as nb
from pathlib import Path
from hashlib import sha256
BASE=Path(__file__).resolve().parents[1]
def build():
    for suffix in ['a_late','b_early','e_independent']:
        doc=nb.read(BASE/'notebooks'/('04'+suffix+'.ipynb'),as_version=4)
        env={}
        for c in doc.cells:
            c.source=(c.source.replace('seed 17.', 'seed 41.').replace('-seed17','-seed41')
                      .replace("'--seed','17'","'--seed','41'").replace("cfg['seed']==17","cfg['seed']==41"))
            if c.cell_type=='code': compile(c.source,suffix,'exec')
        exec(doc.cells[1].source,env)
        assert env['ARM']==suffix.split('_')[1]
        assert env['REV']=='4f0def350310983712d33b7bb831a90a20bbb54b'
        for name,h in env['CODE_HASHES'].items():
            if name=='scripts/train_pilot.py':
                # Pinned at 4f0def3, before the shared-map training arm.
                assert h=='f4becb8664ba21d9380194f1501b8568f67b2bba287b095b2b35d60fe0992a93'
            else:
                assert sha256((BASE/name).read_text(encoding='utf8').encode()).hexdigest()==h
        assert "'--seed','41'" in doc.cells[3].source and "'--epochs','35'" in doc.cells[3].source
        assert "cfg['seed']==41" in doc.cells[4].source
        nb.validate(doc)
        target='c_independent' if suffix=='e_independent' else suffix
        nb.write(doc,BASE/'notebooks'/('05'+target+'_seed41.ipynb'))
if __name__=='__main__':build()
