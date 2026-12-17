"""Run all five notebook interfaces offline, including the bundled files."""
import csv
import zipfile
from build_phase13 import DEST, HASHES, PACKAGE, RESIDUAL_JOBS, REV, source
from test_phase12_launchers import check_launchers
from test_phase13a_launcher import main as check_uniform
from phase12 import stem

if __name__=='__main__':
    with (DEST/'runs.csv').open(encoding='utf8') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==len({r['id'] for r in rows})==len({r['archive_prefix'] for r in rows})==15
    with zipfile.ZipFile(PACKAGE) as bundle:
        assert bundle.testzip() is None
        assert bundle.namelist()==[stem(j)+'.ipynb' for j in ['13a',*RESIDUAL_JOBS]]
        for name in bundle.namelist():
            assert bundle.read(name)==(DEST/name).read_bytes()
    check_uniform()
    check_launchers(DEST,REV,HASHES,RESIDUAL_JOBS,source)
    print('PASS all five notebook interfaces and archive')
