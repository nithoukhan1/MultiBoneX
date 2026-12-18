"""Offline launcher integration checks with real V2 location and simulated Kaggle services."""
import contextlib
import csv
import io
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch
import urllib.request
import nbformat
import torch
from build_all14 import BASE, DEST, REV, HASHES
import train_all14 as t

def simulated_output(env):
    job=env['JOB']
    root=env['WORK']/env['RUN']
    root.mkdir()
    t.write_json(root/'coverage.json',dict(kind=t.KIND,images=21717,train_val=18651,
        held_out=0,official_test_in_training=3066,augmented=8644))
    rows=[]
    for seed in t.SEEDS:
        d=root/f'seed{seed}'
        d.mkdir()
        t.write_json(d/'config.json',t.configure(job,seed,REV))
        (d/'final.pt').write_bytes(str(seed).encode())
        t.write_json(d/'checksums.json',{'final.pt':t.sha(d/'final.pt')})
        rows.append(dict(job=job,seed=seed,kind=t.KIND,images=21717,epochs=12,updates=8148,
            checksums_sha256=t.sha(d/'checksums.json'),final_sha256=t.sha(d/'final.pt'),
            train_joint_accuracy=.5,train_joint_macro_f1=.4,train_macro_region_auroc=.6))
    t.table(root/'seeds.csv',rows)
    t.write_json(root/'summary.json',dict(kind=t.KIND,job=job,revision=REV,seeds=list(t.SEEDS),
        seeds_csv_sha256=t.sha(root/'seeds.csv')))

def check_launchers():
    source=BASE.parent/'MultiBoneX_V2/dataset'
    with (DEST/'runs.csv').open() as f:
        register=list(csv.DictReader(f))
    assert len(register)==len({r['archive_prefix'] for r in register})==45
    assert len(list(DEST.glob('14*.ipynb')))==15
    with tempfile.TemporaryDirectory() as tmp:
        for job,(net,arm,count) in t.JOBS.items():
            path=DEST/(t.stem(job)+'.ipynb')
            entries=[r for r in register if r['job']==job]
            assert [int(r['seed']) for r in entries]==[17,41,73]
            assert all(r['notebook_sha256']==t.sha(path) and r['notebook']==path.name for r in entries)
            doc=nbformat.read(path,as_version=4)
            nbformat.validate(doc)
            cells=[c for c in doc.cells if c.cell_type=='code']
            assert all(c.execution_count is None and not c.outputs for c in cells)
            config,setup,launch,check=[compile(c.source,path.name,'exec') for c in cells]
            env={}
            exec(config,env)
            assert (env['JOB'],env['ARM'],env['BACKBONE'],env['RUN'])==(job,arm,net,t.stem(job))
            assert env['CODE_HASHES']==HASHES and env['REV']==REV and env['SEEDS']==[17,41,73]
            assert env['RESTORE'] is env['ROOT_OVERRIDE'] is env['WEIGHTS_DIR'] is None
            env['ROOT_OVERRIDE']=source
            def raw(url,timeout):
                pre=f'https://raw.githubusercontent.com/nithoukhan1/MultiBoneX/{REV}/'
                assert url.startswith(pre)
                return io.BytesIO((BASE/url[len(pre):]).read_text(encoding='utf8').encode())
            output=io.StringIO()
            with contextlib.redirect_stdout(output),patch.object(torch.cuda,'get_device_name',return_value='mock'):
                code=Path(tmp)/job
                code.mkdir()
                with patch.object(torch.cuda,'is_available',return_value=True), \
                     patch.object(tempfile,'mkdtemp',return_value=str(code)), \
                     patch.object(subprocess,'run',side_effect=FileNotFoundError), \
                     patch.object(urllib.request,'urlopen',side_effect=raw):
                    exec(setup,env)
                assert env['ROOT']==source
                env['WORK']=Path(tmp)
                with patch.object(subprocess,'Popen') as p:
                    proc=p.return_value.__enter__.return_value
                    proc.stdout=['launch fixture\n']
                    proc.wait.return_value=0
                    exec(launch,env)
                    args=p.call_args.args[0]
                    assert args[2:]==[str(code/'scripts/train_all14.py'),'--job',job,'--root',str(source),
                                      '--work',tmp,'--revision',REV,'--workers','2']
                    proc.wait.return_value=1
                    try:
                        exec(launch,env)
                    except subprocess.CalledProcessError:
                        pass
                    else:
                        raise AssertionError('Failed trainer accepted')
                simulated_output(env)
                exec(check,env)
                assert 'VERIFIED PHASE 14 COMPLETE '+job.upper() in output.getvalue()
                folder=env['folder']
                summary=t.read(folder/'summary.json')
                summary['seeds']=[17,41]
                t.write_json(folder/'summary.json',summary)
                try:
                    exec(check,env)
                except RuntimeError:
                    pass
                else:
                    raise AssertionError('Incomplete group accepted')
            print('PASS',job,net,arm)
    print('PASS 15 launchers, 45 seeds, simulated raw download, failed trainer and incomplete-group checks')

if __name__=='__main__':
    check_launchers()
