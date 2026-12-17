"""Exercise notebook cells offline with pinned local source and temporary simulated trainer output."""
from pathlib import Path
import contextlib
import csv
import hashlib
import io
import json
import subprocess
import tempfile
import urllib.request
from unittest.mock import patch
import nbformat
import torch
from build_phase12 import BASE, DEST, REV, HASHES, pinned_source
import phase12 as p


def simulate(args, job):
    # No study output is touched. Exercise the full-size checks with synthetic records.
    seed = int(args[args.index('--seed')+1])
    folder = Path(args[args.index('--out')+1])
    assert args == p.command(job,seed,args[args.index('--commit')+1],BASE.parent/'MultiBoneX_V2/dataset',folder)
    assert folder.name == 'seed'+str(seed) and folder.parent.name == p.stem(job)
    folder.mkdir()
    net,arm = p.FINAL_JOBS[job]
    params,c,wsha = p.spec(job)
    classes = [f'c{k}' for k in range(22)]
    def save(name, data):
        (folder/(name+'.json')).write_text(json.dumps(data),encoding='utf8')
    extra = dict(status_pooling='uniform_mean',spatial_locations=49,attention_scorers=0) if arm=='uniform' else {}
    rank_weight = 0.
    components = dict(anatomy=1,status=1,rank_unweighted=1)
    diagnostic = {}
    if job in p.RESIDUAL_JOBS:
        from residual13 import configure
        extra = configure(arm)
        rank_weight = extra.pop('ranking_weight')
        components = dict(anatomy=1,baseline_status=1,corrected_status=1,rank_unweighted=float(job!='13b'))
        diagnostic = dict(train_loss=2.+rank_weight)
        if job=='13e':
            diagnostic.update(swap_stronger_pairs=1547,swap_stronger_fraction=.5)
    save('config', dict(seed=seed,arm=arm,backbone=net,commit=args[args.index('--commit')+1],weights_sha256=wsha,split_sha256=p.SPLIT,**extra,
         status_stage='final',status_grid=[7,7],projection_channels=128,local_channels=c,global_channels=c,
         parameters=params,epochs=35,patience=7,precision='float32',lr=.0001,weight_decay=.0001,
         ranking_weight=rank_weight,batch=32,quick=False,train_size=7306,validation_size=1826,test_size=0,class_order=classes))
    save('history',[dict(epoch=i+1,macro_region_auroc=seed/100,plan_sha256=p.FIRST[seed],
         component_losses=components,pairs_by_region={'example':3094},**diagnostic) for i in range(8)])
    scores = {k:seed/100 for k in p.METRICS}
    scores['regional_auroc'] = {str(i):seed/100 for i in range(11)}
    save('metrics',dict(kind='validation_only',arm=arm,best_epoch=1,best_reload_passed=True,epochs_run=8,
                        metrics=scores,seconds=1,peak_mib=1,split_sha256=p.SPLIT))
    for name in ['best.pt','last.pt']:
        (folder/name).write_text('mock '+str(seed))
    (folder/'validation_predictions.csv').write_text(','.join(classes)+'\n'+('1'+',0'*21+'\n')*1826)
    save('checksums',{name:p.digest(folder/name) for name in p.ARTIFACTS})


def check_launchers(dest, revision, hashes, jobs, source):
    rows = list(csv.DictReader((dest/'runs.csv').open()))
    rows = [r for r in rows if r['id'].split('_')[0] in jobs]
    assert len(rows)==3*len(jobs) and len({r['archive_prefix'] for r in rows})==len(rows)
    sources = {name:source(name) for name in hashes}
    root = BASE.parent/'MultiBoneX_V2/dataset'
    for job,(net,arm) in jobs.items():
        path = dest/(p.stem(job)+'.ipynb')
        doc = nbformat.read(path,as_version=4)
        nbformat.validate(doc)
        code = [cell for cell in doc.cells if cell.cell_type=='code']
        assert all(not cell.outputs and cell.execution_count is None for cell in code)
        cfg,setup,launch,report = [cell.source for cell in code]
        env = {}
        exec(cfg,env)
        assert env['JOB']==job and env['SEEDS']==p.SEEDS and env['REV']==revision and env['CODE_HASHES']==hashes
        assert env['BACKBONE']==net and env['ARM']==arm and env['ROOT_OVERRIDE'] is None
        entries = [r for r in rows if r['stem']==path.stem]
        assert [int(r['seed']) for r in entries]==[17,41,73]
        assert all(r['source_sha256']==hashlib.sha256(path.read_text(encoding='utf8').encode()).hexdigest() for r in entries)
        env['ROOT_OVERRIDE'] = root
        with tempfile.TemporaryDirectory(dir=BASE/'artifacts') as tmp, contextlib.redirect_stdout(io.StringIO()) as output:
            work = Path(tmp)
            def fake_fetch(url,timeout):
                tail = url.split('/'+revision+'/')[1]
                return io.BytesIO(sources[tail])
            with patch.object(subprocess,'run',side_effect=FileNotFoundError), patch.object(torch.cuda,'is_available',return_value=True), \
                 patch.object(torch.cuda,'get_device_name',return_value='fixture'), patch.object(urllib.request,'urlopen',fake_fetch), \
                 patch.object(tempfile,'mkdtemp',side_effect=lambda prefix:str(work/prefix)):
                (work/'mbx12-source-').mkdir()
                exec(setup,env)
            env['WORK'] = work
            calls = []
            def fake_train(args,**kwargs):
                calls.append(args[args.index('--seed')+1])
                assert args[args.index('--commit')+1]==revision
                # The mock source clone resolves to another path than the local repository.
                assert Path(args[2]) == env['CODE']/'scripts/train_pilot.py'
                args[2] = str(BASE/'scripts/train_pilot.py')
                simulate(args,job)
                proc = contextlib.nullcontext(type('Done',(),{'stdout':['fixture'],'wait':lambda self:0})())
                return proc
            with patch.object(subprocess,'Popen',side_effect=fake_train):
                exec(launch,env)
                exec(launch,env)  # Recheck completed folders without launching another fit.
            assert calls==['17','41','73']
            assert abs(env['summary']['metrics']['macro_region_auroc']['mean']-1.31/3)<1e-10
            assert f'VERIFIED PHASE {job[:2]} GROUP '+job.upper() in output.getvalue()
            exec(report,env)
            if job.startswith('13'):
                assert f'VERIFIED PHASE {job.upper()} COMPLETE' in output.getvalue()
                table=env['pd'].read_csv(env['group']/f'12b_minus_{job}.csv')
                assert len(table)==12 and set(table.seed)==set(p.SEEDS)
                for row in table.itertuples():
                    expected=(row.attention_12b-row.seed/100)*(1 if row.metric=='brier' else 100)
                    assert abs(row.delta-expected)<1e-8
            (env['group']/'seed41'/'best.pt').write_text('bad fixture')
            try:
                exec(launch,env)
            except RuntimeError as exc:
                assert 'Artifact digest mismatch' in str(exc)
            else:
                raise AssertionError('Did not stop after corrupt seed 41')
        print('PASS',job,'notebook setup, commands, summaries, recheck, corruption guard')


if __name__=='__main__':
    check_launchers(DEST,REV,HASHES,p.JOBS,pinned_source)
