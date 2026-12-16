"""Check every Phase 10/11 launcher, actual first batch digest and archive binding offline."""
from pathlib import Path
import ast, json,hashlib
import nbformat
from audit_pilot import select_runs,code
from build_phases_10_11 import BASE, FIRST, HASHES, HASHES11, REV, REV11, jobs, SPLIT
from train_pilot import pair_schedule,split_rows
from kaggle_v2 import find_v2
from cross_backbone import SPECS

def main():
    root=find_v2(mount=BASE.parent/'MultiBoneX_V2')
    train,val=split_rows(root)
    assert len(train)==7306 and len(val)==1826
    for seed,expected in FIRST.items():
        plan,cnt=pair_schedule(train,32,seed+1)
        assert sum(cnt.values())==3094
        assert hashlib.sha256(json.dumps(plan,separators=(',',':')).encode()).hexdigest()==expected
    # Historical notebook pins remain unchanged. Local Phase 12 adds an opt-in feature stage.
    local_hashes={**HASHES11,
        'scripts/train_pilot.py':'ac9a1bc6f80199b5b4e635a724270944d4802529fc28f5ce562e0a8cec45223e',
        'scripts/cross_backbone.py':'5036e972d7d5db5d54b465ecc6593c4042cd2fc4eb27ac17641cb53ff2de3fc8'}
    for file,h in local_hashes.items():
        assert hashlib.sha256((BASE/file).read_text(encoding='utf8').encode()).hexdigest()==h
    rows=select_runs([j[0] for j in jobs()])
    assert len(rows)==68
    for r,(label,net,arm,seed,n) in zip(rows,jobs()):
        p=BASE/r['notebook']
        assert p.stem==r['stem'] and label==r['id']
        assert net==r['backbone'] and arm==r['method'] and seed==int(r['seed'])
        assert hashlib.sha256(p.read_text(encoding='utf8').encode()).hexdigest()==r['source_sha256']
        doc=nbformat.read(p,as_version=4)
        nbformat.validate(doc)
        cfg,setup,command,checks=code(p)
        env={}
        for line in ast.parse(cfg).body:
            assert isinstance(line,ast.Assign)
            env[line.targets[0].id]=ast.literal_eval(line.value)
        assert env['ARM']==arm and env['BACKBONE']==net and env['SEED']==seed
        assert env['RUN']==r['archive_prefix']
        assert env['REV']==r['revision']==(REV11 if net in SPECS else REV)
        assert env['CODE_HASHES']==(HASHES11 if net in SPECS else HASHES)
        assert env['RESUME']==env['MANIFEST']==env['ROOT_OVERRIDE']==None
        assert 'ROOT=find_v2(' in setup and 'DEST=WORK/RUN' in setup
        assert 'study/v2-baselines' in setup and 'checkout' in setup
        assert 'RUN+' in command and '--quick' not in command
        assert FIRST[seed] in checks and SPLIT in checks and str(n) in checks
        env.update(sys=__import__('sys'),CODE=BASE,ROOT=root,DEST=BASE/'artifacts'/env['RUN'])
        exec(command.split('with (WORK/')[0],env)
        cmd=env['command']
        flags=dict(zip(cmd[3::2],cmd[4::2]))
        assert flags['--arm']==arm and flags['--seed']==str(seed) and flags['--commit']==r['revision']
        assert flags.get('--backbone','efficientnet_b3')==net
        assert flags['--batch']=='32' and flags['--epochs']=='35' and flags['--workers']=='2'
        assert flags['--root']==str(root) and Path(flags['--out']).name==r['archive_prefix']
        for c in doc.cells:
            if c.cell_type=='code':
                assert not c.outputs and c.execution_count is None
                compile(c.source,str(p),'exec')
    print('PASS',len(rows),'launchers, all 3 seed schedules, source, commands and expected output names')

if __name__=='__main__':main()
