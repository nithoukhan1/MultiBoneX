"""Check all Phase 13A cells with a simulated trainer and a known paired comparison."""
import json
import io
import contextlib
import tempfile
from pathlib import Path
import pandas as pd
from build_phase13a import BASE, DEST, HASHES, JOB, REV, PATH, RUN, reference, source
from phase12 import FINAL_JOBS, SEEDS, digest
from test_phase12_launchers import check_launchers


def main():
    check_launchers(DEST,REV,HASHES,{JOB:FINAL_JOBS[JOB]},source)
    doc=json.loads(PATH.read_bytes())
    cells=[''.join(c['source']) for c in doc['cells'] if c['cell_type']=='code']
    env={}
    exec(cells[0],env)
    assert env['ARM']=='uniform' and env['BACKBONE']=='convnext_tiny'
    assert env['RUN']=='13a_convnext_tiny_uniform_final' and list(env['SEEDS'])==[17,41,73]
    with tempfile.TemporaryDirectory(dir=BASE/'artifacts') as tmp:
        group=Path(tmp)/RUN
        group.mkdir()
        rows=pd.DataFrame(reference())
        rows['joint_accuracy']-=.01
        rows['brier']+=.02
        for k in ['epochs','best_epoch','anatomy_accuracy','overall_auroc','seconds','peak_mib']:
            rows[k]=1
        rows.to_csv(group/'seeds.csv',index=False)
        env.update(WORK=Path(tmp),runner={'digest':digest},summary=dict(
                   seeds_csv_sha256=digest(group/'seeds.csv'),metrics={'example':{'mean':1}}))
        with contextlib.redirect_stdout(io.StringIO()) as output:
            exec(cells[3],env)
        assert 'VERIFIED PHASE 13A COMPLETE' in output.getvalue()
        df=pd.read_csv(group/'12b_minus_13a.csv')
        assert len(df)==12 and set(df.seed)==set(SEEDS)
        assert (df[df.metric=='joint_accuracy'].delta.sub(1).abs()<1e-10).all()
        assert (df[df.metric=='brier'].delta.add(.02).abs()<1e-10).all()
        assert (df[df.metric=='macro_region_auroc'].delta.abs()<1e-10).all()
    print('PASS 12B reference, pairing, difference units, direction and completion marker')


if __name__=='__main__':
    main()
