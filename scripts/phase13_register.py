"""Draft the review list using existing receipts only. No model inference or test data."""
import csv
import json
from collections import Counter
from pathlib import Path
from phase12 import SPLIT, digest, SEEDS

BASE=Path(__file__).resolve().parents[1]


def read(path):
    with (BASE/path).open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def register():
    records=read('artifacts/review_09_11/verified_checkpoints.csv')+read('artifacts/phase12/verified_checkpoints.csv')
    targets={r['id'] for r in read('results/phase12/runs.csv')}
    targets.update(['06a','06b','06d'])
    rows=[]
    for rec in records:
        if rec['id'] not in targets:
            continue
        checkpoint=BASE/rec['checkpoint']
        folder=checkpoint.parent
        def meta(name):
            return json.loads((folder/(name+'.json')).read_bytes())
        cfg=meta('config')
        report=meta('metrics')
        checks=meta('checksums')
        assert cfg['split_sha256']==SPLIT and report['kind']=='validation_only'
        assert cfg['test_size']==0 and cfg['seed']==int(rec['seed'])
        assert cfg['commit']==rec['revision'] and cfg['arm']==rec['method']
        assert digest(checkpoint)==checks['best.pt']==rec['best_sha256']
        for name in ['config.json','metrics.json','validation_predictions.csv']:
            assert digest(folder/name)==checks[name]
        grid=cfg.get('status_grid',[14])[0] if cfg['arm'] in ('wide','independent','shared') else ''
        rows.append(dict(id=rec['id'],backbone=rec['backbone'],method=cfg['arm'],grid=grid,seed=cfg['seed'],
                         checkpoint=rec['checkpoint'],sha256=rec['best_sha256'],revision=cfg['commit'],
                         validation_threshold=report['metrics']['threshold'],split=SPLIT,
                         validation_predictions_sha256=checks['validation_predictions.csv']))
    assert len(rows)==len(targets)==len({r['sha256'] for r in rows})==51
    counts=Counter((r['backbone'],r['method'],r['grid'],r['seed']) for r in rows)
    assert len(counts)==51 and all(counts[n,a,g,s]==1 for n,a,g,_ in counts for s in SEEDS)
    out=BASE/'artifacts/phase13_review/draft_checkpoints.csv'
    out.parent.mkdir(exist_ok=True)
    with out.open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print('Draft only',len(rows),digest(out))


if __name__=='__main__':
    register()
