"""Run the three independent fits of a single final-grid comparison."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

JOBS = {
    '12a': ('convnext_tiny', 'wide'),
    '12b': ('convnext_tiny', 'independent'),
    '12c': ('efficientnet_b3', 'wide'),
    '12d': ('efficientnet_b3', 'independent'),
}
# Keep the Phase 12 archive and launcher iteration limited to the original four jobs.
RESIDUAL_JOBS = {
    '13b': ('convnext_tiny','residual'),
    '13c': ('convnext_tiny','residual_rank'),
    '13d': ('convnext_tiny','residual_uniform'),
    '13e': ('convnext_tiny','residual_swap'),
}
FINAL_JOBS = {**JOBS, '13a': ('convnext_tiny', 'uniform'), **RESIDUAL_JOBS}
# Final-stage projection replaces 384 or 136 input channels by 768 or 1536.
SPECS = {
    'convnext_tiny': (28039628, 768, '983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d'),
    'efficientnet_b3': (11022484, 1536, 'b3899882250c22946d0229d266049fcd133c169233530b36b9ffa7983988362f'),
}
FIRST = {
    17: 'ca562bb9a7c9e1febcc6085fd2df685cd4358ff0abff81d1b353ebcaeac8a08b',
    41: 'f5f21ba30e08337aa4e83159fd6ff4458260918668bc76d426d440b6be86286c',
    73: 'a76114f66a481062287003ddd9bb469bc47c8ec9a638d5cff222bfc2bab873a3',
}
SEEDS = tuple(FIRST)
SPLIT = '7bea5dfc28d475c1d085c530a9a117f4e6e7edfb0bb927c90fd544cf5e267fc8'
ARTIFACTS = {'best.pt','last.pt','config.json','history.json','metrics.json','validation_predictions.csv'}
METRICS = ('macro_region_auroc','joint_macro_f1','joint_accuracy','overall_auroc',
           'anatomy_accuracy','average_precision','brier')


def spec(job):
    net, arm = FINAL_JOBS[job]
    count, channels, wsha = SPECS[net]
    if job in RESIDUAL_JOBS:
        count += 11*128
    if arm == 'uniform':
        # Drop eleven 128 -> 64 (bias) -> 1 (no bias) attention scorers.
        count -= 11 * (128*64 + 64 + 64)
    return count, channels, wsha


def stem(job):
    net, arm = FINAL_JOBS[job]
    return f'{job}_{net}_{arm}_final'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def check(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def verify(folder, job, seed, rev, *, fixture=False):
    def read(name):
        return json.loads((folder / (name+'.json')).read_text(encoding='utf8'))
    sums = read('checksums')
    check(set(sums) == ARTIFACTS, 'Unexpected artifact list')
    for name, expected in sums.items():
        check(digest(folder/name) == expected, f'Artifact digest mismatch in {folder/name}')
    net, arm = FINAL_JOBS[job]
    count, channels, wsha = spec(job)
    cfg, hist, result = read('config'), read('history'), read('metrics')
    expected = dict(arm=arm, backbone=net, seed=seed, commit=rev, weights_sha256=wsha,
                    split_sha256=SPLIT, status_stage='final', status_grid=[7,7], projection_channels=128,
                    local_channels=channels, global_channels=channels, parameters=count,
                    epochs=35, patience=7, precision='float32', lr=0.0001, weight_decay=0.0001,
                    ranking_weight=0.0, batch=4 if fixture else 32, quick=fixture,
                    train_size=44 if fixture else 7306, validation_size=0 if fixture else 1826, test_size=0)
    if arm == 'uniform':
        expected.update(status_pooling='uniform_mean',spatial_locations=49,attention_scorers=0)
    if job in RESIDUAL_JOBS:
        ranked = job!='13b'
        reference = {'13b':'none','13c':'ordinary','13d':'uniform','13e':'uniform_or_exchange'}[job]
        expected.update(status_pooling='centered_residual',spatial_locations=49,attention_scorers=11,
                        baseline_weight=.5,corrected_weight=.5,correction_bound=1.,
                        ranking_scope='scorers_only' if ranked else 'none',ranking_reference=reference,
                        ranking_margin=.1 if ranked else 0.,ranking_weight=.1 if ranked else 0.)
    for key, value in expected.items():
        check(cfg.get(key) == value, f'{job} seed {seed} unexpected {key}: {cfg.get(key)}')
    check(result['kind'] == ('training_fixture_only' if fixture else 'validation_only')
          and result['best_reload_passed'] and result['split_sha256'] == SPLIT and result['arm'] == arm,
          'Reload or release verification failed')
    best = result['best_epoch']
    check(len(hist) == result['epochs_run'] == (1 if fixture else min(35,best+7)), 'Unexpected epoch count')
    check([e['epoch'] for e in hist] == list(range(1,len(hist)+1)), 'Epoch sequence mismatch')
    check(best == max(hist,key=lambda e:e['macro_region_auroc'])['epoch'], 'Wrong checkpoint')
    if not fixture:
        check(hist[0]['plan_sha256'] == FIRST[seed], 'Batch plan differs from prior phases')
        check(all(sum(e['pairs_by_region'].values()) == 3094 for e in hist), 'Wrong pairing')
    parts = {'anatomy','rank_unweighted'} | ({'baseline_status','corrected_status'} if job in RESIDUAL_JOBS else {'status'})
    check(all(set(e['component_losses']) == parts for e in hist),
          'Unexpected objective')
    if job in RESIDUAL_JOBS:
        for e in hist:
            c=e['component_losses']
            total=c['anatomy']+.5*(c['baseline_status']+c['corrected_status'])+cfg['ranking_weight']*c['rank_unweighted']
            check(math.isclose(total,e['train_loss'],rel_tol=1e-5), 'Inconsistent component losses')
            check(c['rank_unweighted']>=0 and (job!='13b' or c['rank_unweighted']==0),'Invalid ranking loss')
            if job=='13e':
                count=sum(e['pairs_by_region'].values())
                check(0<=e['swap_stronger_pairs']<=count and math.isclose(e['swap_stronger_fraction'],
                      e['swap_stronger_pairs']/max(count,1)), 'Invalid exchange diagnostics')
    metrics = result['metrics']
    check(len(metrics['regional_auroc']) == 11 and len(cfg['class_order']) == 22, 'Missing classes')
    check(abs(metrics['macro_region_auroc']-hist[best-1]['macro_region_auroc']) < 1e-5, 'Best AUROC mismatch')
    check(all(math.isfinite(metrics[k]) for k in METRICS), 'Invalid metrics')
    with (folder/'validation_predictions.csv').open(encoding='utf8', newline='') as stream:
        reader = csv.DictReader(stream)
        check(reader.fieldnames[-22:] == cfg['class_order'], 'Class order mismatch')
        n = 0
        for row in reader:
            probs = [float(row[k]) for k in cfg['class_order']]
            check(min(probs) >= 0 and abs(sum(probs)-1) < 1e-5, 'Invalid probabilities')
            n += 1
        check(n == (22 if fixture else 1826), 'Wrong prediction count')
    return dict(job=job,backbone=net,method=arm,seed=seed,best_epoch=best,epochs=len(hist),
                **{k:metrics[k] for k in METRICS},seconds=result['seconds'],peak_mib=result['peak_mib'],
                best_sha256=sums['best.pt'],checksums_sha256=digest(folder/'checksums.json'))


def command(job, seed, rev, root, folder):
    net, arm = FINAL_JOBS[job]
    check(seed in SEEDS, 'Unknown seed')
    args = [sys.executable, '-u', str(Path(__file__).resolve().with_name('train_pilot.py')),
            '--arm', arm, '--final-grid', '--commit', rev, '--root', str(root), '--out', str(folder),
            '--seed', str(seed), '--batch', '32', '--epochs', '35', '--workers', '2']
    if net == 'convnext_tiny':
        args.extend(['--backbone', net])
    return args


def run_seed(job, seed, rev, root, group):
    folder = group / f'seed{seed}'
    args = command(job, seed, rev, root, folder)
    if (folder/'checksums.json').exists():
        print('Checking existing completion for', job, seed, flush=True)
    else:
        if (folder/'last.pt').exists():
            args.extend(['--resume', str(folder/'last.pt')])
            print('Resuming this seed from its last checkpoint', flush=True)
        elif folder.exists() and any(folder.iterdir()):
            raise RuntimeError(f'Partial run without a resumable checkpoint in {folder}. Preserve the log and use a clean session.')
        with (group/f'seed{seed}.log').open('a', encoding='utf8') as log:
            with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, errors='replace') as proc:
                for line in proc.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
                check(proc.wait() == 0, f'{job} seed {seed} failed. See seed{seed}.log')
    return verify(folder, job, seed, rev)


def run_all(job, rev, root, work):
    group = Path(work)/stem(job)
    group.mkdir(parents=True, exist_ok=True)
    records = []
    for index, seed in enumerate(SEEDS, 1):
        print(f'\n{job.upper()} | {index}/3 | seed {seed}', flush=True)
        row = run_seed(job, seed, rev, root, group)
        records.append(row)
        with (group/'seeds.csv.tmp').open('w', encoding='utf8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(records)
        (group/'seeds.csv.tmp').replace(group/'seeds.csv')
        print(f'VERIFIED PHASE {job[:2]} SEED', job, seed, row, flush=True)
    check([r['seed'] for r in records] == [17,41,73] and len({r['best_sha256'] for r in records}) == 3,
          'Missing seed or duplicated checkpoint')
    stats = {}
    for name in METRICS:
        values = [row[name] for row in records]
        stats[name] = dict(mean=statistics.mean(values), sample_sd=statistics.stdev(values))
    summary = dict(job=job, revision=rev, split_sha256=SPLIT, kind='validation_only',
                   seeds=list(SEEDS), metrics=stats, seeds_csv_sha256=digest(group/'seeds.csv'))
    (group/'summary.json.tmp').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf8')
    (group/'summary.json.tmp').replace(group/'summary.json')
    return summary
