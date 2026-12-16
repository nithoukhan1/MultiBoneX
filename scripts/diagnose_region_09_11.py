"""Post hoc known-region diagnostic on the previously verified validation cohort."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "results/cross_backbone"


def main():
    registry = pd.read_csv(BASE / 'artifacts/review_09_11/verified_checkpoints.csv')
    runs = pd.read_csv(OUT / 'runs.csv').set_index('id')
    records = []
    for row in registry.itertuples():
        if row.method not in ('flat22', 'wide', 'independent', 'se22', 'cbam22'):
            continue
        folder = (BASE / row.checkpoint).parent
        path = folder / 'validation_predictions.csv'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row.predictions_sha256
        classes = json.loads((folder / 'config.json').read_text())['class_order']
        table = pd.read_csv(path, float_precision='round_trip')
        assert len(classes) == 22 and len(table) == 1826
        scores = np.ascontiguousarray(table[classes].to_numpy(dtype=np.float32))[:, 1::2].sum(1)
        observed, known = [], []
        for region, group in table.groupby('region'):
            y = group.status.eq('positive')
            pair = group[[region+'_negative', region+'_positive']].to_numpy(dtype=float)
            denom = pair.sum(1)
            assert np.all(denom > 0)
            observed.append(roc_auc_score(y, scores[group.index]))
            known.append(roc_auc_score(y, pair[:, 1]/denom))
        assert len(known) == 11
        assert abs(np.mean(observed)-runs.loc[row.id, 'auc']) < 1e-6, (row.id, np.mean(observed), runs.loc[row.id,'auc'])
        records.append(dict(id=row.id, backbone=row.backbone, seed=row.seed, method=row.method,
                            auc=np.mean(observed), known_region_auc=np.mean(known),
                            change_pp=100*(np.mean(known)-np.mean(observed))))
    result = pd.DataFrame(records)
    assert len(result) == 75 and result.id.nunique() == 75
    print(result.groupby('method')[['auc','known_region_auc','change_pp']].mean())
    print(result.groupby(['backbone','method']).known_region_auc.mean().unstack().round(5))
    result.to_csv(OUT / 'known_region.csv', index=False)


if __name__ == '__main__':
    main()
