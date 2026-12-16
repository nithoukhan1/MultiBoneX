"""Locate MultiBoneX V2 before cloning the trainer. This code is embedded in the launcher."""
from pathlib import Path
import hashlib


def find_v2(mount='/kaggle/input', manifest=None, root=None):
    base = Path(mount)
    help_text = ('In Kaggle, choose Add Input and attach nithoukhan1/multibonex '
                 'with the same V2 version as phase 06. Then rerun setup.')
    if manifest:
        split = Path(manifest)
        if not split.is_file() or hashlib.sha256(split.read_bytes()).hexdigest() != (
                '7bea5dfc28d475c1d085c530a9a117f4e6e7edfb0bb927c90fd544cf5e267fc8'):
            raise ValueError('MANIFEST must be the exact V2_split.csv from job 01 or None.')
    if root is None and not base.is_dir():
        raise FileNotFoundError(f'Input folder {base} is unavailable. {help_text}')
    regions = ('Elbow', 'Finger', 'Forearm', 'Hand', 'Humerus', 'LegANKLE',
               'LegFOOT', 'LegHIP', 'LegKNEE', 'Shoulder', 'Wrist')
    metadata = ('metadata/MultiBoneX_V2_SHA256_Manifest.csv',
                'reports/duplicate_analysis/perceptual_near_duplicate_candidates.csv')
    # Stop at image partitions. Neither training images nor test images are read here.
    skip = {'test', 'train', 'train_val', 'train_valid', 'valid', 'validation',
            'metadata', 'reports', 'documentation', 'supplementary_materials'}
    todo = [Path(root)] if root is not None else [base]
    matches, rejected, visible = {}, [], []
    for depth in range(10):
        following = []
        for folder in todo:
            train = folder / 'train_val'
            if train.is_dir():
                missing = [f for f in metadata if not (folder.parent / f).is_file()] if not manifest else []
                if missing:
                    rejected.append(f'{folder} missing {", ".join(missing)}')
                elif not all((train / r / s).is_dir() for r in regions for s in ('negative', 'positive')):
                    rejected.append(f'{folder} missing one or more of the 22 V2 class folders')
                else:
                    matches.setdefault(folder.resolve(), folder)
                continue
            if root is not None:
                break
            for child in sorted(folder.iterdir()):
                if child.name.startswith('.') or child.name.lower() in skip or not child.is_dir():
                    continue
                if depth < 3 and len(visible) < 20:
                    visible.append(str(child))
                following.append(child)
        todo = following
        if not todo:
            break
    if not matches:
        detail = ' | '.join(rejected[:4] or visible or [str(root) if root else 'no input directories'])
        raise FileNotFoundError(f'No complete MultiBoneX V2 mount found. Observed {detail}. {help_text}')
    if len(matches) > 1:
        options = ' | '.join(str(p) for p in matches.values())
        raise ValueError(f'Multiple V2 roots found. Set ROOT_OVERRIDE to one folder containing train_val. {options}')
    chosen = next(iter(matches.values()))
    print('MultiBoneX V2 directory', chosen)
    return chosen
