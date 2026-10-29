"""Validate the image/label contract used by the packaged registration workflows."""
import argparse
from pathlib import Path
import numpy as np


def load(path):
    if path.name.endswith('.nii.gz'):
        import nibabel as nib
        x = nib.load(path).get_fdata()
        if x.ndim == 3 and x.shape[0] > x.shape[2]:
            x = x.transpose(2, 0, 1)
        return x
    return np.load(path, allow_pickle=False)


def check(root):
    root = Path(root)
    unexpected = [p.name for p in (root / 'data').glob('*')
                  if not (p.is_file() and (p.name.endswith('.npy') or p.name.endswith('.nii.gz')))]
    if unexpected:
        raise ValueError(f'Unsupported entries in data/: {unexpected}; keep only image series here')
    paths = sorted(p for p in (root / 'data').glob('*')
                   if p.is_file() and (p.name.endswith('.npy') or p.name.endswith('.nii.gz')))
    if not paths:
        raise ValueError(f'No .npy or .nii.gz series in {root / "data"}')
    for path in paths:
        x = load(path)
        if x.ndim != 3 or x.shape[0] < 2:
            raise ValueError(f'{path.name}: expected (frames, height, width), at least two frames')
        if not np.isfinite(x).all() or any(np.ptp(frame) == 0 for frame in x):
            raise ValueError(f'{path.name}: nonfinite data or spatially constant frame')
        label_path = root / 'seg' / path.name
        if not label_path.is_file():
            raise ValueError(f'Missing segmentation: {label_path}')
        labels = load(label_path)
        if labels.shape != x.shape or not np.isfinite(labels).all():
            raise ValueError(f'{label_path.name}: labels must be finite and match image shape')
        if not np.isin(labels, [0, 1, 2, 3]).all():
            raise ValueError(f'{label_path.name}: expected integer labels 0, 1, 2, 3')
    return len(paths)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    try:
        count = check(args.root)
    except (ValueError, OSError) as error:
        parser.exit(2, f'Data validation failed: {error}\n')
    print(f'Validated {count} series in {args.root}')
