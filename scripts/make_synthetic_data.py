"""Create a small artificial fixture for installation checks; no patient data."""
import argparse
from pathlib import Path
import numpy as np


def make_case(root, name, phase=0):
    y, x = np.mgrid[-1:1:64j, -1:1:64j]
    radius = np.sqrt(x*x + y*y)
    label = np.zeros((64, 64), dtype=np.uint8)
    label[radius < .28] = 1
    label[(radius >= .28) & (radius < .44)] = 2
    label[((x-.5)**2 + y*y) < .12**2] = 3
    images, labels = [], []
    rng = np.random.default_rng(37 + phase)
    for i, t in enumerate(np.linspace(.1, 4, 11)):
        tissue_t1 = .7 + .3*(label == 1) + .5*(label == 2)
        im = (0.1 + .8*(label > 0))*np.abs(1 - 1.8*np.exp(-t/tissue_t1))
        im += rng.normal(0, .005, im.shape)
        shift = int(round(2*np.sin(i*.7 + phase)))
        images.append(np.roll(im, shift, axis=1))
        labels.append(np.roll(label, shift, axis=1))
    for folder, value in [('data', np.asarray(images, dtype=np.float32)),
                          ('seg', np.asarray(labels, dtype=np.uint8))]:
        (root / folder).mkdir(parents=True, exist_ok=True)
        np.save(root / folder / name, value)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('anonymous_data/synthetic'))
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; choose a new directory to avoid overwriting data')
    make_case(args.output / 'train', 'synthetic_train.npy')
    make_case(args.output / 'val', 'synthetic_val.npy', phase=1)
    print(f'Artificial fixtures written to {args.output.resolve()}')
