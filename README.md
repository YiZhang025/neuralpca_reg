# NeuralPCA: anonymous review code

This package contains two registration workflows: STONE single-series optimization (`oneshot_stone`) and MOLLI training (`molli_train`). It includes network/loss implementations, Hydra configurations, data checks, and a synthetic example generator. Clinical images, segmentations, and pretrained checkpoints are not distributed in this package.

## Installation

Use Python 3.11 or newer in an isolated environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Install a compatible PyTorch/torchvision pair for your hardware. The dependency ranges are installation constraints, not a claim that every combination has been tested. See `requirements-tested.txt` and `VALIDATION.md` for the environment actually used for CPU checks. Logging uses local TensorBoard files; no external tracking account is required.

Run the following commands from the repository root. Set `PYTHON=/absolute/path/to/python` to select another interpreter. Add `gpu=null` to run on CPU; otherwise the configuration selects GPU 0 when available.

## Data layout

Both workflows use the same layout (the MOLLI loader does **not** use `fixed/` and `moving/` folders):

```text
<ROOT>/
  data/
    case001.npy
    case002.npy
  seg/
    case001.npy
    case002.npy
```

Each file is one image series with shape `(frames, height, width)`. NumPy files are recommended. The loader also accepts `.nii.gz`; its legacy axis heuristic transposes `(height, width, frames)` when the first dimension is larger than the last. Check your orientation explicitly before using NIfTI inputs. Keep only supported image files in `data/`.

The packaged metrics require a segmentation file with the same filename and shape for every series. Use integer labels 0 (background), 1, 2, and 3 with consistent anatomical meanings across cases. Labels are used for evaluation; the registration loss does not use them. Images must be finite and each frame must have nonzero spatial variation. The registration workflows disable parameter fitting and do not require `tvec/`.

```bash
python scripts/check_data.py /path/to/series_root
```

Use separate subject sets for training and validation. This package does not create a clinical split or distribute clinical data.

## STONE single-series optimization

```bash
DATA_ROOT=/path/to/stone MAX_CASES=3 bash run_oneshot_evaluation_stone.sh
```

The launcher runs PCA and two NMI network configurations for up to three series. To select only PCA or change the maximum number of cases:

```bash
DATA_ROOT=/path/to/stone MAX_CASES=10 METHODS=pca bash run_oneshot_evaluation_stone.sh
```

Available methods are `pca`, `nmi`, and `nmi_baseline1`. The default starts each series from random initialization (`network.load_checkpoint=null`). The packaged STONE settings use a learning rate of 1e-4, a decay interval of 150 epochs, and at most 500 epochs; early stopping can end a run earlier. These settings are configurable examples, not a substitute for the resolved configuration of a particular reported experiment.

For fine-tuning from your own trusted checkpoint, select the matching network and pass its path, for example:

```bash
DATA_ROOT=/path/to/stone METHODS=pca bash run_oneshot_evaluation_stone.sh \
  network.load_checkpoint=/absolute/path/to/model.ckpt
```

Loading is strict: a missing checkpoint or incompatible weights causes an error. Checkpoints are loaded with Python deserialization; use only trusted files. This restores model weights, not the optimizer/scheduler state of an interrupted run.

## MOLLI training

```bash
TRAIN_ROOT=/path/to/molli_train VAL_ROOT=/path/to/molli_val bash run_molli_train.sh
```

The launcher explicitly selects the PCA loss. Use `loss=nmi` to select the NMI configuration. Both roots use the `data/` and `seg/` structure above. Training uses gradient accumulation over four batches; an epoch is not necessarily one optimizer update.

Hydra overrides can be appended to either launcher, for example `gpu=null`, `data.crop_size='[64,64]'`, or `training.trainer.max_epochs=2`. Use a crop suitable for your images; the shipped clinical-size crop is larger than the synthetic example.

## Quick installation check with artificial data

The generator creates 11-frame, 64-by-64 image series and ring-shaped labels. They contain no patient data and are only intended to check software execution.

```bash
python scripts/make_synthetic_data.py

DATA_ROOT=anonymous_data/synthetic/train MAX_CASES=1 METHODS='pca nmi nmi_baseline1' \
  bash run_oneshot_evaluation_stone.sh gpu=null data.crop_size='[64,64]' \
  training.trainer.max_epochs=2 training.trainer.check_val_every_n_epoch=1

TRAIN_ROOT=anonymous_data/synthetic/train VAL_ROOT=anonymous_data/synthetic/val \
  bash run_molli_train.sh gpu=null data.crop_size='[64,64]' \
  training.trainer.max_epochs=2 training.trainer.check_val_every_n_epoch=1
```

The generator refuses to overwrite an existing output directory. Select another directory with `--output` when necessary.

## Outputs and scope

Runs are written under `results/`, including resolved Hydra settings in `.hydra/` and local TensorBoard/metric logs in `log/`. STONE also writes final-result and epoch-metric CSV files under `results/`. MOLLI training writes checkpoints in the run's `checkpoints/` directory.

The supported entry points cover the two workflows above. This is not a complete executable reproduction bundle for every protocol, table, parameter-mapping analysis, or historical experiment in the manuscript. Consult `REPRODUCIBILITY.md` for the code map and configuration provenance, `CHANGELOG.md` for packaging corrections, and `VALIDATION.md` for what was checked.
