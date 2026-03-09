# MedPhys Submission (Minimal)

This repository is an anonymized, minimal submission package with two supported workflows:

- `oneshot_stone`
- `molli_train`

## Requirements

Use your existing environment for this project (PyTorch + PyTorch Lightning + Hydra).

## Data Layout

- `oneshot_stone`:
  - `<DATA_ROOT>/data/*`
  - optional: `<DATA_ROOT>/seg/*`, `<DATA_ROOT>/tvec/*`
- `molli_train`:
  - `<TRAIN_ROOT>/fixed/*`, `<TRAIN_ROOT>/moving/*`
  - `<VAL_ROOT>/fixed/*`, `<VAL_ROOT>/moving/*`

## Run

### 1) oneshot_stone

```bash
DATA_ROOT=/path/to/anonymized/oneshot bash run_oneshot_evaluation_stone.sh
```

### 2) molli_train

```bash
TRAIN_ROOT=/path/to/anonymized/train VAL_ROOT=/path/to/anonymized/val bash run_molli_train.sh
```

