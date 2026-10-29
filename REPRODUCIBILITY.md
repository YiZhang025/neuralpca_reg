# Reproducibility notes

## Code map

| Component | Location |
| --- | --- |
| Single-series optimization and evaluation | `evaluate_oneshot_finetune_nmi.py` |
| Training | `train.py` |
| Networks and spatial transformations | `core/networks.py`, `core/transformations.py` |
| Loss implementations | `core/losses.py` |
| Registration training and metrics | `models/base_groupwise_raw.py` |
| Data loading | `data/datasets.py`, `models/utils.py` |
| STONE configurations | `conf/oneshot_evaluation_stone/` |
| MOLLI configurations | `conf/molli_train/` |
| Input validation and artificial fixtures | `scripts/` |

## Configuration provenance

Single-series optimization sets random seed 37; training sets seed 42. Seeds alone do not guarantee identical results across hardware, software versions, or nondeterministic operations. Save the run's `.hydra/config.yaml`, `.hydra/overrides.yaml`, package revision, environment, input identifiers, and subject split with any result.

The launchers explicitly select their method. Calling `train.py` directly without `loss=pca` uses the configuration file's NMI default. The STONE `nmi_baseline1` method combines the NMI loss with `network=vm_base1`.

In the earlier package, `conf/oneshot_evaluation_stone/loss/nmi.yaml` selected NCC despite its filename. The 2026-10-29 package corrects this file to select NMI and retains the old settings as `ncc_legacy.yaml`. The legacy NCC path includes a CUDA-specific implementation and is outside the CPU-validated entry points. This correction cannot establish which settings were used in a historical experiment; those must be checked against the original run configuration. No manuscript results were recomputed for this packaging update.

The two workflows disable T1 fitting. The existence of legacy fitting utilities in `utils/` is not a validated parameter-mapping pipeline. Some unused legacy modules also refer to optional ITK or albumentations dependencies, which are not required by the two tested entry points.

## Data and checkpoints

No clinical images, clinical segmentations, clinical split lists, or pretrained clinical checkpoints are included. Users need appropriately authorized data and matching labels to run clinical evaluations. The artificial fixture is for installation checks only and cannot validate clinical performance.

Do not interpret synthetic smoke-test metrics as manuscript results. Reproduction of a particular reported result requires its original data preprocessing, subject split, initialization/checkpoint, resolved settings, and evaluation protocol.
