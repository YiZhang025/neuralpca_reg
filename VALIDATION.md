# Package validation — 2026-10-29

These checks validate execution of the packaged entry points with artificial data. They are not clinical experiments or numerical reproduction of manuscript tables.

## Environment

Linux, Python 3.13.5, CPU, 32-bit model precision, two CPU threads. Exact direct-dependency versions are recorded in `requirements-tested.txt`. The test environment inherited preinstalled scientific packages and installed TensorBoard separately; a fresh installation of all requirements in an empty environment was not tested. GPU execution and every version combination allowed by `requirements.txt` were not tested.

## Completed checks

| Check | Result |
| --- | --- |
| Synthetic data generation and input validation | Passed; 11 frames, 64 × 64, matching labels |
| STONE PCA, two epochs | Passed; final metrics and epoch CSV written |
| STONE NMI, two epochs | Passed; final metrics and epoch CSV written |
| STONE NMI baseline1, two epochs | Passed; final metrics and epoch CSV written |
| MOLLI PCA training, two epochs | Passed; validation and checkpoint writing completed, global step 2 |
| Restore the generated training checkpoint and run PCA fine-tuning, one epoch | Passed with strict weight loading |

Each of the three STONE final-result CSVs contained one row with 34 finite numeric values. The artificial training and validation series use different motion phases. This tiny fixture is intended to catch setup, configuration, logging, and checkpoint errors; it does not assess generalization or registration quality on clinical data.

The unsupported legacy NCC configuration, legacy fitting utilities, clinical-data execution, and clinical pretrained checkpoints were not part of these checks.
