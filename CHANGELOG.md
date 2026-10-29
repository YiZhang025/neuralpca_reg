# Package changes

## 2026-10-29

- Replaced the minimal README with installation, actual data layout, method selection, checkpoint-loading, output, and scope instructions.
- Added dependency constraints, a tested-environment record, an input validator, and deterministic artificial fixtures.
- Removed the external experiment-tracking requirement; training uses local TensorBoard logging.
- Made Hydra working-directory behavior explicit and enabled CPU selection with `gpu=null`.
- Disabled unused fitting inputs for the packaged MOLLI registration loader.
- Added an explicit PCA training configuration and selected it in the MOLLI launcher.
- Corrected the STONE NMI configuration, which previously selected NCC; retained the original settings as `ncc_legacy.yaml`.
- Made missing or incompatible evaluation checkpoints fail explicitly and added the final-result CSV that the evaluator previously announced without writing.
- Replaced string-identity comparisons with string-value comparisons in image utilities.
- Excluded generated data, results, bytecode, and checkpoints from version control.

The PCA loss, network architecture, spatial transformation, and metric implementations were not changed. This update does not recompute or revise manuscript results.
