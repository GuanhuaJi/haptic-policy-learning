# Training Scripts

This folder contains operational scripts for policy training and dataset checks.

## Canonical entrypoints

- `test_robot_flow_trainer_v2.py`: main training entrypoint (config-driven).
- `test_robot_dataset.py`: dataloader throughput/sampling checks.
- `convert_hdf5_to_small_files.py`: convert source HDF5 demos into small-files dataset format.

## Main training command

```bash
python scripts/policies/test_robot_flow_trainer_v2.py \
  --config src/policies/config/default_run_config_key.json
```

`--config` is required. The run config controls data paths, model/training params, logging, and checkpointing.

## Reproducibility (random seeds)

`RunConfig` now supports:

- `seed`: experiment seed (Python/NumPy/Torch), also used for dataset sampling unless overridden
- `train.deterministic`: best-effort deterministic mode (may reduce throughput)
- `dataset.sampling.global_seed` (optional): override dataset sampling seed only

## What this script writes

Output directory is `cfg.logging.out_dir` from the run config. Typical artifacts:

- `run_config.resolved.json`
- checkpoint files (e.g. `ckpt_step_*.pt`, `ckpt_final.pt`)
- evaluation plots/logs (if enabled)

## Dataset-related scripts

Convert dataset:

```bash
python scripts/policies/convert_hdf5_to_small_files.py --help
```

Validate dataloader:

```bash
python scripts/policies/test_robot_dataset.py --help
```

For dataset schema and dataloader contract, see `src/policies/datasets/README.md`.

## Kept utility scripts

These are intentionally retained:

- `download_dataset_from_huggingface.py`
- `robomimic_to_lerobot_unified.py`

They are useful for data acquisition/legacy conversion workflows, but not part of the primary training loop.

## Related docs

- Dataloader docs: `src/policies/datasets/README.md`
- Deployment docs: `src/policies/training/README_deployment.md`
- Runnable checkpoint-loading example: `repos/model_loading_test/README.md`

## Simple sweeps (seed sweep via generated configs)

See `scripts/sweeps/README.md`.
