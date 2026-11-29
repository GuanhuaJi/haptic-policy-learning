# Sweep helpers

These scripts implement a simple, explicit sweep workflow:

1) start from a single base `RunConfig` JSON
2) generate a folder of per-run JSON configs (e.g., per seed)
3) run all configs in that folder sequentially

## Generate configs for a seed sweep

```bash
python scripts/sweeps/gen_run_configs.py \
  --base src/policies/config/l4_single_stage_longer.json \
  --out_dir runs/sweeps/l4_single_stage_longer_seeds \
  --seeds 0,1,2,3,4
```

This writes:
- `cfg_seed_*.json` (one per seed)
- `manifest.json`

## Run a folder of configs

```bash
python scripts/sweeps/run_config_folder.py \
  --config_dir runs/sweeps/l4_single_stage_longer_seeds
```

Optional flags:
- `--skip_if_final_ckpt_exists` to avoid rerunning finished jobs
- `--keep_going` to continue after failures
- `--dry_run` to print commands only

