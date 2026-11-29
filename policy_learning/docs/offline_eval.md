# Offline Policy Evaluation (`scripts/policies/offline_eval.py`)

Evaluate a trained FANUC flow policy **without a robot**: the script feeds the
policy real dataset observations (exactly what the training dataloader
produces — video-shard frames + hdf5 state) and compares its predicted action
chunks against ground truth. It isolates the **model** from the deployment
stack: if predictions are bad here, deployment cannot work; if they are good
here, remaining deployment failures point at the deploy stack (preprocessing,
timing, control) instead of the model.

## Quick start

```bash
cd /home/guanhua/robopolicy
# everything auto-discovered from the run directory:
~/miniconda3/envs/robopolicy/bin/python scripts/policies/offline_eval.py \
    --run runs/msc_v3/a2_5hz_haptic

# several demos, force CPU (don't disturb GPU trainings), custom out dir:
~/miniconda3/envs/robopolicy/bin/python scripts/policies/offline_eval.py \
    --run runs/msc_v2/d_dist3mm_haptic --demos 0,3,7 --device cpu --out /tmp/eval
```

Runtime: roughly 1–2 min per demo on CPU; much faster on a free GPU.

## What is auto-detected

| Thing | How |
|---|---|
| checkpoint | `<run>/checkpoints/ckpt_final.pt`, else the **newest** `*.pt` (so it works on in-progress runs) |
| config | `<run>/run_config.resolved.json` |
| dataset | `dataset.data_dir` from the run config (override with `--dataset`) |
| action mode (`delta` / `absolute`) | dataset `demo_manifest.json` |
| `n_obs_steps` (observation history length) | from the checkpoint; history frames are fetched with the same clamp-at-start padding the dataloader uses |

## Options

| Flag | Default | Meaning |
|---|---|---|
| `--run` | — | run directory; fills checkpoint/config/dataset automatically |
| `--checkpoint` / `--config` / `--dataset` | auto | explicit overrides (e.g. evaluate a specific step) |
| `--demos` | `0` | comma-separated demo indices, or `all` |
| `--exec-steps` | `8` | re-predict every N steps in the trace (mirrors deploy `--exec-steps`) |
| `--samples` | `5` | stochastic samples per chunk close-up |
| `--num-corners` | `3` | sharpest corners to close-up (plus t=0) |
| `--device` | cuda if free | `cpu` recommended while trainings occupy the GPUs |
| `--out` | `<run>/offline_eval` | output directory |

## Outputs

### 1. `<run>__demo<k>_trace.png` — the "letter trace"

Top panel: **green** = the ground-truth episode XY path (you can read the
letters). **Red segments** = what the policy would execute: at
t = 0, 8, 16, … it predicts a 16-step chunk from the observation at t and the
first `--exec-steps` steps are drawn. **Black star** = episode start.

Bottom panel: error along the episode.
- red = mean position error over the executed steps of each segment (mm)
- orange = full-horizon (16-step) chunk **endpoint** error (mm)
- dashed vertical lines = automatically detected corners.

**Evaluation semantics — read this before comparing numbers:**
the trace is **open-loop within each chunk, teacher-forced across chunks**.
Every re-prediction starts again from the ground-truth observation, so errors
do **not** accumulate across segments. It measures per-prediction quality,
not closed-loop drift. This makes it an **optimistic proxy** for deployment:
- bad here ⇒ deployment will certainly fail;
- good here ⇒ deployment is *likely* good, but real closed-loop error can
  still accumulate (especially for delta actions, which have no absolute
  anchor; absolute actions self-correct toward the board frame).
A fully closed-loop offline eval is not possible without a simulator: the
dataset only contains camera frames along the recorded trajectory, so there
are no images for states the policy would visit off-trajectory.

### 2. `<run>__demo<k>_chunks.png` — chunk close-ups

One panel per test point: t=0 (episode start) plus the sharpest corners.
**Green** = GT chunk (16 steps), **red** = `--samples` stochastic predictions,
grey = surrounding GT trajectory, star = current position.

How to read the red spread:
- red lines tightly clustered but off the green = the model is *confidently
  wrong* (conditional-mean collapse / phase confusion) — more data on that
  axis won't fix it, conditioning (memory, observability) will;
- red lines widely spread = genuine multimodality at that state.

### 3. `metrics.json`

Per demo and overall:
- `exec_err_mm` (mean / median / p95 / max): position error over executed
  steps — the headline number for comparing runs;
- `chunk_endpoint_err_mm`: full-horizon endpoint error — sensitive to
  within-chunk drift (delta models score notably worse here than absolute);
- `chunk_closeup_endpoint_err_mm`: per test-point endpoint error of the
  close-ups (key `"0"` = episode start).

Lower is better everywhere. Compare runs **at the same `--exec-steps` and the
same demos**.

## Known caveats

- For **delta** datasets, chunk paths are integrated as cumulative sums of
  `target − curr` deltas. During fast between-letter repositioning the robot
  lags its commands, so integrated paths (and their errors) are exaggerated
  there. Judge those segments qualitatively; trust the numbers on the drawing
  strokes. Absolute datasets do not have this artifact.
- Demo 0 may be in the train split (val split is per-episode,
  `val_fraction=0.1`); for a stricter test evaluate several demos or `all`.
- The stitched trace uses 1 sample per prediction; close-ups use `--samples`.

## Reference numbers (MSC task, demo 0, exec-steps 8)

| run | action / n_obs | exec err mean | endpoint mean | t=0 close-up |
|---|---|---|---|---|
| `msc_v2/d_dist3mm_haptic` (100k) | delta / 1 | 4.88 mm | 9.97 mm | 6.03 mm |
| `msc_v2/d_dist2mm_haptic` (100k) | delta / 1 | 4.89 mm | 11.07 mm | 11.24 mm |
| `msc_v2/d_dist2mm_nonhaptic_randcrop` (100k) | delta / 1 | 10.40 mm | 24.54 mm | 22.54 mm |
| `msc_v3/a2_5hz_haptic` (**40k**, in progress) | **absolute / 2** | **3.56 mm** | **3.48 mm** | **2.75 mm** |

Consistent findings so far: haptic > nonhaptic, fixed crop > random crop,
absolute+memory (v3) ≫ delta+memoryless (v2) — v3's endpoint error ≈ its
per-step error, i.e. no within-chunk drift.

## Predecessor script

`scripts/policies/offline_chunk_test.py` is the earlier, chunk-close-up-only
version (explicit `--checkpoint/--config/--dataset`, no trace figure, no
absolute/n_obs auto-handling). Prefer `offline_eval.py`.
