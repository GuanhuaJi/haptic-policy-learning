## Flow-matching toy tasks

This folder contains **small, dependency-light toy tasks** used to sanity-check
`policies.algorithms.flow_matching.FlowMatchingAlgorithm` after refactors.

The intent is to provide fast feedback with **simple training loops + simple visualizations**
before moving on to robot datasets or image-conditioned policies.

---

## Task: `GaussianMixture2DTask` (`gaussian_mixture_2d.py`)

### Goal
Learn a vector field \(v_\theta(x_t, t)\) such that integrating the ODE from noise
produces samples matching a **2D Gaussian mixture** (4 modes).

This is **unconditional** flow matching: no labels and no conditioning signal.

### What is the input?
During training, the algorithm constructs:
- **`x_1`**: target data samples from the task distribution, shape **(B, 2)**.
- **`x_0`**: standard Gaussian noise sampled inside the algorithm, shape **(B, 2)**.
- **`t`**: time samples in \([0, 1]\), shape **(B,)**.
- **`x_t`**: interpolated point along the path, shape **(B, 2)**.
- **`global_cond`**: conditioning tensor, shape **(B, 0)** for this task (empty).

The **model** (`MLPVectorField`) receives:
- `x_t`, `t`, and `global_cond` and predicts a velocity of the same shape as `x_t`.

### What is the output?
- **Model output**: `predicted_v = v_theta(x_t, t, global_cond)`, shape **(B, 2)**.
- **Target (supervision)**: `target_v` computed analytically from the chosen path
  (for linear path, `target_v = x_1 - x_0`), shape **(B, 2)**.

### What are the data labels?
**None.** This is not classification/regression with explicit labels.
The only training signal is the **velocity matching loss** between `predicted_v` and `target_v`.

### Visualization
The task saves a PNG periodically showing:
- scatter of **real** samples vs **generated** samples
- training loss curve over steps

---

## How to run the simple test script

From repo root:

```bash
source .venv/bin/activate
python scripts/policies/testing/test_flow_matching_simple.py --steps 1000 --batch_size 128 --log_every 100 --viz_every 100 --num_inference_steps 10
```

### Script arguments (common)

All test scripts follow the same core knobs:

- **`--steps`**: training steps. Increase this if samples still look noisy / modes are missing.
- **`--batch_size`**: batch size. Larger typically stabilizes training but uses more VRAM.
- **`--lr`**: learning rate. If loss is unstable, try lowering (e.g. `1e-4`). If learning is slow, try `1e-3`.
- **`--num_inference_steps`**: ODE solver steps during sampling/visualization. Higher = slower but usually better samples.
- **`--viz_every`**: save a PNG every N steps. For long runs, increase to reduce I/O.
- **`--log_every`**: print a loss line every N steps.
- **`--device`**: override device, e.g. `cuda` or `cpu`.
- **`--seed`**: reproducibility.
- **`--out_dir`**: where to write outputs. If empty, defaults to `runs/flow_matching/<task>/<timestamp>/`.

Outputs are written under `runs/flow_matching/gmm2d/<timestamp>/`.

---

## Task: `ConditionalTrajectory2DTask` (`conditional_trajectory_2d.py`)

### Goal
Validate **conditional** flow matching on sequence-shaped data using the real policy head:
`policies.modules.policy_head.MultiModalPolicyHead`.

The model learns to generate different trajectory families depending on a discrete label.

### Input / output / labels
- **Data (`x_1`)**: trajectories, shape **(B, T, 2)** where `T=horizon`.
- **Condition (`global_cond`)**: one-hot label vector, shape **(B, K)** where `K=n_classes`.
- **Labels**: the discrete class id used to build the one-hot conditioning. (The label is not a separate
  supervised target; it is the *conditioning input*.)
- **Model output**: predicted velocity field, shape **(B, T, 2)**.

### What it validates
- Multi-modal conditioning path inside `MultiModalPolicyHead`
- Flow matching loss on trajectories (not just single points)

### How to run

```bash
source .venv/bin/activate
python scripts/policies/testing/test_flow_matching_conditional.py \
  --steps 8000 \
  --batch_size 256 \
  --lr 1e-3 \
  --num_inference_steps 50 \
  --viz_every 800 \
  --log_every 50
```

**Notes**
- If per-class trajectories look mixed, increase `--steps` and/or `--num_inference_steps`.
- If training is unstable, try `--lr 3e-4` or `--batch_size 512` (if VRAM allows).

---

## Task: `GoalConditionedTrajectory2DTask` (`goal_conditioned_trajectory_2d.py`)

### Goal
Validate a slightly more structured low-dim task where trajectories must connect a start and goal.
This uses `policies.modules.policy_head.FiLMConvPolicyHead` to test the **global_cond** conditioning path.

### Expected distribution shape
For a **fixed** `(start, goal)` pair, the ground-truth trajectories form a **spindle / bow-shaped bundle**
around the straight line segment from start→goal:
- All trajectories share the same endpoints (up to small noise).
- The largest variation is in the middle of the trajectory (a random perpendicular “bump”).

### Input / output / labels
- **Data (`x_1`)**: trajectories, shape **(B, T, 2)**.
- **Condition (`global_cond`)**: concat(start_xy, goal_xy), shape **(B, 4)**.
- **Labels**: none (start/goal are continuous conditions).
- **Model output**: predicted velocity field, shape **(B, T, 2)**.

### What it validates
- `FiLMConvPolicyHead` correctness with a non-trivial continuous condition
- Flow matching on trajectories with a clear conditional constraint

### How to run

```bash
source .venv/bin/activate
python scripts/policies/testing/test_flow_matching_goal_trajectory.py \
  --steps 8000 \
  --batch_size 256 \
  --lr 1e-3 \
  --num_inference_steps 50 \
  --viz_every 800 \
  --log_every 50
```

**Notes**
- If the generated curves do not hit the goal well, increase `--steps` and/or reduce `--lr`.

---

## Task: `DinoFusionImageToTrajectoryTask` (`image_to_trajectory_dino_fusion.py`)

### Goal
Validate the **high-dimensional** (image-conditioned) pipeline using real modules:
- `DinoImageEncoder` (patch tokens)
- `fusion.CrossAttentionPooling` (token fusion)
- `FiLMConvPolicyHead` (trajectory vector field)

### Expected distribution shape
For each condition (an image + start point), the **target distribution** is a small set of
shape-consistent trajectories:
- **`circle`**: a circular path, with discrete start angles (8-way) producing different valid trajectories.
- **`arrow_right`**: a nearly straight horizontal line trajectory.
- **`W`**: a W-shaped polyline trajectory.

### Input / output / labels
- **Image**: generated binary sketch, shape **(B, 3, 224, 224)** (upscaled from 32×32).
- **Data (`x_1`)**: trajectories, shape **(B, T, 2)**.
- **Condition (`global_cond`)**: start point only, shape **(B, 2)**.
  The vector field net internally builds `full_cond = concat(start_xy, pooled_image_features)`.
- **Labels**: none (shape type is implicit in the image).
- **Model output**: predicted velocity field, shape **(B, T, 2)**.

### What it validates
- Image encoder forward pass and token shapes
- Fusion pooling correctness on token sequences
- End-to-end training + sampling with image-conditioned global conditioning

### How to run

```bash
source .venv/bin/activate
python scripts/policies/testing/test_flow_matching_image_trajectory.py \
  --steps 4000 \
  --batch_size 64 \
  --lr 1e-4 \
  --num_inference_steps 25 \
  --viz_every 400 \
  --log_every 50 \
  --freeze_backbone
```

**Image-script specific argument**
- **`--freeze_backbone`**: freezes DINO weights (recommended first). Unfreeze later only if you want to fine-tune and you have enough compute.

