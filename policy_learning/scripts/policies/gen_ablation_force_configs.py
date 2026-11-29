#!/usr/bin/env python
"""Generate episode-count ablation configs (30/50/70) for the 4 FANUC force datasets.

Uses the transformer/DiT + force setup (matches fanuc_haptic_163204_60_force.json).
70 == the full complete set for each dataset.
"""
import json, os

NAMES = ["line_haptic", "line_nonhaptic", "square_haptic", "square_nonhaptic"]
SIZES = [30, 50, 70]
DS_ROOT = "/home/guanhua/robopolicy/datasets"
CFG_DIR = "/home/guanhua/robopolicy/src/policies/config/ablation_force"

def slug_and_dir(name, n):
    # 70 == full conversion (task_slug "{name}_force"); 30/50 are random subsets.
    if n == 70:
        slug = f"{name}_force"
    else:
        slug = f"{name}_force_ep{n}"
    return slug, os.path.join(DS_ROOT, slug)

def make_config(name, n):
    slug, data_dir = slug_and_dir(name, n)
    return {
        "version": 1,
        "seed": 0,
        "feature": {"features": [
            {"key": "actions", "shape": [7], "source_type": "hdf5", "paths": ["actions"],
             "camera_names": [], "history": 0, "future": 15},
            {"key": "state", "shape": [9], "source_type": "hdf5", "paths": [
                "modalities/robot_state/robot0_eef_pos",
                "modalities/robot_state/robot0_eef_quat",
                "modalities/robot_state/robot0_gripper_qpos"],
             "camera_names": [], "history": 0, "future": 0},
            {"key": "images", "shape": [3, 256, 256], "source_type": "video", "paths": [],
             "camera_names": ["external", "wrist"], "history": 0, "future": 0},
            {"key": "force", "shape": [64, 6], "source_type": "hdf5", "paths": ["obs/force_window"],
             "camera_names": [], "history": 0, "future": 0},
        ]},
        "dataset": {
            "data_dir": data_dir,
            "cameras": ["external", "wrist"],
            "task_filter": {"include_task_slugs": [slug], "exclude_task_slugs": []},
            "split": {"val_fraction": 0.1, "split_seed": 0},
            "sampling": {"k_passes": 8, "active_window_shards": 1, "locality_block_size": 64,
                         "predecode_next_block": True, "frame_cache_max_entries": 12000,
                         "profile_timing": False, "profile_every_samples": 500, "log_stall_ms": 200.0},
            "loader": {"batch_size": 16, "num_workers": 2, "prefetch_factor": 2},
        },
        "processor": {
            "normalization_type": "minmax", "normalize_actions": True, "normalize_states": True,
            "add_task_indices": True, "obj_to_idx": {"fanuc": 0}, "container_to_idx": {"haptic": 0},
            "norm_type_overrides": {"force": "zscore"},
        },
        "model": {
            "policy_head_type": "transformer", "transformer_context_mode": "fused_queries",
            "transformer_context_dim": 64, "transformer_d_model": 512, "transformer_n_layers": 8,
            "transformer_n_heads": 8, "transformer_ff_dim": 2048, "transformer_time_embed_dim": 256,
            "transformer_dropout": 0.1, "transformer_attention_dropout": 0.0,
            "vision_model_size": "small", "raw_image_size": 256, "crop": True, "crop_size": 224,
            "crop_is_random": True, "freeze_vision_backbone": True, "pooled_dim": 64,
            "fusion_type": "cross", "fusion_num_layers": 4, "fusion_num_heads": 8, "fusion_ff_dim": 256,
            "fusion_dropout": 0.1, "fusion_mask_type": "none", "camera_feature_combine": "concat",
            "num_query_tokens": 2, "down_dims": [128, 256, 512],
            "use_force": True, "force_dim": 6, "force_window": 64, "force_encoder_hidden": 64,
            "force_encoder_layers": 2, "force_encoder_kernel_size": 5, "force_num_tokens": 1,
            "force_dropout": 0.0,
        },
        "algo": {"path_type": "linear", "scheduler_type": "uniform", "solver_type": "euler",
                 "num_inference_steps": 10, "guidance_scale": 1.0, "velocity_clamp": None,
                 "sigma_min": 0.0001, "sigma_schedule": "constant", "ot_reg": 0.05, "time_eps": 0.0,
                 "t_max": 0.999, "logit_normal_loc": 0.0, "logit_normal_scale": 1.0,
                 "dense_jump_density": 2.0, "beta_alpha": 1.5, "beta_beta": 1.0},
        "train": {"device": "", "lr": 0.0001, "weight_decay": 0.0001, "amp": True,
                  "grad_clip_norm": 1.0, "num_steps": 50000, "num_data_warmup": 10, "log_every": 100,
                  "eval_every": 1000, "eval_num_batches": 2, "eval_best_of_k": 1, "save_every": 2000,
                  "lr_schedule": {"type": "cosine", "warmup_steps": 500, "min_lr_ratio": 0.0001}},
        "logging": {"out_dir": f"runs/ablation_force/{name}_ep{n}",
                    "wandb": {"enabled": False, "project": "robot_flow_training", "entity": "",
                              "run_name": f"{name}_ep{n}_force"}},
    }

def main():
    os.makedirs(CFG_DIR, exist_ok=True)
    written = []
    for name in NAMES:
        for n in SIZES:
            cfg = make_config(name, n)
            path = os.path.join(CFG_DIR, f"{name}_ep{n}.json")
            with open(path, "w") as f:
                json.dump(cfg, f, indent=2)
            written.append(path)
    print(f"Wrote {len(written)} configs to {CFG_DIR}")
    for p in written:
        print("  ", os.path.basename(p))

if __name__ == "__main__":
    main()
