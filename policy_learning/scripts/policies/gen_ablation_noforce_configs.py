#!/usr/bin/env python
"""Generate the use_force=FALSE control configs (no-force baseline).

Identical to the with-force ablation configs, but:
  - the `force` feature is removed (not loaded),
  - model.use_force = False (no force encoder / no force context token),
  - force z-score normalization override removed,
  - out_dir / run_name -> ablation_noforce / *_noforce.
Same datasets are used, so the only difference vs the force runs is the force input.
"""
import json, os, importlib.util

spec = importlib.util.spec_from_file_location("gen", "/home/guanhua/robopolicy/scripts/policies/gen_ablation_force_configs.py")
gen = importlib.util.module_from_spec(spec); spec.loader.exec_module(gen)

CFG_DIR = "/home/guanhua/robopolicy/src/policies/config/ablation_noforce"
SIZES = [30, 50, 70, "dist002"]   # include dist002 too

def force_cfg(name, n):
    """Reuse the force template (n: 30/50/70), then specialize for dist002 if needed."""
    if n == "dist002":
        cfg = gen.make_config(name, 70)
        slug = f"{name}_force_dist002"
        cfg["dataset"]["data_dir"] = f"/home/guanhua/robopolicy/datasets/{slug}"
        cfg["dataset"]["task_filter"]["include_task_slugs"] = [slug]
        tag = "dist002"
    else:
        cfg = gen.make_config(name, n)
        tag = f"ep{n}"
    return cfg, tag

def main():
    os.makedirs(CFG_DIR, exist_ok=True)
    written = []
    for name in gen.NAMES:
        for n in SIZES:
            cfg, tag = force_cfg(name, n)
            # --- strip force ---
            cfg["feature"]["features"] = [f for f in cfg["feature"]["features"] if f["key"] != "force"]
            cfg["model"]["use_force"] = False
            cfg["processor"]["norm_type_overrides"] = {}
            cfg["logging"]["out_dir"] = f"runs/ablation_noforce/{name}_{tag}"
            cfg["logging"]["wandb"]["run_name"] = f"{name}_{tag}_noforce"
            path = os.path.join(CFG_DIR, f"{name}_{tag}.json")
            json.dump(cfg, open(path, "w"), indent=2)
            written.append(os.path.basename(path))
    print(f"Wrote {len(written)} no-force configs to {CFG_DIR}")
    for w in written: print("  ", w)

if __name__ == "__main__":
    main()
