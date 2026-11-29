#!/usr/bin/env python
"""Vision-only (NO force) configs for square, reusing the existing uniform draw_square_* datasets."""
import json, os, importlib.util
spec=importlib.util.spec_from_file_location("gen","/home/guanhua/robopolicy/scripts/policies/gen_ablation_force_configs.py")
gen=importlib.util.module_from_spec(spec); spec.loader.exec_module(gen)
TASKS=["square_haptic","square_nonhaptic"]; SIZES=[20,40,60,80,"all"]
CFG_DIR="/home/guanhua/robopolicy/src/policies/config/square_vision"; DS="/home/guanhua/robopolicy/datasets"
def main():
    os.makedirs(CFG_DIR,exist_ok=True); w=[]
    for task in TASKS:
        for n in SIZES:
            cfg=gen.make_config(task,70)                         # transformer template (with force)
            tag="all" if n=="all" else f"ep{n}"
            slug=f"draw_{task}_{tag}"                             # existing uniform dataset (has vision+state)
            cfg["dataset"]["data_dir"]=f"{DS}/{slug}"
            cfg["dataset"]["task_filter"]["include_task_slugs"]=[slug]
            # --- strip force -> vision only ---
            cfg["feature"]["features"]=[f for f in cfg["feature"]["features"] if f["key"]!="force"]
            cfg["model"]["use_force"]=False
            cfg["processor"]["norm_type_overrides"]={}
            cfg["train"]["num_steps"]=100000
            cfg["train"]["save_every"]=10000
            cfg["logging"]["out_dir"]=f"runs/square_vision/{task}_{tag}"
            cfg["logging"]["wandb"]["run_name"]=f"draw_{task}_{tag}_vision"
            p=os.path.join(CFG_DIR,f"{task}_{tag}.json"); json.dump(cfg,open(p,"w"),indent=2); w.append(os.path.basename(p))
    print(f"Wrote {len(w)} vision-only configs to {CFG_DIR}")
    for x in w: print("  ",x)
if __name__=="__main__": main()
