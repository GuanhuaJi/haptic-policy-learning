#!/usr/bin/env python
"""Configs for the square force-gated datasets (20/40/60/80/all), transformer+force."""
import json, os, importlib.util
spec=importlib.util.spec_from_file_location("gen","/home/guanhua/robopolicy/scripts/policies/gen_ablation_force_configs.py")
gen=importlib.util.module_from_spec(spec); spec.loader.exec_module(gen)
TASKS=["square_haptic","square_nonhaptic"]; SIZES=[20,40,60,80,"all"]
CFG_DIR="/home/guanhua/robopolicy/src/policies/config/square_gate"; DS="/home/guanhua/robopolicy/datasets"
def main():
    os.makedirs(CFG_DIR,exist_ok=True); w=[]
    for task in TASKS:
        for n in SIZES:
            cfg=gen.make_config(task,70)
            tag="all" if n=="all" else f"ep{n}"
            slug=f"draw_{task}_gate_{tag}"
            cfg["dataset"]["data_dir"]=f"{DS}/{slug}"
            cfg["dataset"]["task_filter"]["include_task_slugs"]=[slug]
            cfg["train"]["num_steps"]=100000
            cfg["train"]["save_every"]=10000
            cfg["logging"]["out_dir"]=f"runs/square_gate/{task}_{tag}"
            cfg["logging"]["wandb"]["run_name"]=f"draw_{task}_gate_{tag}"
            p=os.path.join(CFG_DIR,f"{task}_{tag}.json"); json.dump(cfg,open(p,"w"),indent=2); w.append(os.path.basename(p))
    print(f"Wrote {len(w)} configs to {CFG_DIR}")
    for x in w: print("  ",x)
if __name__=="__main__": main()
