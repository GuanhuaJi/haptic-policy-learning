"""Training configs for the haptic_with_shade baselines, from the configs of the deployed policies.

Template: tools/lampshade_force_window_training/configs/haptic_fw64_state_absolute/seed{0,1,2}.json (the lampshade
haptic fw64 state absolute policies deployed 2026-11-09, 29/30). Changed: dataset.data_dir -> the dataset made by
tools/lamp_four_conditions_6seeds_training/prepare_data.py (same converter and options), logging.out_dir and
wandb run_name. Everything else (features, model, algo, train, seed) is the template's.
Reps: fm_raw = the original flow-matching policy; asat_fm / beast_fm = the same flow-matching policy on spline control points; bin / beast / asat / fast / acodec2 / oat =
discrete AR token policies (asat/train_token_policy.py). Writes asat/configs/<group>/<rep>/seed<s>.json.
"""
import copy
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GROUP = "haptic_with_shade"
TEMPLATE = ROOT / "tools/lampshade_force_window_training/configs/haptic_fw64_state_absolute"
DATA_DIR = "datasets/lamp_four_conditions_state20_fw64/haptic_with_shade"
REPS = ["fm_raw", "asat_fm", "beast_fm", "bin", "beast", "asat", "fast", "acodec2", "oat"]
SEEDS = [0, 1, 2]

for s in SEEDS:
    tpl = json.loads((TEMPLATE / f"seed{s}.json").read_text())
    assert tpl["seed"] == s and tpl["model"]["policy_head_type"] == "transformer"
    for rep in REPS:
        c = copy.deepcopy(tpl)
        c["dataset"]["data_dir"] = DATA_DIR
        c["logging"]["out_dir"] = f"runs/asat_policies/{GROUP}/{rep}/seed{s}"
        c["logging"]["wandb"]["run_name"] = f"asat_{GROUP}_{rep}_seed{s}"
        p = HERE / "configs" / GROUP / rep / f"seed{s}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(c, indent=2) + "\n")
        print(p.relative_to(ROOT))
