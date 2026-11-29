"""Shared checks for the selected 40-demo handoff."""
import json,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SPEC=json.loads((HERE/'experiment.json').read_text())
RUNS=ROOT/SPEC['run_root']
def config_path(group,seed):
    return HERE/f'seed{seed}.json'
def release():
    return json.loads(subprocess.check_output(['gh','api',f"repos/{SPEC['repo']}/releases/tags/{SPEC['model_release_tag']}"],text=True))
def check_existing_assets(remote):
    allowed={f"{SPEC['asset_prefix']}_seed{s}"+suffix for s in SPEC['seeds'] for suffix in ['_ckpt_final.pt','.json']}
    assert {a['name'] for a in remote['assets']} <= allowed,'Unexpected release assets'
def validate_new(group,seed):
    from publish_results import validate_seed
    return validate_seed(seed)
