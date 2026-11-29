#!/usr/bin/env python3
"""Publish one fully validated three-seed group to the existing result release."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess

import torch

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'runs/lampshade_force_window'
HANDOFF = ROOT / 'tools/lampshade_force_window_training'
spec = importlib.util.spec_from_file_location('original_publisher', HANDOFF / 'publish_results.py')
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
MANIFEST = original.MANIFEST


def asset_names(group):
    return [f"lampshade_{group['id']}_seed{seed}{suffix}"
            for seed in MANIFEST['seeds'] for suffix in ('_ckpt_final.pt', '.json')]


def validate(group, seeds=None):
    pairs = []
    seeds = MANIFEST['seeds'] if seeds is None else seeds
    for seed in seeds:
        expected = original.load_run_config(HANDOFF / 'configs' / group['id'] / f'seed{seed}.json').to_json_dict()
        run = ROOT / expected['logging']['out_dir']
        resolved_path = run / 'run_config.resolved.json'
        resolved = original.load_run_config(resolved_path).to_json_dict()
        assert original.comparable(resolved) == original.comparable(expected), f'Config mismatch: {run}'
        assert resolved['seed'] == seed and resolved['train']['num_steps'] == MANIFEST['steps']
        checkpoint_path = run / 'checkpoints/ckpt_final.pt'
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        assert checkpoint['step'] == MANIFEST['steps'], f'Incomplete final: {run}'
        assert checkpoint['run_config'] == resolved, f'Checkpoint/config mismatch: {run}'
        assert checkpoint['model_state_dict'] and checkpoint['processor_stats']
        assert all(torch.isfinite(t).all().item() for t in checkpoint['model_state_dict'].values()
                   if torch.is_floating_point(t)), f'Nonfinite weights: {run}'
        del checkpoint
        stem = f"lampshade_{group['id']}_seed{seed}"
        pairs.extend([(checkpoint_path, stem + '_ckpt_final.pt'), (resolved_path, stem + '.json')])
        print(f"Verified {group['id']} seed{seed}: 100000 steps, exact config, finite weights", flush=True)
    assert len(pairs) == 2 * len(seeds)
    return pairs


def file_info(path):
    return {'size': path.stat().st_size, 'digest': 'sha256:' + original.digest(path)}


def assert_matches(remote, expected, name):
    assert all(remote.get(key) == value for key, value in expected.items()), f'Conflicting remote asset: {name}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', required=True, choices=[g['id'] for g in MANIFEST['groups']])
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--seed', type=int, choices=MANIFEST['seeds'], help='Validate one seed only; requires --check-only')
    args = parser.parse_args()
    if args.seed is not None and not args.check_only:
        parser.error('--seed requires --check-only; publication always includes all three seeds')
    assert Path.cwd().resolve() == ROOT, 'Run from repository root'
    commit = (RUNS / 'training_commit.txt').read_text().strip()
    assert original.re.fullmatch(r'[0-9a-f]{40}', commit), 'Missing training commit'
    group = next(g for g in MANIFEST['groups'] if g['id'] == args.group)
    pairs = validate(group, None if args.seed is None else [args.seed])
    if args.check_only:
        print(f"Local group validation passed: {args.group}", flush=True)
        return

    staging = RUNS / 'release_assets'
    staging.mkdir(exist_ok=True)
    allowed = {name for g in MANIFEST['groups'] for name in asset_names(g)}
    assert not {p.name for p in staging.iterdir()} - allowed, 'Unexpected staged assets'
    local = {}
    for source, name in pairs:
        source_info = file_info(source)
        target = staging / name
        if target.exists():
            assert file_info(target) == source_info, f'Conflicting staged asset: {target}'
        else:
            shutil.copy2(source, target)
            assert file_info(target) == source_info, f'Staging copy verification failed: {target}'
        local[name] = source_info

    repo, tag = MANIFEST['repo'], MANIFEST['model_release_tag']
    endpoint = f'repos/{repo}/releases/tags/{tag}'
    release = original.gh_json('api', endpoint)
    assert not release['draft'], 'Expected existing visible release'
    remote = {a['name']: a for a in release['assets']}
    assert not remote.keys() - allowed, 'Unexpected remote assets'
    # Every previously uploaded asset must still match its retained local staging file.
    for name, asset in remote.items():
        assert (staging / name).is_file(), f'No local evidence for existing remote asset: {name}'
        local.setdefault(name, file_info(staging / name))
        assert_matches(asset, local[name], name)
    missing = [str(staging / name) for _, name in pairs if name not in remote]
    if missing:
        subprocess.run(['gh', 'release', 'upload', tag, *missing, '--repo', repo], check=True)

    verified = original.gh_json('api', endpoint)
    uploaded = {a['name']: a for a in verified['assets']}
    assert uploaded.keys() == local.keys(), 'Unexpected or missing assets after group upload'
    for name, info in local.items():
        assert_matches(uploaded[name], info, name)
    completed = [g for g in MANIFEST['groups'] if set(asset_names(g)) <= uploaded.keys()]
    assert group in completed
    model_count = 3 * len(completed)
    status = 'complete' if model_count == 12 else 'in progress'
    helper_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    notes = [f'# FANUC85 lampshade: {model_count}/12 final policies uploaded', '',
             f'Publication status: **{status}**. Only completed groups appear as uploaded below; remaining groups are pending.',
             f'Training commit: `{commit}`. Each uploaded model trained from scratch for 100,000 steps.', '',
             '| Group | Source | Raw force frames | State input | Pose actions | Train / val episodes | Uploaded seeds |',
             '| --- | --- | ---: | --- | --- | --- | --- |']
    for g in MANIFEST['groups']:
        seeds = '0, 1, 2 (complete)' if g in completed else 'pending'
        notes.append(f"| {g['id']} | {g['source']} | {g['force_window']} | {g['use_state']} | {g['action_mode']} | {g['expected_train_episodes']} / {g['expected_val_episodes']} | {seeds} |")
    notes.extend(['', 'All uploaded checkpoints and matching resolved configs passed step, seed, exact config and finite-weight validation. GitHub asset sizes and SHA-256 digests were verified; earlier uploaded groups were preserved.', '',
                  'Both cameras and measured force/torque enabled. 10 Hz actions, chunk 16, batch 16, frozen DINOv2-small, LR 1e-4, AMP. Each source supplies exactly 50 successful demonstrations. State-enabled models use 20-frame LSTM history; 64/256 causal raw force frames cover approximately 0.5/2 seconds.',
                  'Delta XYZ is target minus measured position; delta yaw is relative to the previous kept command. Gripper targets remain absolute.', '',
                  f"Mirrored data: https://github.com/{repo}/releases/tag/{MANIFEST['data_release_tag']}", 'Original data sources:'])
    for source in MANIFEST['sources'].values():
        notes.extend([f"- {source['source_release']}", f"  Archive SHA-256: `{source['archive_sha256']}`"])
    notes.extend(['', 'Offline validation metrics are not physical robot rollout success rates. The fixed release tag is unchanged; earlier model releases remain separate.', '',
                  f'Incremental publication helper SHA-256: `{helper_sha}` (separate from training code commit).', '',
                  '## Uploaded asset SHA-256', ''])
    notes.extend(f"- `{name}`: `{info['digest'][7:]}`" for name, info in sorted(local.items()))
    notes_path = RUNS / 'release_notes_incremental.md'
    notes_path.write_text('\n'.join(notes) + '\n')
    title = f'FANUC85 lampshade: {model_count}/12 models at 100K ({status})'
    subprocess.run(['gh', 'release', 'edit', tag, '--repo', repo, '--prerelease=false', '--latest=false',
                    '--title', title, '--notes-file', str(notes_path)], check=True)
    final = original.gh_json('api', endpoint)
    assert not final['draft'] and not final['prerelease'] and final['name'] == title
    assert final['body'].strip() == notes_path.read_text().strip(), 'Release notes verification failed'
    assert {a['name']: (a['size'], a['digest']) for a in final['assets']} == {
        name: (info['size'], info['digest']) for name, info in local.items()}
    record = {'group': args.group, 'uploaded_models': model_count, 'training_commit': commit,
              'helper_sha256': helper_sha, 'verified_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'assets': local, 'release_id': final['id']}
    (RUNS / f'publication_{args.group}.json').write_text(json.dumps(record, indent=2) + '\n')
    print(f"Published and verified {args.group}; release progress {model_count}/12", flush=True)


if __name__ == '__main__':
    main()
