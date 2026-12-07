"""Prepare immutable new100 controls and the shared 70/10/20 experiment."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'ExcavatorVLA-vlm')]
from success_eval_runtime import atomic_json


def prepare(output):
    from excavator_vlm.data.contract import audit_dataset, make_split, validate_split, file_hash
    from excavator_vlm.policies.pi05.dataset import training_stats
    from prepare_act_control_repair import build
    from smolvla_history import history_spec
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    prepared = output / 'prepared'
    prepared.mkdir(exist_ok=False)
    source = (ROOT / 'data/repeat_new/export_repeat').resolve()
    atomic_json(output / 'status.json', dict(status='preparing', phase='auditing_new100', model='smolvla'))
    audit, frames = audit_dataset(source, 10)
    if (audit['episodes'], audit['frames']) != (100, 246615):
        raise ValueError('New100 publication changed; do not silently use different source data')
    receipts = {}
    signatures = set()
    for path in (source.parent / 'raw').glob('run_*/episode_*/export.json'):
        receipt = json.loads(path.read_text())
        if not receipt.get('validated') or Path(receipt['export_dir']).resolve() != source:
            continue
        eid = int(receipt['export_episode_index'])
        meta = json.loads(path.with_name('meta.json').read_text())
        signature = meta['scene_randomization']['applied']['scene_signature']
        if eid in receipts or signature in signatures:
            raise ValueError('Duplicate parent or scene identity requires a grouped split')
        receipts[eid] = str(path.resolve())
        signatures.add(signature)
    if sorted(receipts) != list(range(100)):
        raise ValueError('Missing or duplicate validated new100 parent receipts')
    split = make_split(frames, audit['fingerprint'], 1000)
    extra = set(map(int, np.random.default_rng(1001).choice(split['train'], 10, replace=False)))
    split['train'] = sorted(set(split['train']) - extra)
    split['test'] = sorted(set(split['test']) | extra)
    split['method'] = 'episode_disjoint_70_10_20_seeded'
    validate_split(split, range(100), audit['fingerprint'])
    atomic_json(prepared / 'source_split_manifest.json', split)
    atomic_json(prepared / 'source_audit.json', audit)
    atomic_json(prepared / 'source_receipts.json', receipts)
    dataset = build(source, output / 'control_repair', prepared / 'source_split_manifest.json',
                    expected_episodes=100, expected_frames=246615, raw_root=source.parent / 'raw')
    audit, frames = audit_dataset(dataset, 10)
    split = json.loads((dataset / 'split_manifest.json').read_text())
    selected = frames[frames.episode_index.isin(split['train'])]
    cycles = selected['observation.scoop_index'].to_numpy(dtype=np.int64)
    if not np.isin(cycles, np.arange(10)).all():
        raise ValueError('Sampling must use recorded zero-based cycle IDs 0..9')
    weights = np.where(cycles >= 5, 2., 1.).astype(np.float64)
    anchors = selected['index'].to_numpy(dtype=np.int64)
    np.save(prepared / 'sampling_weights.npy', weights, allow_pickle=False)
    np.save(prepared / 'sampling_anchor_indices.npy', anchors, allow_pickle=False)
    stats = training_stats(frames, split['train'])
    atomic_json(prepared / 'split_manifest.json', split)
    atomic_json(prepared / 'normalization_stats.json', stats)
    sampling = dict(kind='recorded_cycle_weighted_v1',
        weights_file=str(prepared / 'sampling_weights.npy'),
        anchors_file=str(prepared / 'sampling_anchor_indices.npy'),
        weights_sha256=file_hash(prepared / 'sampling_weights.npy'),
        anchors_sha256=file_hash(prepared / 'sampling_anchor_indices.npy'),
        feature='observation.scoop_index', early_weight=1., late_weight=2.,
        recovery_multiplier=1., replacement=True)
    provenance = dict(adapter='excavator_smolvla_visual_state_history_v2', dataset=str(dataset),
        dataset_fingerprint=audit['fingerprint'], source_fingerprint=split['dataset_fingerprint'],
        action_contract=audit['action_contract'], collection_backend=audit['collection_backend'],
        split_manifest=split, training_episodes=split['train'],
        normalization_stats_sha256=file_hash(prepared / 'normalization_stats.json'),
        split_sha256=file_hash(prepared / 'split_manifest.json'),
        observation_history=history_spec(state_history=True), training_sampling=sampling,
        batch_contract=dict(world_size=2, batch_size=16, accumulation=1,
                            micro_batch_size=16, global_effective_batch=32),
        labels='sampled_command_target_difference_v1; causal previous actions rebuilt',
        normalization='MEAN_STD fitted on the 70 training parents only')
    # The original source fingerprint is independent of the repaired candidate.
    provenance['source_fingerprint'] = json.loads((dataset / 'meta/info.json').read_text())['relabel']['source_fingerprint']
    atomic_json(prepared / 'training_provenance.json', provenance)
    counts = {name: int(frames.episode_index.isin(split[name]).sum())
              for name in ('train', 'validation', 'test')}
    report = dict(audit, dataset=str(dataset), split_counts={k: len(split[k]) for k in counts},
        split_frame_counts=counts, history=history_spec(state_history=True),
        source_unchanged=True, training_sampling=sampling,
        train_early_frames=int((cycles < 5).sum()), train_late_frames=int((cycles >= 5).sum()),
        expected_late_sampling_fraction=float(weights[cycles >= 5].sum() / weights.sum()),
        nominal_optimizer_updates=20000, nominal_global_batch=32,
        total_training_window_draws=640000, equivalent_epochs=640000 / len(selected),
        control_replay_gate_status='pending')
    atomic_json(prepared / 'dataset_audit.json', report)
    base = ROOT / 'outputs/experiments/smolvla_pi05_repaired_history40k_20261124_01/smolvla/training_config.yaml'
    config = yaml.safe_load(base.read_text())
    config.update(steps=20000, batch_size=16, save_freq=10000,
                  output_dir=str(output / 'smolvla/train'),
                  job_name='smolvla_new100_late2x_20k', prepared_data=str(prepared),
                  training_sampling=sampling)
    config['dataset'].update(root=str(dataset), episodes=None)
    config['policy']['scheduler_decay_steps'] = 20000
    config['launcher'].update(output_root=str(output), micro_batch_size=16)
    config['launcher'].pop('cuda_memory_limit_gib', None)
    (output / 'smolvla').mkdir(exist_ok=True)
    (output / 'smolvla/training_config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    atomic_json(output / 'status.json', dict(status='prepared', model='smolvla',
        phase='waiting_for_three_control_replay_gates', training_started=False,
        dataset=str(dataset), split_counts=report['split_counts'],
        split_frame_counts=counts, equivalent_epochs=report['equivalent_epochs'],
        target_steps=20000, global_effective_batch=32,
        recovery_multiplier=1., expected_late_sampling_fraction=report['expected_late_sampling_fraction']))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    prepare(parser.parse_args().output)
