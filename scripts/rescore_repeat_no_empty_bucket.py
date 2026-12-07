"""Apply the requested scoring revision without modifying frozen rollout evidence."""
import argparse
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time

POLICY = 'physical_return_mass_no_empty_bucket_v1'


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def revised_episode(native, status, spec):
    if spec['version'] not in ('excavator_repeat_physical_mass_reference_v3',
                                'excavator_repeat_material_identity_reference_v4'):
        raise ValueError('Only physical-return mass evaluations can use this revision')
    revised = copy.deepcopy(status)
    changes = []
    for cycle in revised['repeat_cycles']:
        if cycle.get('failure_mode') != 'bucket_not_empty_after_return':
            continue
        if (not cycle.get('physical_cycle_completed') or not cycle.get('returned')
                or cycle['payload_particles'] < spec['min_payload_particles']
                or cycle['scooped_particles'] < spec['min_scooped_particles']
                or cycle['delivered_mass_kg'] < spec['minimum_per_cycle_kg']):
            raise ValueError('Residue-only failure contradicts its saved delivery/return evidence')
        changes.append({'cycle': cycle['cycle_index'] + 1,
                        'delivered_mass_kg': cycle['delivered_mass_kg'],
                        'retained_particles': cycle['retained_particles'],
                        'old_failure_mode': cycle['failure_mode']})
        cycle.update(success=True, failure_mode='none',
                     strict_success=cycle['payload_particles'] >= spec['strict_min_payload_particles'])
    completed = [c for c in revised['repeat_cycles'] if c.get('physical_cycle_completed')]
    successful = sum(bool(c['success']) for c in completed)
    all_cycles = len(completed) == spec['cycles'] and successful == spec['cycles']
    final_mass = revised['repeat_final_payload_mass_kg']
    retention = revised['repeat_deposit_retention_ratio']
    retained = (math.isfinite(final_mass)
                and final_mass >= revised['repeat_minimum_final_payload_kg']
                and retention is not None and math.isfinite(retention)
                and retention >= revised['repeat_minimum_retention_ratio'])
    collection_success = all_cycles and retained
    reason = ('none' if collection_success else
              'one_or_more_cycle_deliveries_failed' if len(completed) == spec['cycles'] and not all_cycles else
              'insufficient_final_mass_or_deposit_retention' if all_cycles else
              revised['repeat_failure_mode'])
    revised.update(repeat_cycles_successful=successful,
                   repeat_failed_completed_cycles=len(completed) - successful,
                   repeat_collection_success=collection_success,
                   repeat_strict_success=collection_success and all(c['strict_success'] for c in completed),
                   repeat_failure_mode=reason, repeat_success_policy=POLICY,
                   repeat_empty_bucket_required=False, success=collection_success,
                   task_completed_success_and_bucket_open=collection_success)
    if collection_success:
        revised['termination_reason'] = 'repeat_task_completed'
        revised['failure_mode'] = 'none'
    result = copy.deepcopy(native)
    result.update(successful_cycles=successful,
                  task_success=collection_success and native['model_action_audit'] == 'passed',
                  failure_mode=reason, scoring_policy=POLICY,
                  return_empty_bucket_required=False,
                  original_task_success=native['task_success'],
                  original_successful_cycles=native['successful_cycles'])
    if not changes and (result['task_success'] != native['task_success']
                        or successful != native['successful_cycles']):
        raise ValueError('Revision unexpectedly changed a result without a residue-only failure')
    if len(completed) != native['physical_returns']:
        raise ValueError('Saved physical-return counts disagree')
    return result, revised, changes


def wilson(successes, total):
    if not total:
        return [0., 1.]
    z = 1.959963984540054
    p = successes / total
    divisor = 1 + z * z / total
    center = (p + z * z / (2 * total)) / divisor
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / divisor
    return [max(0., center - radius), min(1., center + radius)]


def update_group(group):
    source, destination = Path(group['summary']), Path(group['output'])
    source_bytes = source.read_bytes()
    summary = json.loads(source_bytes)
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    rows, corrections = [], []
    for native in summary['episodes']:
        folder = Path(native['status_file']).parent
        if read(folder / 'repeat_audit.json')['status'] != 'passed':
            raise ValueError('Source numeric audit did not pass')
        spec = read(folder / 'repeat_task_spec.json')
        status = read(folder / 'episode_status.json')
        result, revised, changes = revised_episode(native, status, spec)
        target = destination / 'episodes' / f'scene_{native["source_export_episode"]:04d}'
        evidence = {'policy': POLICY, 'native_status_file': str(folder / 'episode_status.json'),
                    'native_status_sha256': digest(folder / 'episode_status.json'),
                    'native_spec_sha256': digest(folder / 'repeat_task_spec.json'),
                    'native_numeric_audit': str(folder / 'repeat_audit.json'),
                    'native_model_action_audit': native['model_action_audit'],
                    'changes': changes, 'trajectory_and_video_reused': True,
                    'physical_cycles_and_action_count_unchanged': True}
        revised['scoring_revision'] = evidence
        result.update(status_file=str(target / 'episode_status.json'),
                      native_status_file=str(folder / 'episode_status.json'),
                      scoring_revision_file=str(target / 'scoring_revision.json'))
        effective_spec = {**spec, 'return_empty_bucket_required': False, 'success_policy': POLICY}
        effective_spec.pop('return_empty_bucket_particles', None)
        write(target / 'episode_status.json', revised)
        write(target / 'repeat_task_spec.json', effective_spec)
        write(target / 'scoring_revision.json', evidence)
        write(target / 'result.json', result)
        rows.append(result)
        if changes:
            corrections.append({'scene': native['source_export_episode'], 'cycles': changes})
    count = len(rows)
    successes = sum(row['task_success'] for row in rows)
    result = {**summary, 'scoring_policy': POLICY, 'return_empty_bucket_required': False,
              'source_summary': str(source), 'source_summary_sha256': source_hash,
              'completed_episodes': count, 'successful_episodes': successes,
              'partial_success_rate': successes / count if count else None,
              'complete_test_success_rate': successes / count if count == summary['requested_episodes'] else None,
              'successful_cycles': sum(row['successful_cycles'] for row in rows), 'episodes': rows,
              'residue_only_cycles_reclassified': sum(len(c['cycles']) for c in corrections),
              'corrections': corrections}
    for key in ('confidence_interval_95_wilson', 'success_rate_95_wilson'):
        if key in result:
            result[key] = wilson(successes, count)
    if group.get('live'):
        result['status'] = 'completed' if count == summary['requested_episodes'] else 'running'
    write(destination / 'summary.json', result)
    write(source.parent / 'scoring_policy.json', {
        'active_success_policy': POLICY, 'return_empty_bucket_required': False,
        'canonical_summary': str(destination / 'summary.json'),
        'frozen_native_summary': str(source),
        'note': 'Frozen native evidence remains unchanged; this version applies the user-requested scoring rule.'})
    return {'group': group['name'], 'completed_episodes': count,
            'successful_episodes': successes, 'physical_returns': result['physical_returns'],
            'successful_cycles': result['successful_cycles'],
            'residue_only_cycles_reclassified': result['residue_only_cycles_reclassified'],
            'canonical_summary': str(destination / 'summary.json'),
            'source_summary_sha256': source_hash}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    plan = read(args.plan)
    output = args.plan.parent
    lock = (output / 'watcher.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cached = {}
    try:
        while True:
            for group in plan['groups']:
                current = digest(group['summary'])
                if cached.get(group['name'], {}).get('source_summary_sha256') != current:
                    cached[group['name']] = update_group(group)
            done = (not args.watch or
                    cached[plan['live_group']]['completed_episodes'] == 40
                    and Path(plan['live_completion']).exists())
            write(output / 'status.json', {
                'status': 'completed' if done else 'watching', 'controller_pid': os.getpid(),
                'updated_utc': datetime.now(timezone.utc).isoformat(), 'scoring_policy': POLICY,
                'return_empty_bucket_required': False,
                'groups': list(cached.values()), 'raw_evidence_preserved': True})
            if done:
                return
            time.sleep(15)
    except BaseException as exc:
        write(output / 'status.json', {'status': 'failed', 'controller_pid': os.getpid(),
              'error': f'{type(exc).__name__}: {exc}', 'scoring_policy': POLICY})
        raise


if __name__ == '__main__':
    main()
