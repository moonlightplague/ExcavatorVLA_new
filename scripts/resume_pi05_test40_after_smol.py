"""Finish the remaining PI05 40k test40 after the current SmolVLA test20.

Preserve completed policy failures, the original scene/seed/score contract and
videos. Use only the previously verified Scene79 footprint repair for that scene.
Never schedule the paused SmolVLA test40 job.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import time


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def dependency_complete(status, summary):
    return (status.get('status') == 'completed' and summary.get('status') == 'completed'
            and summary.get('completed_episodes') == 20 and summary.get('requested_episodes') == 20)


def load_native(output):
    source = output / 'frozen_sources/scripts/eval_repaired_history40_test.py'
    spec = importlib.util.spec_from_file_location('pi05_remaining_frozen_controller', source)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    return native


def effective_scene(scene, repair):
    selected = copy.deepcopy(scene)
    if selected['source_export_episode'] == 79:
        selected.update(reference=repair['reference'], reference_sha256=repair['reference_sha256'])
    return selected


def controller_class(native, output, control, plan):
    repair = native.read(output / 'scene79_initialization_repair_20261128/manifest.json')
    repair_snapshot = native.read(output / 'scene79_initialization_repair_20261128/source_snapshot.json')
    original_command = native.command

    def command(output_arg, manifest, model, scene, attempt, gpu):
        if model != 'pi05':
            raise ValueError('This continuation is authorized only for PI05')
        if scene['source_export_episode'] != 79:
            return original_command(output_arg, manifest, model, scene, attempt, gpu)
        runtime = dict(manifest, frozen_root=repair['frozen_root'])
        return ['/usr/bin/env', 'EXCAVATOR_PROJECT_ROOT=' +
                str(Path(repair['frozen_root']) / 'ExcavatorVLA-smolvla'),
                *original_command(output_arg, runtime, model, scene, attempt, gpu)]

    native.command = command

    class PiOnly(native.Controller):
        def __init__(self):
            super().__init__(output)
            self.manifest['scenes'] = [effective_scene(s, repair) for s in self.manifest['scenes']]
            self.baseline_attempts = plan['baseline_attempt_counts']
            self.original_smol_summary = native.read(output / 'jobs/smolvla/summary.json')
            self.errors = [e for e in native.read(control / 'before_resume_status.json').get(
                'infrastructure_errors', []) if e.get('policy') == 'pi05']
            self.journaled_native_errors = set()
            # A completed native outcome without a saved verification is audited,
            # never relaunched just because the controller was interrupted.
            for scene in self.manifest['scenes']:
                key = ('pi05', scene['source_export_episode'])
                if key in self.completed:
                    continue
                for attempt in sorted((output / 'jobs/pi05' / f'scene_{key[1]:04d}').glob('attempt_*')):
                    row = read(attempt / 'evaluation/episodes/episode_0001/episode_status.json', {})
                    if row.get('status') == 'completed':
                        try:
                            self.completed[key] = native.verify_attempt(output, self.manifest, 'pi05', scene, attempt)
                        except Exception as exc:
                            self.exhausted.add(key)
                            self.journaled_native_errors.add(key)
                            self.errors.append(dict(policy='pi05', source_export_episode=key[1],
                                attempt=str(attempt), error=f'Completed outcome needs audit repair: {exc}'))

        def verify_sources(self):
            super().verify_sources()
            for name, expected in repair_snapshot['files'].items():
                if native.digest(Path(repair['frozen_root']) / name) != expected:
                    raise ValueError('Scene79 repaired source changed: ' + name)
            if native.digest(repair['reference']) != repair['reference_sha256']:
                raise ValueError('Scene79 repaired reference changed')
            for path, expected in plan['preserved_result_sha256'].items():
                if native.digest(path) != expected:
                    raise ValueError('A previously completed PI05 result changed')

        def pending(self):
            remaining = []
            for scene in self.manifest['scenes']:
                eid = scene['source_export_episode']
                key = ('pi05', eid)
                if key in self.completed or key in self.claimed:
                    continue
                parent = output / 'jobs/pi05' / f'scene_{eid:04d}'
                attempts = sorted(parent.glob('attempt_*'))
                complete = [p for p in attempts if read(
                    p / 'evaluation/episodes/episode_0001/episode_status.json', {}).get('status') == 'completed']
                if complete:
                    self.exhausted.add(key)
                    if key not in self.journaled_native_errors:
                        self.journaled_native_errors.add(key)
                        self.errors.append(dict(policy='pi05', source_export_episode=eid,
                            error='Completed native outcome is not repeated; inspect its verification error'))
                    continue
                fresh = len(attempts) - self.baseline_attempts.get(str(eid), 0)
                if fresh >= 2:
                    self.exhausted.add(key)
                    continue
                # An old user-interrupted attempt must not consume the two new
                # infrastructure attempts (notably Scene24/attempt_01).
                self.exhausted.discard(key)
                remaining.append(('pi05', scene))
            return remaining

        def publish(self):
            from eval_smolvla_repeat40 import wilson
            with self.guard:
                rows = [self.completed[('pi05', s['source_export_episode'])] for s in self.manifest['scenes']
                        if ('pi05', s['source_export_episode']) in self.completed]
                successes, count = sum(r['task_success'] for r in rows), len(rows)
                complete = count == 40
                summary = dict(policy='pi05', checkpoint_step=40000, requested_episodes=40,
                    completed_episodes=count, successful_episodes=successes,
                    partial_success_rate=successes/count if count else None,
                    complete_test_success_rate=successes/40 if complete else None,
                    confidence_interval_95_wilson=wilson(successes,count),
                    physical_returns=sum(r['physical_returns'] for r in rows),
                    successful_cycles=sum(r['successful_cycles'] for r in rows),
                    model_action_audit_failures=sum(r['model_action_audit'] != 'passed' for r in rows), episodes=rows)
                native.write(output / 'jobs/pi05/summary.json', summary)
                active = {}
                for gpu, job in self.active.items():
                    active[gpu] = {k:v for k,v in job.items() if k != 'process'}
                    active[gpu]['progress'] = read(Path(job['attempt']) /
                        'evaluation/workers/worker_00/progress.json', {})
                pending = self.pending()
                state = 'completed' if complete else 'stopped' if self.stop.is_set() else (
                    'needs_attention' if self.exhausted and not pending and not self.active else
                    'running' if self.active else 'waiting_for_gpu_memory')
                smol = {k:v for k,v in self.original_smol_summary.items() if k != 'episodes'}
                progress = dict(status=state, phase='pi05_completed' if complete else 'pi05_evaluation',
                    controller_pid=os.getpid(), updated_utc=native.now(), target_policy='pi05',
                    checkpoint_step=40000, requested_episodes=40, completed_episodes=count,
                    remaining_episodes=40-count, active=active, waiting=self.waiting,
                    pi05={k:v for k,v in summary.items() if k != 'episodes'},
                    preserved_completed_episodes=len(plan['already_completed']),
                    fresh_episodes_completed=count-len(plan['already_completed']),
                    infrastructure_errors=self.errors, model_failures_retried=False,
                    smolvla_evaluation_remains_paused=True, maximum_actions=5000,
                    stop_after_physical_returns=10, replan_interval=3, maximum_parallel_workers=2)
                native.write(control / 'status.json', progress)
                native.write(control / 'summary.json', summary)
                paired = dict(progress, status='pi05_completed_smolvla_paused' if complete else state,
                    phase='pi05_completed_smolvla_paused' if complete else 'pi05_only_evaluation',
                    requested_rollouts=80, completed_rollouts=count+smol['completed_episodes'],
                    models={'pi05':progress['pi05'], 'smolvla':smol},
                    maximum_actions_per_episode=5000, final_rates_available=False,
                    pi05_final_rate_available=complete, continuation_control=str(control))
                native.write(output / 'status.json', paired)
                native.write(output / 'summary.json', paired)
                if complete:
                    native.write(output / 'pi05_completion.json', summary)
                    native.write(control / 'completion.json', progress)
                return progress

        def run(self):
            self.verify_sources()
            self.publish()
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(self.worker, gpu, 'pi05') for gpu in ('0', '1')]
                for future in futures:
                    future.result()
            result = self.publish()
            if result['status'] != 'completed':
                raise RuntimeError('PI05 test40 is incomplete; inspect continuation status and infrastructure errors')

    return PiOnly


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--after', type=Path, required=True)
    args = parser.parse_args()
    output, control, after = args.output.resolve(), args.control.resolve(), args.after.resolve()
    native = load_native(output)
    plan = native.read(control / 'plan.json')
    lock = (control / 'queue.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    controller = None
    state = dict(status='queued', phase='waiting_for_smolvla_test20', controller_pid=os.getpid(),
        checkpoint_step=40000, target_policy='pi05', requested_episodes=40,
        already_completed=plan['already_completed'], remaining_scene_ids=plan['remaining_scene_ids'],
        remaining_episodes=len(plan['remaining_scene_ids']), dependency=str(after),
        parallel_workers=2, workers_per_gpu=1, smolvla_evaluation_remains_paused=True)
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'Signal {signum}')
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupted)
    try:
        while True:
            dependency = read(after / 'status.json', {})
            summary = read(after / 'execute_3/summary.json', {})
            state.update(updated_utc=native.now(), dependency_status=dependency.get('status'),
                dependency_completed_episodes=summary.get('completed_episodes',0),
                dependency_requested_episodes=20)
            native.write(control / 'status.json', state)
            if dependency_complete(dependency, summary):
                break
            time.sleep(15)
        if digest(control / 'controller_source.py') != plan['controller_sha256']:
            raise ValueError('Queued continuation controller changed')
        if digest(plan['checkpoint'] + '/model.safetensors') != plan['checkpoint_sha256']:
            raise ValueError('PI05 checkpoint changed')
        if digest(output / 'manifest.json') != plan['original_manifest_sha256']:
            raise ValueError('Original test40 manifest changed')
        for path, expected in plan['preserved_result_sha256'].items():
            if digest(path) != expected:
                raise ValueError('A preserved completed result changed')
        native.write(control / 'before_resume_status.json', native.read(output / 'status.json'))
        controller = controller_class(native, output, control, plan)()
        controller.run()
    except BaseException as exc:
        current = read(control / 'status.json', state)
        current.update(status='stopped' if isinstance(exc, KeyboardInterrupt) else 'failed',
            error=f'{type(exc).__name__}: {exc}', updated_utc=native.now())
        native.write(control / 'status.json', current)
        if controller is not None:
            controller.interrupted(signal.SIGTERM, None)
        raise
    finally:
        if controller is not None:
            controller.lock.close()


if __name__ == '__main__':
    main()
