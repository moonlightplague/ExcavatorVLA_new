"""Evaluate a verified SmolVLA milestone on matched test20 with four GPU workers.

Two independent simulator/policy processes per GPU, isolated writable caches,
full videos, and no retries of completed policy outcomes.
"""
from __future__ import annotations

import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'ExcavatorVLA-vlm'),
                str(ROOT / 'ExcavatorVLA-smolvla'), str(ROOT)]
from eval_repaired_history40_test import digest, now, write, environment, verify_attempt


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def evaluation_command(manifest, scene, attempt, gpu, execute):
    if execute not in (3, 5):
        raise ValueError('Only the two requested execute intervals are allowed')
    return [manifest['policies']['smolvla']['python'], '-B', '-u',
        str(Path(manifest['frozen_root']) / 'scripts/eval_smolvla_success.py'),
        '--policy-type', 'smolvla', '--checkpoint', manifest['policies']['smolvla']['checkpoint'],
        '--dataset', manifest['dataset'], '--output', str(attempt / 'evaluation'),
        '--reference-episode', scene['reference'], '--episodes', '1', '--steps', '5000',
        '--repeat-cycles', '10', '--repeat-cycle-steps', '0', '--replan-interval', str(execute),
        '--seed', str(scene['policy_seed']), '--gpus', gpu, '--workers', '1',
        '--soil-backend', 'newton_mpm', '--cpu-threads', '8', '--video', '--preview-steps', '600',
        '--headless', '--fresh-simulator', '--render-every-physics-step', '--progress-interval', '15']


def slot_environment(output, manifest, slot):
    return dict(environment(output, manifest),
        EXCAVATOR_EVAL_CACHE=str(output / 'runtime_cache' / slot))


def can_launch(gpu, active, free_mib, maximum=2, minimum_free_mib=11000):
    same = [value for value in active.values() if value['gpu'] == gpu]
    if len(same) >= maximum:
        return False
    # Reserve startup memory even before model weights / Isaac allocations appear.
    pending = sum(value.get('phase') not in ('rollout', 'completed') for value in same)
    return free_mib - pending * minimum_free_mib >= minimum_free_mib


def configuration_check(output, manifest, execute):
    """Use the real evaluator parser and provenance path, suppressing GPU launch only."""
    from unittest.mock import patch
    scene = manifest['scenes'][0]
    attempt = output / 'preflight' / f'execute_{execute}'
    command = evaluation_command(manifest, scene, attempt, manifest['gpu_ids'][0], execute)
    spec = importlib.util.spec_from_file_location(f'replan_config_{execute}', command[3])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with patch.dict(os.environ, slot_environment(output, manifest, f'preflight_{execute}'), clear=True), \
            patch.object(sys, 'argv', command[3:]), \
            patch.object(module, 'resolve_gpu_ids', return_value=[manifest['gpu_ids'][0]]), \
            patch.object(module, 'run_workers', return_value=0):
        try:
            module.main()
        except SystemExit as exc:
            if exc.code:
                raise
    config = read(attempt / 'evaluation/config.json')
    if (config['checkpoint_step'] != manifest['checkpoint_step']
            or config['steps'] != 5000 or config['run_full_step_budget'] is not False
            or config['repeat_cycles'] != 10 or config['repeat_cycle_steps'] != 0
            or config['replan_interval'] != execute or config['execution_source'] != 'model'
            or config['action_limits_rad_s'] != [6., 2.5, 2.5, 20.]
            or config['action_transfer'] is not None
            or config['observation_history']['delta_indices'] != [-6, -3, 0]
            or config['supervisor'] or config['act_carry_guard']
            or config['expert_prefix_steps'] or config['replay_reference']):
        raise ValueError('Actual evaluator configuration differs from requested protocol')
    report = dict(status='passed', checkpoint_step=manifest['checkpoint_step'], predict_steps=10,
        execute_steps=execute, maximum_actions=5000, stop_after_physical_returns=10,
        reference_sha256=scene['reference_sha256'], seed=scene['policy_seed'],
        scope='Real evaluator configuration/provenance path; no scored rollout executed')
    write(output / 'preflight' / f'execute_{execute}_check.json', report)
    return report


class Queue:
    def __init__(self, experiment, output, project, *, checkpoint_step=20000,
                 execute_steps=(3, 5), matched_evaluation=None):
        self.experiment, self.output, self.project = experiment.resolve(), output.resolve(), project.resolve()
        self.step, self.order = checkpoint_step, tuple(execute_steps)
        self.matched_evaluation = Path(matched_evaluation).resolve() if matched_evaluation else None
        if (self.step not in (10000, 20000) or not self.order
                or len(set(self.order)) != len(self.order) or any(n not in (3, 5) for n in self.order)):
            raise ValueError('Select a retained10k/20k milestone and distinct execute intervals3/5')
        self.output.mkdir(parents=True, exist_ok=True)
        self.lock = (self.output / 'controller.lock').open('a')
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.lock.write(str(os.getpid())); self.lock.flush()
        self.snapshot = read(self.output / 'source_snapshot.json')
        if not self.snapshot:
            raise ValueError('Freeze evaluator/simulator sources before launching the queue')
        self.manifest = read(self.output / 'manifest.json')
        if self.manifest and (self.manifest['checkpoint_step'] != self.step
                or tuple(self.manifest['execute_steps_order']) != self.order):
            raise ValueError('Resume must preserve the checkpoint and requested execution groups')
        self.active = {}
        self.stopping = False
        self.maximum = {'0': 2, '1': 2}
        self.state = dict(status='running', phase='waiting_for_training', controller_pid=os.getpid(),
            started_utc=now(), training_experiment=str(self.experiment), order=list(self.order),
            predict_steps=10, checkpoint_step=self.step, requested_rollouts=20 * len(self.order),
            requested_episodes_per_group=20, gpu_ids=['0', '1'], requested_parallelism=4,
            maximum_parallelism_per_gpu=2, old_evaluations_remain_paused=True)
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, self.interrupt)

    def interrupt(self, signum, frame):
        self.stopping = True
        raise KeyboardInterrupt(f'Signal {signum}')

    def publish(self, phase=None, **extra):
        if phase is not None:
            self.state['phase'] = phase
        self.state.update(extra, updated_utc=now())
        self.state['active'] = {}
        for slot, value in self.active.items():
            progress = read(Path(value['attempt']) / 'evaluation/workers/worker_00/progress.json', {})
            value['phase'] = progress.get('phase', 'starting')
            self.state['active'][slot] = {k:v for k,v in value.items() if k != 'process'}
            self.state['active'][slot]['progress'] = progress
        write(self.output / 'status.json', self.state)

    def verify_sources(self):
        frozen = Path(self.snapshot['root'])
        for relative, expected in self.snapshot['files'].items():
            if digest(frozen / relative) != expected:
                raise ValueError(f'Frozen source changed: {relative}')

    def wait_training(self):
        while True:
            status = read(self.experiment / 'status.json', {})
            progress = read(self.experiment / 'smolvla/train/progress.json', {})
            self.publish('waiting_for_training', training_progress=progress)
            if status.get('status') in ('failed', 'stopped'):
                raise RuntimeError(f'Training is {status["status"]}; evaluation remains stopped')
            final = read(self.experiment / f'smolvla/checkpoint_check_{self.step:06d}.json', {})
            if (status.get('status') == 'completed' and final.get('status') == 'passed'
                    and final.get('step') == self.step and progress.get('step', 0) >= self.step):
                return
            time.sleep(10)

    def prepare(self):
        from eval_smolvla_repeat40 import prepare as prepare_scenes
        from excavator_vlm.data.contract import audit_dataset, validate_split
        from excavator_vlm.data.control_repair import require_control_repair_gate
        from smolvla_history import validate_history, STATE_HISTORY_VERSION
        from safetensors import safe_open
        self.verify_sources()
        training_snapshot = read(self.experiment / 'runtime_snapshot/source_snapshot.json')
        physics_prefixes = ('ExcavatorVLA-smolvla/', 'ExcavatorVLA-isaac/', 'baseline/')
        matched = [name for name in training_snapshot['files'] if name.startswith(physics_prefixes)]
        if any(self.snapshot['files'].get(name) != training_snapshot['files'][name] for name in matched):
            raise ValueError('Evaluation physics/assets differ from the verified training replay snapshot')
        write(self.output / 'physics_snapshot_check.json', dict(status='passed', matched_files=len(matched),
            training_snapshot=str(self.experiment / 'runtime_snapshot/source_snapshot.json')))
        audit = read(self.experiment / 'prepared/dataset_audit.json')
        dataset = Path(audit['dataset'])
        live, frames = audit_dataset(dataset, 10)
        if live['fingerprint'] != audit['fingerprint']:
            raise ValueError('New100 publication changed since training')
        require_control_repair_gate(dataset, audit['fingerprint'])
        split = read(self.experiment / 'prepared/split_manifest.json')
        validate_split(split, frames.episode_index.unique(), audit['fingerprint'])
        if [len(split[k]) for k in ('train', 'validation', 'test')] != [70, 10, 20]:
            raise ValueError('Require the frozen new100 70/10/20 split')
        checkpoint = self.experiment / f'smolvla/train/checkpoints/step_{self.step}/pretrained_model'
        final = read(self.experiment / f'smolvla/checkpoint_check_{self.step:06d}.json')
        config = read(checkpoint / 'config.json')
        provenance = read(checkpoint / 'benchmark_provenance.json')
        history = validate_history(read(checkpoint / 'observation_history.json'))
        if (digest(checkpoint / 'model.safetensors') != final['weight_sha256']
                or read(checkpoint.parent / 'training_state/training_step.json')['step'] != self.step
                or provenance['dataset_fingerprint'] != audit['fingerprint']
                or provenance['split_manifest'] != split or provenance['training_episodes'] != split['train']
                or config['chunk_size'] != 10 or config['n_obs_steps'] != 3
                or history['version'] != STATE_HISTORY_VERSION or history['delta_indices'] != [-6, -3, 0]):
            raise ValueError('Checkpoint/split/history differs from the requested milestone')
        with safe_open(str(checkpoint / 'model.safetensors'), framework='pt', device='cpu') as tensors:
            if tensors.get_slice('model.state_proj.weight').get_shape()[1] != 96:
                raise ValueError('State history projection is missing')
        if self.manifest:
            if (self.manifest['policies']['smolvla']['weight_sha256'] != final['weight_sha256']
                    or self.manifest['frozen_split'] != split):
                raise ValueError('Existing evaluation manifest differs from the checkpoint/split')
        else:
            source = Path(read(dataset / 'meta/info.json')['relabel']['source'])
            shared = prepare_scenes(self.experiment, self.output / 'scene_setup',
                policy_type='smolvla', replan_interval=3, checkpoint=checkpoint, dataset=dataset,
                checkpoint_step=self.step, expected_episodes=100, expected_test_episodes=20,
                raw_root=source.parent / 'raw', recorded_footprint=True)
            self.manifest = dict(schema_version='smolvla_new100_replan3_vs5_test20_v1',
                created_utc=now(), project_root=str(self.project), training_experiment=str(self.experiment),
                frozen_root=self.snapshot['root'], dataset=str(dataset), dataset_fingerprint=audit['fingerprint'],
                checkpoint_step=self.step, action_contract=audit['action_contract'], frozen_split=split,
                policies={'smolvla':dict(python=str(self.project / '.venv-smolvla-history/bin/python'),
                    checkpoint=str(checkpoint), weight_sha256=final['weight_sha256'])},
                scenes=shared['scenes'], gpu_ids=['0', '1'], execute_steps_order=list(self.order), predict_steps=10,
                requested_episodes_per_group=20, requested_rollouts=20 * len(self.order), maximum_actions=5000,
                cycles_per_episode=10, control_hz=10, run_full_step_budget=False,
                pairing='Same checkpoint, recorded scene, seed, initial state, task goals, history and physics; only replan interval differs.',
                resource_policy='Two independent jobs per GPU; isolated slot caches; reduce concurrency only after OOM.',
                retry_policy='At most two infrastructure attempts; never repeat a completed policy outcome.',
                success=shared['success'], timeout=shared['timeout'], video_policy='Full 10 FPS MP4 for every requested rollout')
            write(self.output / 'manifest.json', self.manifest)
        if self.matched_evaluation:
            prior = read(self.matched_evaluation / 'manifest.json')
            previous_snapshot = read(self.matched_evaluation / 'source_snapshot.json')
            scene_identity = lambda rows: [(s['source_export_episode'], s['policy_seed'], s['reference_sha256']) for s in rows]
            source_names = [name for name in previous_snapshot['files']
                if name.startswith(physics_prefixes) or name in (
                    'scripts/eval_smolvla_success.py', 'scripts/smolvla_history.py',
                    'scripts/repeat_eval.py', 'scripts/repeat_mass_physical.py',
                    'scripts/success_eval_runtime.py', 'scripts/eval_video.py')]
            if (prior['dataset_fingerprint'] != self.manifest['dataset_fingerprint']
                    or scene_identity(prior['scenes']) != scene_identity(self.manifest['scenes'])
                    or any(previous_snapshot['files'][name] != self.snapshot['files'].get(name) for name in source_names)):
                raise ValueError('Scenes/seeds/reference bytes or evaluator/physics differ from the comparison run')
            write(self.output / 'matched_evaluation_check.json', dict(status='passed',
                prior_evaluation=str(self.matched_evaluation), prior_checkpoint_step=prior['checkpoint_step'],
                checkpoint_step=self.step, scenes=20, exact_seeds_and_references=True,
                matched_evaluator_and_physics_files=len(source_names)))
        for execute in self.order:
            arm = self.output / f'execute_{execute}'
            for folder in ('jobs/smolvla', 'videos/smolvla'):
                (arm / folder).mkdir(parents=True, exist_ok=True)
            write(arm / 'manifest.json', dict(self.manifest, replan_interval=execute))
            if read(self.output / 'preflight' / f'execute_{execute}_check.json', {}).get('status') != 'passed':
                configuration_check(self.output, self.manifest, execute)
        self.publish('prepared')

    def free_memory(self):
        result = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free',
            '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True)
        return {a.strip():int(b) for a,b in (row.split(',') for row in result.stdout.splitlines())}

    def summarize(self, arm, execute, completed, errors, exhausted):
        from eval_smolvla_repeat40 import wilson
        rows = [completed[s['source_export_episode']] for s in self.manifest['scenes']
                if s['source_export_episode'] in completed]
        successes = sum(row['task_success'] for row in rows)
        done = len(rows) == 20
        summary = dict(status='completed' if done else 'running', updated_utc=now(),
            checkpoint_step=self.step, predict_steps=10, execute_steps=execute,
            requested_episodes=20, completed_episodes=len(rows), successful_episodes=successes,
            partial_success_rate=successes / len(rows) if rows else None,
            complete_test_success_rate=successes / 20 if done else None,
            success_rate_95_wilson=wilson(successes, len(rows)),
            physical_returns=sum(row['physical_returns'] for row in rows),
            successful_cycles=sum(row['successful_cycles'] for row in rows),
            infrastructure_errors=errors, exhausted_infrastructure_parents=sorted(exhausted),
            model_failures_retried=False, episodes=rows)
        write(arm / 'summary.json', summary)
        self.state.setdefault('groups', {})[str(execute)] = {k:v for k,v in summary.items() if k != 'episodes'}
        return summary

    def run_arm(self, execute):
        import shutil
        self.verify_sources()
        arm = self.output / f'execute_{execute}'
        completed, exhausted, errors = {}, set(), []
        for scene in self.manifest['scenes']:
            eid = scene['source_export_episode']
            parent = arm / 'jobs/smolvla' / f'scene_{eid:04d}'
            saved = sorted(parent.glob('attempt_*/verified_result.json'))
            if len(saved) > 1:
                raise ValueError('A completed policy outcome was repeated')
            if saved:
                completed[eid] = read(saved[0])
            else:
                # On resume, verify a completed native episode without rerunning it.
                for attempt in sorted(parent.glob('attempt_*')):
                    status = read(attempt / 'evaluation/episodes/episode_0001/episode_status.json', {})
                    if status.get('status') == 'completed':
                        try:
                            completed[eid] = verify_attempt(arm, self.manifest, 'smolvla', scene,
                                attempt, expected_checkpoint_step=self.step)
                        except Exception as exc:
                            exhausted.add(eid)
                            errors.append(dict(source_export_episode=eid, attempt=str(attempt), error=str(exc)))
                    elif (attempt / 'controller_error.json').exists():
                        errors.append(read(attempt / 'controller_error.json'))
                if len(list(parent.glob('attempt_*'))) >= 2 and eid not in completed:
                    exhausted.add(eid)
        while True:
            for slot, value in list(self.active.items()):
                process, scene, attempt = value['process'], value['scene'], Path(value['attempt'])
                code = process.poll()
                if code is None:
                    continue
                eid = scene['source_export_episode']
                write(attempt / 'launch_result.json', dict(exit_code=code, finished_utc=now()))
                try:
                    if code:
                        raise RuntimeError(f'Evaluation launcher exited {code}')
                    config = read(attempt / 'evaluation/config.json')
                    if config['replan_interval'] != execute:
                        raise ValueError('Executed replan interval differs from group')
                    completed[eid] = verify_attempt(arm, self.manifest, 'smolvla', scene,
                        attempt, expected_checkpoint_step=self.step)
                    print(now(), 'execute', execute, 'scene', eid, 'completed',
                        'success', completed[eid]['task_success'], flush=True)
                except Exception as exc:
                    native = read(attempt / 'evaluation/episodes/episode_0001/episode_status.json', {})
                    error = dict(source_export_episode=eid, attempt=str(attempt), gpu=value['gpu'],
                        error=f'{type(exc).__name__}: {exc}', updated_utc=now())
                    write(attempt / 'controller_error.json', error)
                    errors.append(error)
                    log_text = '\n'.join(p.read_text(errors='replace')[-50000:] for p in attempt.rglob('*.log'))
                    if 'out of memory' in log_text.lower() or 'cuda_error_out_of_memory' in log_text.lower():
                        self.maximum[value['gpu']] = 1
                        self.state.setdefault('resource_adjustments', []).append(dict(gpu=value['gpu'],
                            reason='Observed OOM; remaining jobs use one concurrent process on this GPU', updated_utc=now()))
                    if native.get('status') == 'completed' or len(list(attempt.parent.glob('attempt_*'))) >= 2:
                        exhausted.add(eid)
                    print(now(), 'infrastructure_error', json.dumps(error), flush=True)
                finally:
                    self.active.pop(slot)
            claimed = {value['scene']['source_export_episode'] for value in self.active.values()}
            pending = [s for s in self.manifest['scenes'] if s['source_export_episode'] not in completed
                       and s['source_export_episode'] not in exhausted and s['source_export_episode'] not in claimed]
            free = self.free_memory()
            for gpu, index in (('0', 0), ('1', 0), ('0', 1), ('1', 1)):
                slot = f'gpu{gpu}_slot{index}'
                if not pending or slot in self.active or not can_launch(gpu, self.active,
                        free.get(gpu, 0), maximum=self.maximum[gpu]):
                    continue
                if shutil.disk_usage(self.output).free < 12 * 2**30:
                    raise RuntimeError('Less than12 GiB free for requested videos and traces')
                scene = pending.pop(0)
                eid = scene['source_export_episode']
                if digest(scene['reference']) != scene['reference_sha256']:
                    raise ValueError('Frozen scene instructions changed')
                parent = arm / 'jobs/smolvla' / f'scene_{eid:04d}'
                parent.mkdir(parents=True, exist_ok=True)
                attempt = parent / f'attempt_{len(list(parent.glob("attempt_*")))+1:02d}'
                attempt.mkdir()
                command = evaluation_command(self.manifest, scene, attempt, gpu, execute)
                write(attempt / 'launch.json', dict(command=command, started_utc=now(), slot=slot,
                    gpu=gpu, source_export_episode=eid, seed=scene['policy_seed'], execute_steps=execute))
                with (attempt / 'launch.log').open('x') as log:
                    process = subprocess.Popen(command, cwd=Path(self.manifest['frozen_root']),
                        env=slot_environment(self.output, self.manifest, slot), stdin=subprocess.DEVNULL,
                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                self.active[slot] = dict(process=process, pid=process.pid, gpu=gpu, scene=scene,
                    source_export_episode=eid, attempt=str(attempt), execute_steps=execute, phase='starting')
            summary = self.summarize(arm, execute, completed, errors, exhausted)
            self.publish(f'evaluating_execute_{execute}', execute_steps=execute,
                completed_rollouts=sum(g['completed_episodes'] for g in self.state.get('groups', {}).values()))
            if not pending and not self.active:
                if len(completed) != 20:
                    raise RuntimeError(f'Execute-{execute} group incomplete; inspect infrastructure errors')
                write(arm / 'completion.json', summary)
                return summary
            time.sleep(10)

    def comparison(self):
        arms = {execute:read(self.output / f'execute_{execute}/summary.json') for execute in self.order}
        indexed = {execute:{r['source_export_episode']:r for r in arm['episodes']}
                   for execute,arm in arms.items()}
        paired = [dict(source_export_episode=s['source_export_episode'], seed=s['policy_seed'],
            results={str(execute):indexed[execute][s['source_export_episode']] for execute in self.order})
            for s in self.manifest['scenes']]
        summary = dict(status='completed', completed_utc=now(), checkpoint_step=self.step,
            requested_rollouts=20 * len(self.order), completed_rollouts=20 * len(self.order), pairing=self.manifest['pairing'],
            groups={str(k):{field:value for field,value in v.items() if field != 'episodes'}
                    for k,v in arms.items()}, paired_episodes=paired)
        write(self.output / 'comparison.json', summary)
        if len(self.order) == 1:
            write(self.output / 'summary.json', arms[self.order[0]])
        title = ' versus '.join(f'predict10/execute{n}' for n in self.order)
        lines = [f'# SmolVLA new100 test20 checkpoint{self.step}: {title}', '',
            'Fixed20 held-out scenes and seeds; ten physical cycles and5000-action cap.', '',
            '| Execute steps | Task success | Qualified cycles | Mean rollout wall time (min) |',
            '| --- | --- | --- | --- |']
        for execute, arm in arms.items():
            times = [r['rollout_wall_seconds'] / 60 for r in arm['episodes'] if r.get('rollout_wall_seconds')]
            mean = f'{statistics.mean(times):.1f}' if times else 'n/a'
            lines.append(f'| {execute} | {arm["successful_episodes"]}/20 | {arm["successful_cycles"]}/200 | {mean} |')
        (self.output / 'comparison.md').write_text('\n'.join(lines) + '\n')

    def execute(self):
        try:
            self.wait_training()
            self.publish('verifying_checkpoint_and_preparing_matched_scenes')
            self.prepare()
            while min(self.free_memory().get(gpu, 0) for gpu in ('0', '1')) < 22000:
                self.publish('waiting_for_training_gpu_release')
                time.sleep(10)
            for execute in self.order:
                self.run_arm(execute)
            self.comparison()
            self.publish('completed', status='completed', completed_rollouts=20 * len(self.order))
        except BaseException as exc:
            self.publish('stopped' if isinstance(exc, KeyboardInterrupt) else 'failed',
                status='stopped' if isinstance(exc, KeyboardInterrupt) else 'failed',
                error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            if self.active:
                from run_smolvla_new100_experiment import stop_tree
                for value in self.active.values():
                    stop_tree(value['process'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--checkpoint-step', type=int, choices=(10000, 20000), default=20000)
    parser.add_argument('--execute-steps', type=int, nargs='+', choices=(3, 5), default=[3, 5])
    parser.add_argument('--matched-evaluation', type=Path)
    args = parser.parse_args()
    Queue(args.experiment, args.output, args.project_root, checkpoint_step=args.checkpoint_step,
          execute_steps=args.execute_steps, matched_evaluation=args.matched_evaluation).execute()
