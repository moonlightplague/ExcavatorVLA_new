"""Paired, sealed test40 evaluation of the repaired-history SmolVLA and PI05 40k models."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'ExcavatorVLA-vlm'),
                str(ROOT / 'ExcavatorVLA-smolvla')]


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        if default is None:
            raise
        return default


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.{threading.get_ident()}.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def prepare(experiment, output, gpus):
    from excavator_vlm.data.contract import audit_dataset, validate_split
    from excavator_vlm.data.control_repair import require_control_repair_gate
    from excavator_vlm.data.action_limits import check_checkpoint_contract
    from eval_smolvla_repeat40 import prepare as prepare_scenes
    from run_collection_matched_eval import freeze
    from smolvla_history import validate_history, STATE_HISTORY_VERSION
    from safetensors import safe_open

    experiment, output = experiment.resolve(), output.resolve()
    if output.exists():
        raise ValueError('Use a new output directory for a new frozen test40 evaluation')
    contract = read(experiment / 'training_contract.json')
    dataset = Path(contract['dataset'])
    audit, frames = audit_dataset(dataset, 10)
    if audit['fingerprint'] != contract['dataset_fingerprint']:
        raise ValueError('The selected training publication changed')
    require_control_repair_gate(dataset, audit['fingerprint'])
    split = read(experiment / 'prepared/split_manifest.json')
    validate_split(split, frames.episode_index.unique(), audit['fingerprint'])
    if len(split['test']) != 40:
        raise ValueError('Exactly the original forty held-out test parents are required')
    checkpoints = {'smolvla': experiment / 'smolvla/train/checkpoints/step_40000/pretrained_model',
                   'pi05': experiment / 'pi05/train/checkpoints/040000/pretrained_model'}
    policies = {}
    for model, checkpoint in checkpoints.items():
        provenance = read(checkpoint / 'benchmark_provenance.json')
        config = read(checkpoint / 'config.json')
        check_checkpoint_contract(provenance, read(dataset / 'meta/info.json'))
        if (provenance['dataset_fingerprint'] != audit['fingerprint']
                or provenance['training_episodes'] != split['train']
                or provenance['split_manifest'] != split
                or config['n_obs_steps'] != 3 or config['chunk_size'] != 10
                or config['n_action_steps'] != 3):
            raise ValueError(f'{model} model/data/history/split differs from the requested training')
        final = read(experiment / model / 'checkpoint_check_040000.json')
        if final['status'] != 'passed' or digest(checkpoint / 'model.safetensors') != final['weight_sha256']:
            raise ValueError(f'{model} final checkpoint checksum/reload check differs')
        if model == 'smolvla':
            history = validate_history(read(checkpoint / 'observation_history.json'))
            if history['version'] != STATE_HISTORY_VERSION:
                raise ValueError('This experiment requires image and numeric-state history')
            if read(checkpoint.parent / 'training_state/training_step.json')['step'] != 40000:
                raise ValueError('SmolVLA checkpoint is not the requested final40k')
            with safe_open(str(checkpoint / 'model.safetensors'), framework='pt', device='cpu') as tensors:
                if tensors.get_slice('model.state_proj.weight').get_shape()[1] != 96:
                    raise ValueError('SmolVLA numeric-state history projection is absent')
        else:
            manifest = read(checkpoint / 'checkpoint.json')
            if manifest['step'] != 40000:
                raise ValueError('PI05 checkpoint is not the requested final40k')
            history = manifest['observation_history']
            if read(checkpoint / 'normalization_stats.json') != read(experiment / 'prepared/normalization_stats.json'):
                raise ValueError('PI05 train-only normalization differs')
        if history['delta_indices'] != [-6, -3, 0]:
            raise ValueError('History sampling changed')
        policies[model] = dict(checkpoint=str(checkpoint), checkpoint_step=40000,
            weight_sha256=final['weight_sha256'], history=history,
            python=str(ROOT / ('.venv-pi05/bin/python' if model == 'pi05' else '.venv-smolvla-history/bin/python')),
            minimum_free_gpu_mib=18500 if model == 'pi05' else 11000)
    output.mkdir(parents=True)
    write(output / 'status.json', dict(status='preparing', phase='freezing_matched_scenes', updated_utc=now()))
    shared = prepare_scenes(experiment, output / 'scene_setup', policy_type='smolvla', replan_interval=3,
                            checkpoint=checkpoints['smolvla'], dataset=dataset, checkpoint_step=40000)
    scene_checks = []
    from repeat_eval import load_repeat_spec
    for scene in shared['scenes']:
        reference = read(scene['reference'])
        if reference['provenance']['source_export_episode'] != scene['source_export_episode']:
            raise ValueError('Reference label differs from its source parent')
        if 'actions' in reference or 'repeat_actions' in reference:
            raise ValueError('Only scene/task instructions may enter held-out evaluation')
        spec = load_repeat_spec(dataset, scene['reference'], 10, 0, 100)
        if (spec['minimum_per_cycle_kg'] != 50 or spec['minimum_retention_ratio'] != .8
                or len(spec['goals']) != 10):
            raise ValueError('Archived ten-cycle acceptance criteria differ')
        scene_checks.append(dict(source_export_episode=scene['source_export_episode'],
            seed=scene['policy_seed'], reference_sha256=scene['reference_sha256'],
            goals=10, minimum_per_cycle_kg=spec['minimum_per_cycle_kg'],
            source_evidence_files=len(spec['source_evidence']), status='passed'))
    manifest = dict(schema_version='paired_repaired_history40k_test40_v1', created_utc=now(),
        project_root=str(ROOT), training_experiment=str(experiment), dataset=str(dataset),
        dataset_fingerprint=audit['fingerprint'], action_contract=audit['action_contract'],
        frozen_split=split, split_sha256=digest(experiment / 'prepared/split_manifest.json'),
        policies=policies, scenes=shared['scenes'], gpu_ids=gpus,
        requested_episodes_per_model=40, requested_rollouts=80, cycles_per_episode=10,
        maximum_actions_per_episode=5000, run_full_step_budget=False, replan_interval=3, control_hz=10,
        termination='Stop after the tenth physical dig/carry/open/return, even if delivery quality fails; otherwise cap at 5000 actions. No per-cycle timeout.',
        success='Ten physical returns, each cycle >=50 kg tracked new-source material, >=400 kg retained at the scoring boundary, >=80% retained cumulative delivery; model-action audit must pass.',
        pairing='Identical recorded test-parent scene, initial joints, ten task goals and deterministic seed for both models.',
        scene_sampling='All forty original frozen test parents, no outcome-based selection or retry of completed policy failures.',
        resource_policy='Two GPU workers. Prefer one model per GPU; use either available GPU for an eligible model when memory is occupied. Never stop unrelated processes.',
        infrastructure_policy='At most two fresh attempts for infrastructure errors; completed task failures remain final. Unfinished infrastructure cases are reported separately.',
        video_policy='Full live simulator overview + three current policy-camera views, 10 FPS MP4 per valid episode; early preview after600 actions.',
        cache_policy='Two shared per-GPU shader caches; preserve requested videos, traces and metrics.',
        prepared_sources_immutable=True)
    write(output / 'manifest.json', manifest)
    write(output / 'preflight/scene_checks.json', dict(status='passed', scenes=scene_checks,
        dataset_audit=audit, no_expert_actions_or_future_policy_inputs=True))
    write(output / 'status.json', dict(status='preparing', phase='freezing_evaluator_and_simulator', updated_utc=now()))
    frozen = freeze(output)
    manifest['frozen_root'] = str(frozen)
    write(output / 'manifest.json', manifest)
    for folder in ('jobs/pi05', 'jobs/smolvla', 'videos/pi05', 'videos/smolvla', 'runtime_cache'):
        (output / folder).mkdir(parents=True, exist_ok=True)
    write(output / 'status.json', dict(status='prepared', phase='awaiting_configuration_checks',
        requested_rollouts=80, completed_rollouts=0, updated_utc=now()))
    print(json.dumps(dict(status='prepared', output=str(output), test_ids=split['test'],
                          maximum_actions=5000, stop_after_physical_returns=10)), flush=True)


def environment(output, manifest):
    from eval_smolvla_repeat40 import evaluation_environment
    return {**evaluation_environment(output), 'CUDA_VISIBLE_DEVICES':','.join(manifest['gpu_ids']),
            'EXCAVATOR_PROJECT_ROOT':str(Path(manifest['frozen_root']) / 'ExcavatorVLA-smolvla'),
            'EXCAVATOR_ISAAC_DIR':str((Path(manifest['project_root']) / 'isaacsim').resolve()),
            'PYTHONUNBUFFERED':'1', 'MKL_NUM_THREADS':'4'}


def command(output, manifest, model, scene, attempt, gpu):
    return [manifest['policies'][model]['python'], '-B', '-u',
        str(Path(manifest['frozen_root']) / 'scripts/eval_smolvla_success.py'),
        '--policy-type', model, '--checkpoint', manifest['policies'][model]['checkpoint'],
        '--dataset', manifest['dataset'], '--output', str(attempt / 'evaluation'),
        '--reference-episode', scene['reference'], '--episodes', '1', '--steps', '5000',
        '--repeat-cycles', '10', '--repeat-cycle-steps', '0', '--replan-interval', '3',
        '--seed', str(scene['policy_seed']), '--gpus', gpu, '--workers', '1',
        '--soil-backend', 'newton_mpm', '--cpu-threads', '8', '--video', '--preview-steps', '600',
        '--headless', '--fresh-simulator', '--render-every-physics-step', '--progress-interval', '15']


def configuration_check(output, model):
    """Run the real CLI/parser/provenance path, intercepting only GPU worker launch."""
    from unittest.mock import patch
    manifest = read(output / 'manifest.json')
    scene = manifest['scenes'][0]
    attempt = output / 'preflight' / (model + '_configuration')
    cmd = command(output, manifest, model, scene, attempt, manifest['gpu_ids'][0])
    spec = importlib.util.spec_from_file_location('heldout_config_preflight', cmd[3])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with patch.dict(os.environ, environment(output, manifest), clear=True), \
            patch.object(sys, 'argv', cmd[3:]), \
            patch.object(module, 'resolve_gpu_ids', return_value=[manifest['gpu_ids'][0]]), \
            patch.object(module, 'run_workers', return_value=0):
        try:
            module.main()
        except SystemExit as exc:
            if exc.code:
                raise
    config = read(attempt / 'evaluation/config.json')
    if (config['checkpoint_step'] != 40000 or config['steps'] != 5000
            or config['run_full_step_budget'] is not False or config['repeat_cycles'] != 10
            or config['repeat_cycle_steps'] != 0 or config['replan_interval'] != 3
            or config['action_limits_rad_s'] != [6., 2.5, 2.5, 20.]
            or config['action_transfer'] is not None
            or config['observation_history']['delta_indices'] != [-6, -3, 0]
            or config['execution_source'] != 'model' or config['supervisor']
            or config['act_carry_guard'] or config['expert_prefix_steps'] or config['replay_reference']):
        raise ValueError('The actual evaluator configuration differs from the paired test contract')
    write(output / 'preflight' / (model + '_configuration_check.json'), dict(status='passed',
        checkpoint_step=40000, maximum_actions=5000, stop_after_physical_returns=10,
        action_limits_rad_s=config['action_limits_rad_s'], history=config['observation_history'],
        execution_source=config['execution_source'], scope='configuration only; no policy outcome claimed'))


def video_check(path, row, fps=10):
    result = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'format=duration:stream=width,height,nb_frames,r_frame_rate',
        '-of', 'json', str(path)], capture_output=True, text=True, check=True)
    report = json.loads(result.stdout)
    streams = report.get('streams', [])
    if not streams:
        raise ValueError('MP4 has no video stream')
    frames = int(streams[0]['nb_frames'])
    expected = row['policy_steps_executed'] + 1 + 2 * fps
    if frames != row['video_frames'] or frames != expected:
        raise ValueError('Full video frame count does not match the executed rollout')
    if abs(float(report['format']['duration']) - frames / fps) > .15:
        raise ValueError('Video duration differs from its complete frame count')
    subprocess.run(['ffmpeg', '-v', 'error', '-sseof', '-1', '-i', str(path),
        '-frames:v', '1', '-f', 'null', '-'], capture_output=True, check=True)
    return dict(status='passed', bytes=path.stat().st_size, frames=frames,
                duration_seconds=float(report['format']['duration']), dimensions=streams[0],
                full_end_frame_decoded=True)


def verify_attempt(output, manifest, model, scene, attempt, *, expected_checkpoint_step=40000):
    from audit_act_model_only import audit_run
    from repeat_eval import audit_repeat_trace
    folder = attempt / 'evaluation/episodes/episode_0001'
    row = read(folder / 'episode_status.json')
    config = read(attempt / 'evaluation/config.json')
    steps = row['policy_steps_executed']
    if (row['status'] != 'completed' or row.get('error') or not 0 < steps <= 5000
            or (steps < 5000 and row['repeat_returns_completed'] != 10)
            or config['run_full_step_budget'] is not False
            or config['seed'] != scene['policy_seed'] or row['scene_seed'] != scene['policy_seed']
            or config['reference_setup_sha256'] != scene['reference_sha256']
            or config['checkpoint_step'] != expected_checkpoint_step or config['action_limits_rad_s'] != [6., 2.5, 2.5, 20.]):
        raise ValueError('Completed outcome violates the scene/seed/checkpoint/termination contract')
    spec = read(folder / 'repeat_task_spec.json')
    for path, expected in spec['source_evidence'].items():
        if digest(path) != expected:
            raise ValueError('Recorded scene evidence changed during this rollout')
    numeric = audit_repeat_trace(folder, spec, row)
    if numeric['status'] != 'passed':
        raise ValueError('Independent ten-cycle numeric trace audit failed')
    write(folder / 'repeat_audit.json', numeric)
    actions = audit_run(attempt)
    write(folder / 'model_action_audit.json', actions)
    video = folder / 'evaluation.mp4'
    media = video_check(video, row)
    write(folder / 'video_check.json', media)
    alias = output / 'videos' / model / f'scene_{scene["source_export_episode"]:04d}.mp4'
    if not alias.exists() and not alias.is_symlink():
        alias.symlink_to(os.path.relpath(video, alias.parent))
    cycles = read(folder / 'repeat_metrics.json')
    result = dict(status='completed', policy=model, checkpoint_step=expected_checkpoint_step,
        source_export_episode=scene['source_export_episode'], seed=scene['policy_seed'],
        reference_sha256=scene['reference_sha256'], executed_actions=steps,
        physical_returns=row['repeat_returns_completed'], physical_cycles=row['repeat_cycles_completed'],
        successful_cycles=row['repeat_cycles_successful'], native_task_success=bool(row['repeat_collection_success']),
        task_success=bool(row['repeat_collection_success']) and actions['status'] == 'passed',
        model_action_audit=actions['status'], clipped_action_dimensions=row.get('clipped_action_dimensions'),
        scored_payload_kg=row['repeat_final_payload_mass_kg'], live_final_payload_kg=row.get('live_payload_mass_kg'),
        retention_ratio=row.get('repeat_deposit_retention_ratio'), failure_mode=row['repeat_failure_mode'],
        cycle_deliveries_kg=[c.get('delivered_mass_kg') if c.get('physical_cycle_completed') else None
                             for c in cycles['repeat_cycles']],
        policy_latency_ms_mean=row.get('policy_latency_ms_mean'),
        rollout_wall_seconds=row.get('rollout_time_from_policy_start_seconds'),
        status_file=str(folder / 'episode_status.json'), video=str(alias), video_check=media)
    write(attempt / 'verified_result.json', result)
    return result


class Controller:
    def __init__(self, output):
        self.output = output
        self.manifest = read(output / 'manifest.json')
        self.guard = threading.RLock()
        self.stop = threading.Event()
        self.active = {}
        self.claimed = set()
        self.completed = {}
        self.errors = []
        self.exhausted = set()
        self.waiting = {}
        self.lock = (output / 'controller.lock').open('w')
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.lock.write(str(os.getpid())); self.lock.flush()
        self.started_utc = now()
        self.sources = read(output / 'source_snapshot.json')
        self.processes = {}
        self.minimum = {m:p['minimum_free_gpu_mib'] for m,p in self.manifest['policies'].items()}
        for model in ('pi05', 'smolvla'):
            if read(output / 'preflight' / (model + '_configuration_check.json'))['status'] != 'passed':
                raise ValueError('Both actual evaluator configuration gates must pass')
            for scene in self.manifest['scenes']:
                eid = scene['source_export_episode']
                parent = output / 'jobs' / model / f'scene_{eid:04d}'
                saved = sorted(parent.glob('attempt_*/verified_result.json'))
                if len(saved) > 1:
                    raise ValueError('A completed model outcome was repeated')
                if saved:
                    self.completed[(model, eid)] = read(saved[0])
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, self.interrupted)

    def interrupted(self, signum, frame):
        self.stop.set()
        with self.guard:
            for process in self.processes.values():
                if process.poll() is None:
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass

    def verify_sources(self):
        frozen = Path(self.manifest['frozen_root'])
        for relative, expected in self.sources['files'].items():
            if digest(frozen / relative) != expected:
                raise ValueError('Frozen evaluator/simulator changed: ' + relative)

    def pending(self):
        return [(model, scene) for scene in self.manifest['scenes'] for model in ('pi05', 'smolvla')
                if (model, scene['source_export_episode']) not in self.completed
                and (model, scene['source_export_episode']) not in self.claimed
                and (model, scene['source_export_episode']) not in self.exhausted]

    def publish(self):
        from eval_smolvla_repeat40 import wilson
        with self.guard:
            summaries = {}
            for model in ('pi05', 'smolvla'):
                rows = [self.completed[(model, s['source_export_episode'])] for s in self.manifest['scenes']
                        if (model, s['source_export_episode']) in self.completed]
                successes = sum(row['task_success'] for row in rows)
                count = len(rows)
                payload = dict(policy=model, checkpoint_step=40000, completed_episodes=count,
                    requested_episodes=40, successful_episodes=successes,
                    partial_success_rate=successes/count if count else None,
                    complete_test_success_rate=successes/40 if count == 40 else None,
                    confidence_interval_95_wilson=wilson(successes,count),
                    physical_returns=sum(row['physical_returns'] for row in rows),
                    successful_cycles=sum(row['successful_cycles'] for row in rows),
                    model_action_audit_failures=sum(row['model_action_audit'] != 'passed' for row in rows), episodes=rows)
                summaries[model] = {k:v for k,v in payload.items() if k != 'episodes'}
                write(self.output / 'jobs' / model / 'summary.json', payload)
            progress = {}
            for gpu, current in self.active.items():
                value = {k:v for k,v in current.items() if k != 'process'}
                path = Path(value['attempt']) / 'evaluation/workers/worker_00/progress.json'
                value['progress'] = read(path, {})
                progress[gpu] = value
            completed = len(self.completed)
            state = 'completed' if completed == 80 else 'stopped' if self.stop.is_set() else (
                'needs_attention' if self.exhausted and not self.pending() and not self.active else
                'running' if self.active else 'waiting_for_gpu_memory')
            summary = dict(status=state, controller_pid=os.getpid(), started_utc=self.started_utc,
                updated_utc=now(), requested_rollouts=80, completed_rollouts=completed,
                maximum_actions_per_episode=5000, stop_after_physical_returns=10,
                active=progress, waiting=self.waiting, models=summaries, infrastructure_errors=self.errors,
                model_failures_retried=False, final_rates_available=completed == 80)
            write(self.output / 'status.json', summary)
            write(self.output / 'summary.json', summary)
            if completed == 80:
                write(self.output / 'completion.json', summary)
            return summary

    def worker(self, gpu, preferred):
        env = environment(self.output, self.manifest)
        while not self.stop.is_set():
            free_text = subprocess.run(['nvidia-smi', '-i', gpu, '--query-gpu=memory.free',
                '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True).stdout
            available = int(free_text.strip())
            with self.guard:
                pending = self.pending()
                if not pending:
                    return
                eligible = [(model, scene) for model, scene in pending if available >= self.minimum[model]]
                eligible.sort(key=lambda item:(item[0] != preferred, item[1]['evaluation_episode']))
                if not eligible:
                    self.waiting[gpu] = dict(free_memory_mib=available, required_free_mib=self.minimum,
                                             phase='waiting_for_gpu_memory')
                    self.publish()
                    selected = None
                else:
                    model, scene = selected = eligible[0]
                    eid = scene['source_export_episode']
                    self.claimed.add((model, eid))
                    self.waiting.pop(gpu, None)
            if selected is None:
                self.stop.wait(15)
                continue
            parent = self.output / 'jobs' / model / f'scene_{eid:04d}'
            parent.mkdir(parents=True, exist_ok=True)
            attempts = sorted(parent.glob('attempt_*'))
            attempt = parent / f'attempt_{len(attempts)+1:02d}'
            attempt.mkdir()
            process = None
            try:
                if digest(scene['reference']) != scene['reference_sha256']:
                    raise ValueError('Frozen test scene reference changed')
                self.verify_sources()
                if shutil.disk_usage(self.output).free < 12 * 2**30:
                    raise RuntimeError('Less than12 GiB remains for requested videos/traces')
                if digest(self.manifest['policies'][model]['checkpoint'] + '/model.safetensors') != self.manifest['policies'][model]['weight_sha256']:
                    raise ValueError('Checkpoint weights changed')
                cmd = command(self.output, self.manifest, model, scene, attempt, gpu)
                write(attempt / 'launch.json', dict(command=cmd, started_utc=now(), gpu=gpu, policy=model,
                                                   source_export_episode=eid, seed=scene['policy_seed']))
                with (attempt / 'launch.log').open('w') as log:
                    process = subprocess.Popen(cmd, cwd=Path(self.manifest['frozen_root']), env=env,
                        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    with self.guard:
                        self.processes[gpu] = process
                        self.active[gpu] = dict(policy=model, source_export_episode=eid, gpu=gpu,
                            child_pid=process.pid, attempt=str(attempt), maximum_actions=5000)
                        self.publish()
                    while process.poll() is None:
                        if self.stop.wait(10):
                            self.interrupted(signal.SIGTERM, None)
                            break
                        self.publish()
                    if self.stop.is_set() and process.poll() is None:
                        try:
                            process.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                    code = process.wait()
                write(attempt / 'launch_result.json', dict(exit_code=code, finished_utc=now()))
                if self.stop.is_set():
                    continue
                if code:
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    raise RuntimeError(f'Infrastructure launcher exited {code}')
                result = verify_attempt(self.output, self.manifest, model, scene, attempt)
                with self.guard:
                    self.completed[(model,eid)] = result
                print(now(), model, eid, 'completed', result['executed_actions'],
                      'actions', result['physical_returns'], 'returns', 'task_success', result['task_success'], flush=True)
            except Exception as exc:
                error = dict(policy=model, source_export_episode=eid, attempt=str(attempt),
                             error=str(exc), updated_utc=now())
                write(attempt / 'controller_error.json', error)
                with self.guard:
                    self.errors.append(error)
                    if (attempt / 'launch.log').exists() and 'out of memory' in (attempt / 'launch.log').read_text(errors='replace').lower():
                        self.minimum[model] = min(23000, self.minimum[model] + 2048)
                    if len(attempts) + 1 >= 2:
                        self.exhausted.add((model,eid))
                print(now(), 'infrastructure_error', error, flush=True)
            finally:
                with self.guard:
                    self.active.pop(gpu, None)
                    self.processes.pop(gpu, None)
                    self.claimed.discard((model,eid))
                    self.publish()
            self.stop.wait(5)

    def run(self):
        self.verify_sources()
        write(self.output / 'controller.json', dict(pid=os.getpid(), started_utc=now(),
            gpu_ids=self.manifest['gpu_ids'], requested_rollouts=80))
        self.publish()
        with ThreadPoolExecutor(max_workers=len(self.manifest['gpu_ids'])) as pool:
            futures = [pool.submit(self.worker, gpu, 'pi05' if index % 2 == 0 else 'smolvla')
                       for index, gpu in enumerate(self.manifest['gpu_ids'])]
            for future in futures:
                future.result()
        self.publish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpus', default='0,1')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--check-config', choices=('pi05', 'smolvla'))
    args = parser.parse_args()
    output = args.output.resolve()
    if args.prepare_only:
        if args.experiment is None:
            parser.error('--prepare-only needs --experiment')
        prepare(args.experiment, output, args.gpus.split(','))
    elif args.check_config:
        configuration_check(output, args.check_config)
    else:
        Controller(output).run()
