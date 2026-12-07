"""Verify new100 repaired controls, then train SmolVLA with frozen cycle weights.

Held-out evaluations remain paused. Replay parents are fixed before outcomes and
drawn only from training/validation. No compatibility criterion is weakened.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import yaml

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / 'scripts'), str(PROJECT / 'ExcavatorVLA-vlm')]
from run_repaired_history40k import now, read, write, digest


def descendants(parent):
    rows = subprocess.check_output(['ps', '-eo', 'pid=,ppid='], text=True).splitlines()
    parents = {int(a): int(b) for a, b in (row.split() for row in rows)}
    owned = {parent}
    while True:
        found = {pid for pid, ppid in parents.items() if ppid in owned}
        if found <= owned:
            return owned
        owned |= found


def stop_tree(process):
    owned = descendants(process.pid)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid in sorted(owned):
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            continue
        if sig == signal.SIGTERM:
            # Children may have their own simulator sessions after the parent exits.
            time.sleep(1)


class Experiment:
    def __init__(self, output, project):
        self.root, self.project = output.resolve(), project.resolve()
        self.python = self.project / '.venv-smolvla-history/bin/python'
        self.dataset = self.root / 'control_repair/dataset'
        self.prepared = self.root / 'prepared'
        self.config = self.root / 'smolvla/training_config.yaml'
        self.children = []
        self.lock = (self.root / 'controller.lock').open('a')
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.status = read(self.root / 'status.json', {})
        self.status.update(status='running', controller_pid=os.getpid(),
            started_utc=now(), training_started=False, old_evaluations_paused=True,
            heldout_evaluations_paused=True, target_steps=20000, global_effective_batch=32)
        self.env = dict(os.environ, HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
            PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false',
            OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4',
            EXCAVATOR_ISAAC_DIR=str((self.project / 'isaacsim').resolve()))
        self.env.pop('CUDA_VISIBLE_DEVICES', None)
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, self.interrupt)

    def interrupt(self, signum, frame):
        raise KeyboardInterrupt(f'Signal {signum}')

    def record(self, phase=None, **extra):
        if phase is not None:
            self.status['phase'] = phase
        self.status.update(extra, updated_utc=now(),
            active_pids=[p.pid for p in self.children if p.poll() is None])
        progress = read(self.root / 'smolvla/train/progress.json')
        if progress is not None:
            self.status['progress'] = progress
        write(self.root / 'status.json', self.status)

    def verify_sources(self):
        for relative, expected in read(self.root / 'source_manifest.json').items():
            if digest(self.root / 'source' / relative) != expected:
                raise ValueError(f'Frozen training source changed: {relative}')
        snapshot = read(self.root / 'runtime_snapshot/source_snapshot.json')
        for relative, expected in snapshot['files'].items():
            if digest(Path(snapshot['root']) / relative) != expected:
                raise ValueError(f'Frozen simulation source changed: {relative}')

    def freeze(self):
        from prepare_repaired_history40k import freeze as freeze_training
        from run_collection_matched_eval import freeze as freeze_runtime
        self.record('freezing_sources')
        if not (self.root / 'source_manifest.json').is_file():
            freeze_training(self.root)
        runtime = self.root / 'runtime_snapshot'
        runtime.mkdir(exist_ok=True)
        if not (runtime / 'source_snapshot.json').is_file():
            freeze_runtime(runtime)
        self.verify_sources()

    def audit(self):
        from excavator_vlm.data.contract import audit_dataset, validate_split, file_hash
        audit, frames = audit_dataset(self.dataset, 10)
        declaration = read(self.dataset / 'meta/info.json')
        expected = read(self.prepared / 'dataset_audit.json')
        split = read(self.prepared / 'split_manifest.json')
        if ((audit['episodes'], audit['frames']) != (100, 246615)
                or audit['fingerprint'] != expected['fingerprint']
                or audit['action_contract']['limits_rad_s'] != [6., 2.5, 2.5, 20.]):
            raise ValueError('Prepared new100 dataset or action contract changed')
        validate_split(split, frames.episode_index.unique(), audit['fingerprint'])
        if [len(split[k]) for k in ('train', 'validation', 'test')] != [70, 10, 20]:
            raise ValueError('Require frozen 70/10/20 parent split')
        if not {0, 2} <= set(split['train']) or 15 not in split['validation']:
            raise ValueError('Fixed replay parents changed their split membership')
        provenance = read(self.prepared / 'training_provenance.json')
        if (provenance['normalization_stats_sha256'] != file_hash(self.prepared / 'normalization_stats.json')
                or provenance['split_sha256'] != file_hash(self.prepared / 'split_manifest.json')
                or provenance['source_fingerprint'] != declaration['relabel']['source_fingerprint']):
            raise ValueError('Prepared statistics, split or source fingerprint changed')
        config = yaml.safe_load(self.config.read_text())
        if (config['steps'] != 20000 or config['batch_size'] != 16
                or config['save_freq'] != 10000 or config['launcher']['gpu_ids'] != [0, 1]
                or config['training_sampling'] != provenance['training_sampling']
                or config['training_sampling']['recovery_multiplier'] != 1.):
            raise ValueError('Requested training or sampling settings differ')
        write(self.root / 'configuration_check.json', dict(status='passed', checked_utc=now(),
            dataset_fingerprint=audit['fingerprint'], split_counts=expected['split_counts'],
            updates=20000, logical_batch_per_gpu=16, global_effective_batch=32,
            checkpoint_steps=[10000, 20000], history_offsets=[-6, -3, 0],
            cycle_sampling_weights=[1., 1., 1., 1., 1., 2., 2., 2., 2., 2.],
            recovery_multiplier=1., source_unchanged=True,
            nominal_equivalent_epochs=640000 / expected['split_frame_counts']['train']))
        self.record('configuration_verified')

    def replay_gates(self):
        from eval_smolvla_repeat40 import evaluation_environment
        from run_act_repaired_experiment import assess_and_publish
        from excavator_vlm.data.control_repair import require_control_repair_gate
        if (self.dataset / 'control_replay_gate.json').is_file():
            gate = require_control_repair_gate(self.dataset,
                read(self.prepared / 'dataset_audit.json')['fingerprint'])
        else:
            frozen = self.root / 'runtime_snapshot/frozen_sources'
            probe_root = self.root / 'control_replays'
            probe_root.mkdir(exist_ok=True)
            source = Path(read(self.dataset / 'meta/info.json')['relabel']['source'])
            checkpoint = self.project / ('outputs/experiments/act_training_alternatives_20261119_01/'
                'velocity/train/checkpoints/008000/pretrained_model')
            probes = [probe_root / f'episode_{eid:04d}' for eid in (0, 2, 15)]
            pending = list(zip((0, 2, 15), probes))
            active = {}
            done = []
            env = dict(evaluation_environment(probe_root), **self.env)
            while pending or active:
                for gpu in ('0', '1'):
                    if gpu in active or not pending:
                        continue
                    eid, folder = pending.pop(0)
                    if folder.exists():
                        if read(folder / 'comparison.json', {}).get('status') == 'completed':
                            done.append(eid)
                            continue
                        raise ValueError(f'Incomplete prior replay requires inspection: {folder}')
                    command = [str(self.python), '-B', '-u', str(frozen / 'scripts/run_act_control_replay_probe.py'),
                        '--output', str(folder), '--episode', str(eid), '--cycles', '10',
                        '--variant', 'reconstructed', '--gpu', gpu, '--source', str(source),
                        '--split-source', str(self.prepared / 'source_split_manifest.json'),
                        '--raw-root', str(source.parent / 'raw'), '--checkpoint', str(checkpoint),
                        '--recorded-footprint']
                    with (probe_root / f'episode_{eid:04d}.log').open('x') as log:
                        process = subprocess.Popen(command, cwd=self.project, env=env,
                            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)
                    self.children.append(process)
                    active[gpu] = (eid, folder, process)
                progress = []
                for gpu, (eid, folder, process) in list(active.items()):
                    status = read(folder / 'reconstructed/evaluation/episodes/episode_0001/episode_status.json', {})
                    progress.append(dict(episode=eid, split='validation' if eid == 15 else 'train',
                        gpu=gpu, pid=process.pid, step=status.get('policy_steps_executed'),
                        status=status.get('status', 'starting')))
                    code = process.poll()
                    if code is None:
                        continue
                    if code:
                        raise RuntimeError(f'Expert replay {eid} exited {code}; see control_replays/episode_{eid:04d}.log')
                    compatibility = read(folder / 'reconstructed/compatibility.json', {})
                    for key in ('numerical_target_parity_passed', 'measured_joint_parity_passed', 'all_cycle_deliveries_passed'):
                        if compatibility.get(key) is not True:
                            raise ValueError(f'Expert replay {eid} failed {key}; training remains stopped')
                    done.append(eid)
                    del active[gpu]
                self.record('checking_reconstructed_controls', training_started=False,
                    control_replay_progress=progress, replay_parents_completed=sorted(done))
                if active:
                    time.sleep(10)
            self.record('independently_verifying_control_replays')
            gate = assess_and_publish(self.dataset, probes)
        write(self.prepared / 'control_replay_gate_verified.json', gate)
        audit = read(self.prepared / 'dataset_audit.json')
        audit['control_replay_gate_status'] = 'passed'
        write(self.prepared / 'dataset_audit.json', audit)

    def run_child(self, phase, command, log_path):
        self.record(phase)
        with log_path.open('a') as log:
            process = subprocess.Popen(list(map(str, command)), cwd=self.project, env=self.env,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            self.children.append(process)
            self.record()
            while process.poll() is None:
                time.sleep(10)
                self.record()
        return process.returncode

    def preflight(self):
        original = yaml.safe_load(self.config.read_text())
        reports = []
        for micro in (16, 8, 4, 1):
            candidate = copy.deepcopy(original)
            candidate['launcher']['micro_batch_size'] = micro
            candidate['launcher'].pop('cuda_memory_limit_gib', None)
            provenance = read(self.prepared / 'training_provenance.json')
            provenance['batch_contract'].update(micro_batch_size=micro)
            write(self.prepared / 'training_provenance.json', provenance)
            folder = self.root / 'smolvla' / f'preflight_micro{micro}'
            folder.mkdir(exist_ok=False)
            probe = copy.deepcopy(candidate)
            probe.update(steps=3, save_checkpoint=False, num_workers=2, log_freq=1,
                output_dir=str(folder / 'train'), job_name=f'new100_preflight_micro{micro}')
            probe['policy'].update(scheduler_warmup_steps=1, scheduler_decay_steps=3)
            probe_config = folder / 'config.yaml'
            probe_config.write_text(yaml.safe_dump(probe, sort_keys=False))
            log = folder / 'launch.log'
            code = self.run_child('training_preflight', [self.python,
                self.root / 'source/scripts/train_smolvla.py', '--config', probe_config], log)
            memory = [read(folder / f'train/cuda_memory_rank_{rank}.json') for rank in (0, 1)]
            reports.append(dict(micro_batch_size=micro, exit_code=code, memory=memory))
            if code:
                message = log.read_text()
                if 'out of memory' in message.lower() or 'OutOfMemoryError' in message:
                    # The failed attempt has no checkpoint or training trajectory to retain.
                    write(self.root / 'smolvla/preflight_attempts.json', reports)
                    shutil.rmtree(folder)
                    continue
                raise RuntimeError(f'Training preflight failed; see {log}')
            rows = [json.loads(line) for line in (folder / 'train/losses.jsonl').read_text().splitlines()]
            audits = [read(folder / f'train/sampling_audit_rank_{rank}.json') for rank in (0, 1)]
            if (len(rows) != 3 or rows[-1]['step'] != 3
                    or not all(math.isfinite(row['loss']) and math.isfinite(row['grad_norm']) for row in rows)
                    or any(not a or a.get('status') != 'passed' or a.get('global_effective_batch') != 32 for a in audits)
                    or any(m is None for m in memory)):
                raise ValueError('Real DDP preflight did not verify three finite global-batch-32 updates')
            self.config.write_text(yaml.safe_dump(candidate, sort_keys=False))
            report = dict(status='passed', checked_utc=now(), updates=rows, sampling_audits=audits,
                selected_micro_batch_size=micro, microbatches_per_update_per_gpu=16 // micro,
                logical_batch_per_gpu=16, global_effective_batch=32, attempts=reports,
                training_config_sha256=digest(self.config), fresh_base_reloaded_for_formal_training=True)
            write(self.root / 'smolvla/preflight.json', report)
            shutil.rmtree(folder)
            return
        raise RuntimeError('No tested microbatch configuration fits the available GPUs')

    def train(self):
        self.verify_sources()
        self.status['training_started'] = True
        command = [self.python, self.root / 'source/scripts/train_smolvla.py', '--config', self.config]
        write(self.root / 'training_command.json', dict(command=list(map(str, command)), started_utc=now()))
        if self.run_child('training', command, self.root / 'training.log'):
            raise RuntimeError('SmolVLA training failed; see training.log')
        train = self.root / 'smolvla/train'
        checkpoints = []
        for step in (10000, 20000):
            checkpoint = train / f'checkpoints/step_{step}'
            for relative in ('pretrained_model/model.safetensors', 'pretrained_model/benchmark_provenance.json',
                    'pretrained_model/observation_history.json', 'training_state/optimizer_state.safetensors',
                    'training_state/scheduler_state.json', 'training_state/rng_state.safetensors'):
                if not (checkpoint / relative).is_file():
                    raise ValueError(f'Missing requested milestone: {checkpoint / relative}')
            checkpoints.append(str(checkpoint))
        write(self.root / 'smolvla/milestones.json', dict(status='passed', checkpoints=checkpoints))
        if self.run_child('verifying_final_checkpoint', [self.python,
                self.root / 'source/scripts/verify_repaired_history_checkpoint.py',
                '--experiment', self.root, '--model', 'smolvla', '--step', '20000'],
                self.root / 'checkpoint_verification.log'):
            raise RuntimeError('Final checkpoint reload failed; see checkpoint_verification.log')
        self.record('completed_evaluations_paused', status='completed', step=20000,
            completed_utc=now(), heldout_evaluations_paused=True, old_evaluations_paused=True)

    def execute(self):
        try:
            self.audit()
            if shutil.disk_usage(self.root).free < 20 * 2**30:
                raise RuntimeError('Insufficient space for requested checkpoints and replay evidence')
            self.freeze()
            self.replay_gates()
            self.preflight()
            self.train()
        except BaseException as exc:
            self.record('stopped' if isinstance(exc, KeyboardInterrupt) else 'failed',
                status='stopped' if isinstance(exc, KeyboardInterrupt) else 'failed',
                error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            for process in self.children:
                if process.poll() is None:
                    stop_tree(process)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--project-root', type=Path, default=PROJECT)
    args = parser.parse_args()
    Experiment(args.output, args.project_root).execute()
