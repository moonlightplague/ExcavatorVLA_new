"""E8 static-pile-drift validation: settled pile height change over 10 s of hold.

Rebuilds each held-out SmolVLA/PI05 test scene exactly as the closed-loop
evaluator does (frozen production sources, reference, seed, soil settings and
simulator arguments), lets the simulator perform its normal startup settle,
then sends zero joint-velocity (position-hold) commands through the ordinary
lockstep bridge. Source material-point positions are read through the
read-only side channel in ``scripts/static_pile_drift_probe.py``.

Spec: drift = |h(t0+10 s) - h(t0)| / h(t0) <= 5 %, where h is the 95th
percentile of source material-point height above the sand floor, over the fixed
source-ID set captured by the simulator at the bridge handshake.

Usage (repository root, policy interpreter of the production evaluation)::

    .venv-smolvla-history/bin/python -B -u scripts/measure_static_pile_drift.py \
        --output outputs/experiments/static_pile_drift_20261207_01 --gpus 0,1 [--limit 1]
"""
import argparse
import base64
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import queue
import shlex
import socket
import struct
import subprocess
import sys
import threading
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / 'scripts/static_pile_drift_probe.py'
DEFAULT_MANIFEST = ROOT / 'outputs/final_result/benchmark/scene_setup/manifest.json'
DEFAULT_REFERENCES = ROOT / 'outputs/final_result/benchmark/scene_setup/references'
PRODUCTION_EVAL = ROOT / 'outputs/final_result/smolvla/evaluation/scenes'
PRODUCTION_SOURCE = ROOT / 'outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/frozen_sources'
SPEC_LIMIT = 0.05
HOLD_STEPS = 100           # 10 s at the 10 Hz control rate
EXTRA_STEPS = 1            # one more step for the evaluator-aligned window
SAVE_EVERY = 10


def rel(path):
    """Repository-relative spelling without resolving the outputs symlink."""
    return os.path.relpath(os.path.abspath(path), ROOT)


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def free_port():
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        return probe.getsockname()[1]


# ---------------------------------------------------------------- statistics
def decode(payload):
    return np.frombuffer(base64.b64decode(payload['b64']), dtype=payload['dtype']).reshape(payload['shape'])


def height_stats(points, floor):
    h = points[:, 2].astype(np.float64) - floor
    return {'p95_height_m': float(np.percentile(h, 95)), 'mean_height_m': float(h.mean()),
            'max_height_m': float(h.max()), 'min_height_m': float(h.min())}


def window_stats(p0, p1, floor):
    s0, s1 = height_stats(p0, floor), height_stats(p1, floor)
    disp = np.linalg.norm(p1.astype(np.float64) - p0.astype(np.float64), axis=1)
    com0, com1 = p0.astype(np.float64).mean(axis=0), p1.astype(np.float64).mean(axis=0)
    h0, h1 = s0['p95_height_m'], s1['p95_height_m']
    drift = abs(h1 - h0) / h0
    return {
        'h_p95_t0_m': h0, 'h_p95_t1_m': h1, 'h_p95_change_m': h1 - h0,
        'drift_fraction': drift, 'drift_percent': 100 * drift, 'pass': bool(drift <= SPEC_LIMIT),
        'mean_height_t0_m': s0['mean_height_m'], 'mean_height_t1_m': s1['mean_height_m'],
        'max_height_t0_m': s0['max_height_m'], 'max_height_t1_m': s1['max_height_m'],
        'com_height_change_m': float(com1[2] - com0[2]),
        'com_horizontal_shift_m': float(np.linalg.norm(com1[:2] - com0[:2])),
        'displacement_median_m': float(np.median(disp)),
        'displacement_p95_m': float(np.percentile(disp, 95)),
        'displacement_max_m': float(disp.max()),
        'fraction_moved_gt_1cm': float(np.mean(disp > 0.01)),
        'fraction_moved_gt_5cm': float(np.mean(disp > 0.05)),
    }


# ---------------------------------------------------------------- one scene
def probe_snapshot(sock):
    data = json.dumps({'type': 'material_snapshot'}).encode()
    sock.sendall(struct.pack('!I', len(data)) + data)
    header = b''
    while len(header) < 4:
        chunk = sock.recv(4 - len(header))
        if not chunk:
            raise ConnectionError('probe closed')
        header += chunk
    (n,) = struct.unpack('!I', header)
    body = bytearray()
    while len(body) < n:
        chunk = sock.recv(min(1 << 20, n - len(body)))
        if not chunk:
            raise ConnectionError('probe closed')
        body += chunk
    reply = json.loads(body.decode())
    if reply.get('type') != 'material_snapshot' or not reply.get('available') or reply.get('error'):
        raise RuntimeError(f'Material snapshot unavailable: { {k: v for k, v in reply.items() if k != "metric_positions"} }')
    return reply


def run_scene(args):
    """Child process: one fresh simulator, settle, hold, measure."""
    frozen = args.frozen_root.resolve()
    sys.path[:0] = [str(frozen / 'scripts'), str(frozen / 'ExcavatorVLA-smolvla')]
    # Same helpers the frozen closed-loop evaluator uses.
    from eval_smolvla_success import exchange, validate_state, validate_scene_metric, deposited_count
    from excavator_common.bridge_protocol import decode_camera_images
    from excavator_common.deployment_contract import (build_client_contract, sha256_files,
                                                      OBSERVATION_SCHEMA_28D_V4_PLUS_EFFORT, STATE_NAMES_28D)
    from excavator_common.simulation_settings import resolve_simulation_settings, apply_simulation_settings
    from excavator_diagnostics import reference_episode
    from success_eval_runtime import SimulatorSession

    out = args.attempt_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    scene = json.loads(args.scene_json)
    result = {'schema_version': 'excavator_static_pile_drift_scene_v1', 'status': 'error',
              'phase': 'setup', 'started_utc': now(), **scene, 'attempt_dir': str(out)}
    write_json(out / 'result.json', result)
    info = json.loads((Path(args.dataset) / 'meta/info.json').read_text())
    fps = float(info['fps'])
    reference = reference_episode(Path(scene['reference']), info['fps'])
    production_config = json.loads(Path(args.production_config).read_text())
    settings = resolve_simulation_settings('newton_mpm', None)
    if settings != production_config['simulation_settings']:
        raise ValueError(f'Soil settings differ from production: {settings} vs '
                         f'{production_config["simulation_settings"]}')
    apply_simulation_settings(settings)
    normalization_hash = sha256_files(sorted(Path(args.checkpoint).glob('*processor*')))
    (out / 'scene_profile.json').write_text(json.dumps(reference['profile'], indent=2) + '\n')
    repo = frozen / 'ExcavatorVLA-smolvla'
    # Identical simulator arguments to eval_smolvla_success.py; only the
    # executable is the read-only probe wrapper that execs the same script.
    command = [str(frozen / 'run_isaac_python.sh'), str(PROBE),
               '--sand-amount', str(reference['sand_amount']),
               '--active-cuda-gpu', '0', '--cpu-threads', str(args.cpu_threads),
               '--robot-initial-joints-deg', *map(str, reference['initial_joints_deg']),
               '--headless', '--idle-ui-hz', '0.1', '--render-every-physics-step',
               '--scene-profile', str(out / 'scene_profile.json'),
               '--state27-dig-target-world', *map(str, reference['dig_target_xyz']),
               '--state27-unload-target-world', *map(str, reference['profile']['unload_landing_xyz']),
               '--task-text', reference['task']]
    probe_port = free_port()
    os.environ.update(EXCAVATOR_STATIC_DRIFT_TARGET=str(repo / 'run_simulation.py'),
                      EXCAVATOR_STATIC_DRIFT_PROBE_PORT=str(probe_port))
    session = SimulatorSession(command, repo, out / 'simulator.log', True, exchange,
                               args.startup_timeout, reuse_process=False)
    seed = int(scene['policy_seed'])
    result.update(simulator_command=[*command, '--scene-seed', str(seed), '--kit-log',
                                     str(out / f'kit_seed_{seed}.log'), '--shader-cache', '<per-GPU cache>'],
                  simulation_settings=settings, normalization_hash=normalization_hash,
                  probe_port=probe_port, cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
    launch = time.monotonic()
    steps_log = (out / 'steps.jsonl').open('w')
    try:
        result['phase'] = 'starting_simulator'
        write_json(out / 'result.json', result)
        result.update(session.prepare(seed))
        sock = session.sock
        context = exchange(sock, {'type': 'scene_context'})
        if context.get('scene_seed') != seed:
            raise ValueError(f'Unexpected scene seed: {context.get("scene_seed")}')
        if context.get('simulation_settings') != production_config['simulation_settings']:
            raise ValueError('Simulator soil settings differ from the production evaluation manifest')
        write_json(out / 'scene_context.json', context)
        observation_context = dict(context['observation_context'])
        observation_context.update(allow_task_goal_updates=True, goal_revision=0)  # as repeat evaluation
        contract = build_client_contract(fps, normalization_hash, OBSERVATION_SCHEMA_28D_V4_PLUS_EFFORT,
                                         observation_context)
        ack = exchange(sock, contract)
        if (ack.get('type') != 'handshake_ack' or ack.get('timing_mode') != 'deterministic_lockstep'
                or ack.get('state_names') != list(STATE_NAMES_28D) or ack.get('training_fps') != fps):
            raise ValueError(f'Invalid deployment handshake: {ack}')
        write_json(out / 'contract.json', {'request': contract, 'reply': ack})
        probe = socket.create_connection(('127.0.0.1', probe_port), timeout=120)
        result['phase'] = 'holding'
        snapshots = [probe_snapshot(probe)]  # t0: settle finished, source IDs captured, no command yet
        result['t0_wall_seconds_after_launch'] = time.monotonic() - launch
        first = None
        last = None
        zero = [0.0] * 4
        for step in range(1, HOLD_STEPS + EXTRA_STEPS + 1):
            reply = exchange(sock, {'joint_velocities': zero})
            state = validate_state(reply)
            validate_scene_metric(reply, seed)
            snap = probe_snapshot(probe)
            snapshots.append(snap)
            ids = reply.get('evaluation_particle_ids') or {}
            if step == 1:
                first = reply
                frames = decode_camera_images(reply, np_module=np)
                result['initial_reference_state_error'] = (state - reference['expected_initial_state']).tolist()
            last = reply
            steps_log.write(json.dumps({
                'step': step, 'mpm_steps': snap['mpm_steps'], 'mpm_time_s': snap['mpm_time_s'],
                'physics_ticks': reply['bridge_timing']['physics_ticks'],
                'simulated_seconds': reply['bridge_timing']['simulated_seconds'],
                'joint_positions': reply['joint_positions'],
                'joint_command_positions': reply['joint_command_positions'],
                'bucket_count': int(reply['bucket_load_metrics']['count']),
                'bucket_ids': len(ids.get('bucket', [])), 'truck_ids': len(ids.get('truck', [])),
                'truck_count': deposited_count(reply),
                'bucket_tip_xyz': reply['bucket_landmarks_world']['tip'],
                'last_link_force_N': snap['last_link_force_N'],
                'peak_link_force_N': snap['peak_link_force_N'],
                'max_particle_speed_m_s': snap['max_particle_speed_m_s'],
            }) + '\n')
            steps_log.flush()
        result['hold_wall_seconds'] = time.monotonic() - launch - result['t0_wall_seconds_after_launch']
        # Persist raw evidence before closing/analysis: never re-run a measured scene.
        positions = [decode(s['metric_positions']) for s in snapshots]
        saved = sorted({0, 1, HOLD_STEPS, HOLD_STEPS + 1, *range(0, HOLD_STEPS + 1, SAVE_EVERY)})
        np.savez_compressed(out / 'material_positions.npz',
                            excluded_ids=np.asarray(first['evaluation_particle_ids']['initial_excluded_ids'], dtype=np.int64),
                            floor_z=np.float64(snapshots[0]['sand_floor_z']), snapshot_steps=np.asarray(saved),
                            mpm_time_s=np.asarray([snapshots[i]['mpm_time_s'] for i in saved]),
                            positions=np.stack([positions[i] for i in saved]).astype(np.float32))
        write_json(out / 'snapshots_meta.json', [{k: v for k, v in s.items() if k != 'metric_positions'}
                                                 for s in snapshots])
        result['phase'] = 'measured_closing'
        write_json(out / 'result.json', result)
    finally:
        steps_log.close()
        session.close()
    # ------------------------------------------------------------ analysis
    ids0 = first['evaluation_particle_ids']
    s0 = snapshots[0]
    floor = s0['sand_floor_z']
    count = positions[0].shape[0]
    excluded = sorted(set(ids0['initial_excluded_ids']))
    source = np.ones(count, dtype=bool)
    source[excluded] = False
    if int(source.sum()) != int(ids0['source_count']) or int(ids0['particle_count']) != count:
        raise ValueError('Probe material IDs disagree with the simulator source ledger')
    src = [p[source] for p in positions]
    mpm_steps = [s['mpm_steps'] for s in snapshots]
    expected_ticks = int(round(60 / fps))
    if any(b - a != expected_ticks for a, b in zip(mpm_steps, mpm_steps[1:])):
        raise ValueError(f'Snapshots are not one control step apart: {mpm_steps[:5]}...')
    times = [s['mpm_time_s'] for s in snapshots]
    primary = window_stats(src[0], src[HOLD_STEPS], floor)
    aligned = window_stats(src[1], src[HOLD_STEPS + 1], floor)
    p95_series = [height_stats(p, floor)['p95_height_m'] for p in src]
    mean_series = [height_stats(p, floor)['mean_height_m'] for p in src]
    tips = [json.loads(line)['bucket_tip_xyz'] for line in (out / 'steps.jsonl').read_text().splitlines()]
    tip0 = np.asarray(tips[0])
    clearance = float(np.min(np.linalg.norm(src[1].astype(np.float64) - tip0, axis=1)))
    steps = [json.loads(line) for line in (out / 'steps.jsonl').read_text().splitlines()]
    joints = np.asarray([s['joint_positions'] for s in steps])
    result.update(
        status='measured', phase='complete', finished_utc=now(),
        floor_z_m=floor, source_points=int(source.sum()), material_points=count,
        material_points_total=s0['material_points'], initial_excluded_ids=excluded,
        point_mass_kg=float(ids0['metric_point_mass_kg']),
        solver_point_mass_kg=s0['point_mass_kg'], source_mass_kg=float(source.sum() * ids0['metric_point_mass_kg']),
        recorded_source_count=scene.get('recorded_source_count'),
        settle={'procedure': 'run_simulation.py startup: Newton MPM points created with excavator lifted '
                             '7 m clear, --sand-settle-frames physics frames at 60 Hz (world.step), generation '
                             'walls non-colliding under Newton; then walls removed, excavator pose and recorded '
                             'joints restored with the timeline paused, source IDs captured at handshake.',
                'settle_frames': int(context['sand_initialization']['settle_frames']),
                'physics_hz': float(ack['physics_hz']),
                'settle_seconds': int(context['sand_initialization']['settle_frames']) / float(ack['physics_hz']),
                'sand_initialization': context['sand_initialization'],
                'mpm_steps_at_t0': mpm_steps[0], 'mpm_time_at_t0_s': times[0]},
        t0_definition='End of the evaluator startup settle, after the bridge handshake captured the '
                      'source-ID ledger, before the first command (MPM time since material creation in '
                      'settle.mpm_time_at_t0_s).',
        t1_mpm_time_s=times[HOLD_STEPS], hold_seconds=times[HOLD_STEPS] - times[0],
        hold_method='100 lockstep bridge commands {"joint_velocities":[0,0,0,0]} (10 Hz, 6 physics ticks '
                    'each); the simulator integrates zero velocity into a constant position target.',
        primary=primary, evaluator_aligned_window=aligned,
        evaluator_aligned_definition='From the evaluator step-0 observation (after the first zero command) '
                                     'to 10 s later (step 101).',
        p95_height_series_m=p95_series, mean_height_series_m=mean_series, mpm_time_series_s=times,
        bucket={'initial_bucket_count': int(first['bucket_load_metrics']['count']),
                'max_bucket_count_during_hold': max(s['bucket_count'] for s in steps),
                'max_bucket_ids_during_hold': max(s['bucket_ids'] for s in steps),
                'initial_truck_count': int(steps[0]['truck_count']),
                'peak_link_force_N_since_creation_at_end': snapshots[-1]['peak_link_force_N'],
                'peak_link_force_N_at_t0': s0['peak_link_force_N'],
                'max_last_link_force_N_during_hold': max(max(s['last_link_force_N'] or [0]) for s in steps),
                'bodies_coupled_to_soil': s0['bodies'],
                'tip_xyz_t0': tips[0], 'tip_height_above_floor_m': float(tip0[2] - floor),
                'min_source_point_distance_to_tip_m': clearance,
                'contact_free': bool(snapshots[-1]['peak_link_force_N'] == 0.0
                                     and max(s['bucket_count'] for s in steps) == 0)},
        joint_drift_max_rad=float(np.max(np.abs(joints - joints[0]))),
        joint_command_drift_max_rad=float(np.max(np.abs(np.asarray([s['joint_command_positions'] for s in steps])
                                                        - steps[0]['joint_command_positions']))),
        reference_geometry_max_error=float(np.max(np.abs(np.asarray(result['initial_reference_state_error'][16:26])))),
        max_particle_speed_series_m_s=[s['max_particle_speed_m_s'] for s in snapshots],
        solver={k: s0[k] for k in ('profile', 'grid_m', 'spacing_m', 'point_budget', 'grid_capacity',
                                   'execution_mode', 'material', 'mpm_hz_env', 'graph_captures',
                                   'sleep_speed', 'colliders')},
        graph_replays_end=snapshots[-1]['graph_replays'],
    )
    try:
        from PIL import Image
        for name, reply in (('t0plus0.1s', first), ('t0plus10.1s', last)):
            frame = reply.get('evaluation_video_frame')
            if frame:
                rgb = decode_camera_images({'cameras': {'overview': frame}}, np_module=np)['overview']
                Image.fromarray(rgb).save(out / f'overview_{name}.png')
        Image.fromarray(frames['0']).save(out / 'camera0_t0plus0.1s.png')
    except Exception as exc:  # images are illustrations only
        result['image_error'] = repr(exc)
    write_json(out / 'result.json', result)
    print(json.dumps({'scene': scene['source_export_episode'], 'drift_percent': primary['drift_percent'],
                      'pass': primary['pass'], 'h0': primary['h_p95_t0_m']}), flush=True)


# ---------------------------------------------------------------- controller
def scene_list(manifest_path, references, limit, only):
    manifest = json.loads(Path(manifest_path).read_text())
    scenes = []
    for item in manifest['scenes']:
        reference = Path(references) / Path(item['reference']).name
        if sha256(reference) != item['reference_sha256']:
            raise ValueError(f'Reference hash mismatch: {reference}')
        scenes.append(dict(evaluation_episode=item['evaluation_episode'],
                           source_export_episode=item['source_export_episode'],
                           policy_seed=item['policy_seed'], source_parent=item['source_parent'],
                           reference=str(reference), reference_sha256=item['reference_sha256'],
                           original_reference=item['reference']))
    if only:
        scenes = [s for s in scenes if s['source_export_episode'] in only]
    return manifest, scenes[:limit] if limit else scenes


def production_environment(output, frozen):
    sys.path.insert(0, str(frozen / 'scripts'))
    from eval_smolvla_repeat40 import evaluation_environment  # frozen production environment
    env = evaluation_environment(output)
    env.update(EXCAVATOR_PROJECT_ROOT=str(frozen / 'ExcavatorVLA-smolvla'),
               EXCAVATOR_ISAAC_DIR=str((ROOT / 'isaacsim').resolve()),
               PYTHONUNBUFFERED='1', MKL_NUM_THREADS='4', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    return env


def gpu_uuid(index):
    out = subprocess.run(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'],
                         check=True, capture_output=True, text=True).stdout.split()
    return out[int(index)]


def summarize(output, scenes, attempts):
    rows = []
    for scene in scenes:
        folder = output / 'scenes' / f"scene_{scene['source_export_episode']:04d}"
        final = folder / 'final.json'
        if not final.exists():
            continue
        record = json.loads(final.read_text())
        if record['status'] != 'measured':
            continue
        r = json.loads(Path(record['result']).read_text())
        p, a, b = r['primary'], r['evaluator_aligned_window'], r['bucket']
        rows.append({
            'evaluation_episode': r['evaluation_episode'], 'source_export_episode': r['source_export_episode'],
            'seed': r['policy_seed'], 'attempts': record['attempts'],
            'source_points': r['source_points'], 'point_mass_kg': r['point_mass_kg'],
            'source_mass_kg': r['source_mass_kg'], 'floor_z_m': r['floor_z_m'],
            'settle_frames': r['settle']['settle_frames'], 'settle_seconds': r['settle']['settle_seconds'],
            't0_mpm_time_s': r['settle']['mpm_time_at_t0_s'], 't1_mpm_time_s': r['t1_mpm_time_s'],
            'hold_seconds': r['hold_seconds'],
            'h_p95_t0_m': p['h_p95_t0_m'], 'h_p95_t1_m': p['h_p95_t1_m'], 'h_p95_change_m': p['h_p95_change_m'],
            'drift_percent': p['drift_percent'], 'pass': p['pass'],
            'mean_height_t0_m': p['mean_height_t0_m'], 'mean_height_t1_m': p['mean_height_t1_m'],
            'com_height_change_m': p['com_height_change_m'], 'com_horizontal_shift_m': p['com_horizontal_shift_m'],
            'displacement_median_m': p['displacement_median_m'], 'displacement_p95_m': p['displacement_p95_m'],
            'displacement_max_m': p['displacement_max_m'],
            'fraction_moved_gt_1cm': p['fraction_moved_gt_1cm'], 'fraction_moved_gt_5cm': p['fraction_moved_gt_5cm'],
            'max_height_t0_m': p['max_height_t0_m'], 'max_height_t1_m': p['max_height_t1_m'],
            'aligned_drift_percent': a['drift_percent'],
            'initial_bucket_count': b['initial_bucket_count'], 'max_bucket_count_hold': b['max_bucket_count_during_hold'],
            'peak_bucket_soil_force_N': b['peak_link_force_N_since_creation_at_end'],
            'bucket_tip_height_m': b['tip_height_above_floor_m'],
            'min_source_distance_to_tip_m': b['min_source_point_distance_to_tip_m'],
            'bucket_contact_free': b['contact_free'], 'joint_drift_max_rad': r['joint_drift_max_rad'],
            'reference_geometry_max_error': r['reference_geometry_max_error'],
        })
    if rows:
        with (output / 'per_scene.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def dist(key):
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        return None if not len(values) else {
            'mean': float(values.mean()), 'median': float(np.median(values)),
            'min': float(values.min()), 'max': float(values.max()), 'std': float(values.std(ddof=0))}
    failed = [s['source_export_episode'] for s in scenes
              if (output / 'scenes' / f"scene_{s['source_export_episode']:04d}" / 'final.json').exists()
              and json.loads((output / 'scenes' / f"scene_{s['source_export_episode']:04d}" / 'final.json')
                             .read_text())['status'] != 'measured']
    summary = {
        'schema_version': 'excavator_static_pile_drift_summary_v1', 'updated_utc': now(),
        'specification': 'E8: static pile drift <= 5% change in pile height over 10 s',
        'metric': 'h = 95th percentile of source material-point height above the sand floor; '
                  'drift = |h(t0+10 s) - h(t0)| / h(t0)', 'threshold_fraction': SPEC_LIMIT,
        'scenes_requested': len(scenes), 'scenes_measured': len(rows),
        'scenes_failed_infrastructure': failed,
        'pass_count': sum(row['pass'] for row in rows),
        'pass_statement': f"{sum(row['pass'] for row in rows)}/{len(rows)} measured scenes pass "
                          f"({len(scenes)} requested)",
        'drift_percent': dist('drift_percent'),
        'per_scene_drift_percent': {str(row['source_export_episode']): row['drift_percent'] for row in rows},
        'evaluator_aligned_drift_percent': dist('aligned_drift_percent'),
        'statistics': {key: dist(key) for key in (
            'h_p95_t0_m', 'h_p95_t1_m', 'h_p95_change_m', 'mean_height_t0_m', 'mean_height_t1_m',
            'com_height_change_m', 'com_horizontal_shift_m', 'displacement_median_m', 'displacement_p95_m',
            'displacement_max_m', 'fraction_moved_gt_1cm', 'fraction_moved_gt_5cm', 'source_points',
            'point_mass_kg', 'source_mass_kg', 't0_mpm_time_s', 'hold_seconds', 'max_height_t0_m',
            'bucket_tip_height_m', 'min_source_distance_to_tip_m', 'joint_drift_max_rad')},
        'bucket_contact_free_scenes': sum(row['bucket_contact_free'] for row in rows),
        'bucket_contact_scenes': [row['source_export_episode'] for row in rows if not row['bucket_contact_free']],
        'attempts': attempts,
        'retries_total': sum(max(0, len(v) - 1) for v in attempts.values()),
    }
    write_json(output / 'summary.json', summary)
    return summary


def controller(args):
    output = args.output.absolute()
    frozen = args.frozen_root.absolute()
    manifest, scenes = scene_list(args.manifest, args.references, args.limit, args.scenes)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'logs').mkdir(exist_ok=True)
    env = production_environment(output, frozen)
    production_config = PRODUCTION_EVAL / 'scene_0029/native/config.json'
    # Provenance: frozen-copy hashes against production, script and reference hashes.
    provenance = json.loads((PRODUCTION_EVAL / 'scene_0029/native/provenance.json').read_text())
    copy_check = {k: {'production': v, 'copy': sha256(frozen / k)} for k, v in provenance['source_files'].items()}
    mismatched = [k for k, v in copy_check.items() if v['production'] != v['copy']]
    if mismatched:
        raise ValueError(f'Frozen copy differs from production provenance: {mismatched}')
    invocation = {'started_utc': now(), 'argv': [sys.executable, *sys.argv],
                  'shell': ' '.join(shlex.quote(x) for x in [sys.executable, *sys.argv]), 'cwd': os.getcwd()}
    runs = json.loads((output / 'commands.json').read_text()) if (output / 'commands.json').exists() else []
    runs.append(invocation)
    write_json(output / 'commands.json', runs)
    write_json(output / 'hashes.json', {
        'scripts_run': {rel(p): sha256(p) for p in (Path(__file__).resolve(), PROBE)},
        'frozen_copy_vs_production_provenance': copy_check,
        'frozen_copy_extra': {k: sha256(frozen / k) for k in (
            'scripts/eval_smolvla_repeat40.py', 'scripts/success_eval_runtime.py',
            'scripts/excavator_diagnostics.py', 'ExcavatorVLA-smolvla/run_simulation.py')},
        'scene_manifest': {rel(args.manifest): sha256(args.manifest)},
        'scene_references': {Path(s['reference']).name: sha256(s['reference']) for s in scenes},
        'production_config': {rel(production_config): sha256(production_config)},
    })
    production = json.loads(production_config.read_text())
    write_json(output / 'settings.json', {
        'specification': 'E8 static pile drift <= 5% over 10 s', 'hold_steps': HOLD_STEPS,
        'extra_steps_for_aligned_window': EXTRA_STEPS, 'control_hz': 10, 'physics_hz': 60,
        'production_simulation_settings': production['simulation_settings'],
        'production_config_source': rel(production_config),
        'environment': {k: v for k, v in env.items() if k.startswith('EXCAVATOR_')},
        'simulator_flags': {'sand_amount': 'reference (9.0)', 'cpu_threads': args.cpu_threads, 'headless': True,
                            'render_every_physics_step': True, 'fresh_simulator': True,
                            'video_transport': True, 'idle_ui_hz': 0.1},
        'frozen_sources_copy': rel(frozen),
        'frozen_sources_original': rel(PRODUCTION_SOURCE),
        'checkpoint_for_normalization_hash': manifest['checkpoint'], 'dataset': manifest['dataset'],
        'gpus': args.gpus, 'max_retries': args.max_retries, 'scene_timeout_s': args.scene_timeout,
    })
    work = queue.Queue()
    for scene in scenes:
        folder = output / 'scenes' / f"scene_{scene['source_export_episode']:04d}"
        if (folder / 'final.json').exists() and json.loads((folder / 'final.json').read_text())['status'] == 'measured':
            continue  # resume: never re-measure a completed scene
        work.put(scene)
    attempts_path = output / 'attempts.json'
    attempts = json.loads(attempts_path.read_text()) if attempts_path.exists() else {}
    lock = threading.Lock()

    def worker(gpu):
        uuid = gpu_uuid(gpu)
        while True:
            try:
                scene = work.get_nowait()
            except queue.Empty:
                return
            key = str(scene['source_export_episode'])
            folder = output / 'scenes' / f'scene_{int(key):04d}'
            final = None
            for _ in range(args.max_retries + 1):
                with lock:
                    history = attempts.setdefault(key, [])
                    number = len(history) + 1
                attempt = folder / f'attempt_{number:02d}'
                command = [sys.executable, '-B', '-u', str(Path(__file__).resolve()), '--run-scene',
                           '--attempt-dir', str(attempt), '--scene-json', json.dumps(scene),
                           '--frozen-root', str(frozen), '--production-config', str(production_config),
                           '--checkpoint', manifest['checkpoint'], '--dataset', manifest['dataset'],
                           '--cpu-threads', str(args.cpu_threads), '--startup-timeout', str(args.startup_timeout)]
                attempt.mkdir(parents=True, exist_ok=False)
                started = time.monotonic()
                record = {'attempt': number, 'gpu': gpu, 'gpu_uuid': uuid, 'started_utc': now(),
                          'command': command}
                print(f'[{now()}] GPU {gpu}: scene {key} attempt {number}', flush=True)
                with (attempt / 'driver.log').open('w') as log:
                    process = subprocess.Popen(command, cwd=ROOT, env={**env, 'CUDA_VISIBLE_DEVICES': uuid},
                                               stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    try:
                        code = process.wait(timeout=args.scene_timeout)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, 15)
                        try:
                            process.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, 9)
                            process.wait()
                        code = 'timeout'
                try:  # reap any orphaned simulator of this attempt
                    os.killpg(process.pid, 9)
                except ProcessLookupError:
                    pass
                result = json.loads((attempt / 'result.json').read_text()) if (attempt / 'result.json').exists() else {}
                record.update(exit_code=code, wall_seconds=time.monotonic() - started, finished_utc=now(),
                              status=result.get('status', 'error'), phase=result.get('phase'))
                with lock:
                    attempts[key].append(record)
                    write_json(attempts_path, attempts)
                print(f'[{now()}] GPU {gpu}: scene {key} attempt {number} -> {record["status"]} '
                      f'(exit {code}, {record["wall_seconds"]:.0f}s)', flush=True)
                if code == 0 and record['status'] == 'measured':
                    final = {'status': 'measured', 'attempts': number, 'result': str(attempt / 'result.json')}
                    break
                if result.get('phase') in ('measured_closing', 'complete'):
                    # Never retry after a measurement exists; keep it as a failure for review.
                    final = {'status': 'failed_after_measurement', 'attempts': number}
                    break
            final = final or {'status': 'infrastructure_failure', 'attempts': args.max_retries + 1}
            write_json(folder / 'final.json', final)
            with lock:
                summarize(output, scenes, attempts)

    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in args.gpus.split(',')]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    summary = summarize(output, scenes, attempts)
    runs[-1]['finished_utc'] = now()
    write_json(output / 'commands.json', runs)
    print(json.dumps({k: summary[k] for k in ('pass_statement', 'drift_percent', 'retries_total',
                                              'scenes_failed_infrastructure')}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/experiments/static_pile_drift_20261207_01')
    parser.add_argument('--frozen-root', type=Path, default=None,
                        help='Hash-verified copy of the production frozen sources (default: <output>/frozen_sources)')
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument('--references', type=Path, default=DEFAULT_REFERENCES)
    parser.add_argument('--gpus', default='0,1')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--scenes', type=lambda s: [int(x) for x in s.split(',')], default=None,
                        help='Source export episode IDs to run (default: all 40)')
    parser.add_argument('--cpu-threads', type=int, default=8, help='Production evaluation used 8')
    parser.add_argument('--startup-timeout', type=float, default=600)
    parser.add_argument('--scene-timeout', type=float, default=1500)
    parser.add_argument('--max-retries', type=int, default=2)
    parser.add_argument('--run-scene', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--attempt-dir', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--scene-json', help=argparse.SUPPRESS)
    parser.add_argument('--production-config', help=argparse.SUPPRESS)
    parser.add_argument('--checkpoint', help=argparse.SUPPRESS)
    parser.add_argument('--dataset', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.frozen_root is None:
        args.frozen_root = args.output / 'frozen_sources'
    if args.run_scene:
        try:
            run_scene(args)
        except BaseException as exc:
            path = args.attempt_dir / 'result.json'
            result = json.loads(path.read_text()) if path.exists() else {}
            result.update(status='error', error=f'{type(exc).__name__}: {exc}', failed_utc=now())
            write_json(path, result)
            raise
    else:
        controller(args)


if __name__ == '__main__':
    main()
