"""Read-only material-point probe for the E8 static-pile-drift test.

Run with Isaac Python in place of ``run_simulation.py``::

    EXCAVATOR_STATIC_DRIFT_TARGET=<frozen>/ExcavatorVLA-smolvla/run_simulation.py \
    EXCAVATOR_STATIC_DRIFT_PROBE_PORT=<port> \
    run_isaac_python.sh scripts/static_pile_drift_probe.py <unchanged simulator arguments>

The wrapper starts one loopback TCP side channel and then executes the
unmodified simulator script as ``__main__`` with the unchanged argument list.
The simulator source, its bridge protocol and its physics are not modified.

The side channel answers ``{"type": "material_snapshot"}`` with a copy of the
host-side Newton MPM material-point array that the solver already publishes
after every physics tick (``NewtonSoil.positions``; ``metric_positions`` is the
scoring-ID view returned by the evaluator's ``particle_positions_fn``) and a
few solver counters. It never calls into Warp/CUDA, never writes simulator
state and never advances physics. Because the evaluation bridge is lockstep,
the simulator main loop is idle between a bridge reply and the next command,
so a snapshot taken after a reply is the post-step state of that reply; the
returned solver step counter lets the client verify this.
"""
import base64
import builtins
import json
import os
import runpy
import socket
import struct
import sys
import threading

import numpy as np

PROBE_VERSION = 'excavator_static_pile_drift_probe_v1'


def _recv_exact(sock, n):
    chunks = []
    while n > 0:
        chunk = sock.recv(n)
        if not chunk:
            raise ConnectionError('probe client closed')
        chunks.append(chunk)
        n -= len(chunk)
    return b''.join(chunks)


def _read(sock):
    (n,) = struct.unpack('!I', _recv_exact(sock, 4))
    return json.loads(_recv_exact(sock, n).decode('utf-8'))


def _write(sock, payload):
    data = json.dumps(payload).encode('utf-8')
    sock.sendall(struct.pack('!I', len(data)) + data)


def _encode(array):
    array = np.ascontiguousarray(array)
    return {'dtype': str(array.dtype), 'shape': list(array.shape),
            'b64': base64.b64encode(array.tobytes()).decode('ascii')}


def snapshot():
    soil = getattr(builtins, '_EXCAVATOR_MPM_SOIL', None)
    if soil is None:
        return {'type': 'material_snapshot', 'available': False, 'reason': 'no_newton_mpm_controller'}
    # Read references once; the solver replaces these arrays (never mutates in place).
    positions = soil.positions
    metric_indices = soil.metric_indices
    last_force = np.asarray(soil.last_force, dtype=np.float64)
    metric = np.array(positions[metric_indices], dtype=np.float32, copy=True)
    runtime = soil.runtime
    return {
        'type': 'material_snapshot', 'available': True, 'probe_version': PROBE_VERSION,
        'error': soil.error, 'closed': bool(soil.closed),
        'mpm_steps': int(soil.steps), 'mpm_time_s': float(soil.sim_time),
        'mpm_solver_substeps': int(soil.solver_substeps),
        'graph_captures': int(soil.graph_captures), 'graph_replays': int(soil.graph_replays),
        'execution_mode': soil.execution_mode, 'grid_capacity': int(soil.grid_capacity),
        'profile': soil.profile, 'grid_m': float(soil.voxel), 'spacing_m': float(soil.spacing),
        'point_budget': int(soil.max_points), 'material_points': int(len(positions)),
        'metric_points': int(len(metric_indices)), 'point_mass_kg': float(soil.mass),
        'metric_point_mass_kg': float(soil.metric_mass), 'point_volume_m3': float(soil.point_volume),
        'material': dict(soil.material), 'sleeping': bool(soil.sleeping),
        'sleep_speed': float(soil.sleep_speed),
        'max_particle_speed_m_s': float(soil.max_particle_speed),
        'peak_link_force_N': float(soil.peak_force),
        'last_link_force_N': np.linalg.norm(last_force[:, :3], axis=1).tolist() if last_force.size else [],
        'bodies': list(soil.body_paths), 'colliders': list(soil.collision_paths),
        'static_ccd_hits_last_report': int(soil.ccd_hit_count),
        'sand_floor_z': float(runtime['SAND_FLOOR_Z']),
        'sand_center_xy': [float(runtime.get('SAND_CENTER_X', float('nan'))),
                           float(runtime.get('SAND_CENTER_Y', float('nan')))],
        'mpm_hz_env': os.environ.get('EXCAVATOR_MPM_HZ'),
        'metric_positions': _encode(metric),
    }


def serve(port):
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(('127.0.0.1', port))
    server.listen(1)
    print(f'[STATIC DRIFT PROBE] read-only snapshot channel on 127.0.0.1:{port}', flush=True)
    while True:
        conn, _ = server.accept()
        with conn:
            try:
                while True:
                    request = _read(conn)
                    if request.get('type') != 'material_snapshot':
                        _write(conn, {'type': 'error', 'error': f'unsupported request {request!r}'})
                        continue
                    try:
                        _write(conn, snapshot())
                    except Exception as exc:  # report, never disturb the simulator
                        _write(conn, {'type': 'error', 'error': f'{type(exc).__name__}: {exc}'})
            except (ConnectionError, OSError):
                continue


def main():
    target = os.environ['EXCAVATOR_STATIC_DRIFT_TARGET']
    port = int(os.environ['EXCAVATOR_STATIC_DRIFT_PROBE_PORT'])
    threading.Thread(target=serve, args=(port,), name='static-drift-probe', daemon=True).start()
    # Reproduce direct execution: argv[0] and sys.path[0] belong to the target.
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or '.') != here]
    sys.path.insert(0, os.path.dirname(os.path.abspath(target)))
    sys.argv = [target, *sys.argv[1:]]
    runpy.run_path(target, run_name='__main__')


if __name__ == '__main__':
    main()
