"""Repair Scene 79's archived footprint and adopt the live test40 workers."""
import argparse
import ast
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def load_controller(output):
    path = output / "frozen_sources/scripts/eval_repaired_history40_test.py"
    spec = importlib.util.spec_from_file_location("sealed_scene79_controller", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare(output):
    import numpy as np
    native = load_controller(output)
    repair = output / "scene79_initialization_repair_20261128"
    if repair.exists():
        raise ValueError("Repair already exists; preserve its evidence instead of overwriting it")
    manifest = native.read(output / "manifest.json")
    scene = next(s for s in manifest["scenes"] if s["source_export_episode"] == 79)
    reference = native.read(scene["reference"])
    for path, expected in reference["provenance"]["source_evidence"].items():
        if native.digest(path) != expected:
            raise ValueError("Original scene evidence changed: " + path)
    meta = native.read(reference["provenance"]["source_meta"])
    polygon = meta["scene_randomization"]["applied"]["scene_context"]["sand_polygon_xy"]
    repair.mkdir()
    frozen = repair / "frozen_sources"
    shutil.copytree(output / "frozen_sources", frozen, symlinks=True)
    changes = ["ExcavatorVLA-smolvla/run_simulation.py",
               "ExcavatorVLA-smolvla/excavator_common/recorded_sand_profile.py"]
    for relative in changes:
        shutil.copy2(ROOT / relative, frozen / relative)
    reference["profile"]["sand_polygon_xy"] = polygon
    repaired_reference = repair / "export_episode_0079.json"
    native.write(repaired_reference, reference)

    # Exercise the production layout and height functions without starting Isaac.
    app = frozen / "ExcavatorVLA-smolvla/scripts/excavator_app"
    spec = importlib.util.spec_from_file_location("repaired_soil_grid", app / "newton_mpm_soil.py")
    soil = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(soil)
    sys.path.insert(0, str(ROOT / "ExcavatorVLA-smolvla"))
    from excavator_common.recorded_sand_profile import restore_recorded_sand_polygon
    state = SimpleNamespace(SAND_SOURCE_POLYGON_XY=np.array(polygon, np.float32),
        SAND_SOURCE_FACE_POLYGONS_XY=None, SAND_CENTER_X=reference["profile"]["sand_xy"][0],
        SAND_CENTER_Y=reference["profile"]["sand_xy"][1])
    restore_recorded_sand_polygon(state, polygon, reference["profile"]["sand_xy"])
    height = next(n for n in ast.parse((app / "sand_site_runtime.py").read_text()).body
                  if isinstance(n, ast.FunctionDef) and n.name == "initial_sand_height_xy_batch")
    scope = dict(vars(state), np=np, SAND_FLOOR_Z=0., PILE_HEIGHT=min(6.5, 3 * 9**.35),
        PILE_CONE_EXPONENT=1., PILE_GAUSSIAN_BLEND=1., PILE_RIM_HEIGHT_FRACTION=.82,
        RIPPLE_AMP=.018, NOISE_SEED=27, NOISE_AMP=.010,
        is_inside_diggable_xy_batch=lambda x, y: np.ones(x.shape, bool))
    exec(compile(ast.Module(body=[height], type_ignores=[]), "<frozen height>", "exec"), scope)
    points = np.array(polygon, np.float32)
    low, high = points.min(0), points.max(0)
    scope["current_sand_footprint_bbox_xy"] = lambda: (
        float(low[0]), float(high[0]), float(low[1]), float(high[1]))
    _, layers, dx, dy, _ = soil.material_layout(scope, .75 * .2)
    expected = meta["repeat_baseline"]["soil"]["mpm"]
    if int(layers.sum()) != expected["metric_points"] or not np.isclose(
            dx * dy * .15, expected["point_volume_m3"], rtol=1e-12, atol=0):
        raise ValueError("Restored footprint did not reproduce the archived sampling grid")
    snapshot = dict(native.read(output / "source_snapshot.json")["files"])
    for relative in changes:
        snapshot[relative] = native.digest(frozen / relative)
    native.write(repair / "source_snapshot.json", {"root": str(frozen), "files": snapshot})
    report = dict(status="sampling_preflight_passed", created_utc=native.now(),
        source_export_episode=79, frozen_root=str(frozen),
        original_reference=scene["reference"], original_reference_sha256=scene["reference_sha256"],
        reference=str(repaired_reference), reference_sha256=native.digest(repaired_reference),
        expected_metric_points=expected["metric_points"],
        expected_metric_point_mass_kg=expected["metric_point_mass_kg"],
        reconstructed_metric_points=int(layers.sum()),
        reconstructed_point_volume_m3=dx * dy * .15,
        patch_files=changes, model_actions_and_success_criteria_changed=False,
        scope="Restore only archived float32 footprint vertices before sampling; live mass/count/backend checks remain strict.",
        gpu_policy="Finish in-flight episodes, then prioritize SmolVLA Scene79 on the first free GPU; PI05 Scene79 uses the same repair.")
    native.write(repair / "manifest.json", report)
    print(json.dumps(report), flush=True)


def process_alive(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return fields[0] != "Z"
    except FileNotFoundError:
        return False


class AdoptedProcess:
    def __init__(self, pid):
        self.pid = pid

    def poll(self):
        return None if process_alive(self.pid) else 0


def probe(output, gpu):
    """Validate only live scene initialization; never record a model outcome."""
    native = load_controller(output)
    repair = output / "scene79_initialization_repair_20261128"
    plan = native.read(repair / "manifest.json")
    manifest = native.read(output / "manifest.json")
    frozen = Path(plan["frozen_root"])
    manifest["frozen_root"] = str(frozen)
    inventory = subprocess.run(["nvidia-smi", "-i", gpu,
        "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True).stdout.strip().split(",")
    if int(inventory[1]) < 7400:
        raise RuntimeError("Not enough spare memory for an independent simulator-only probe")
    os.environ.update(native.environment(output, manifest))
    os.environ["CUDA_VISIBLE_DEVICES"] = inventory[0].strip()
    sys.path[:0] = [str(frozen / "scripts"), str(frozen / "ExcavatorVLA-smolvla")]
    from success_eval_runtime import SimulatorSession
    from excavator_common.bridge_protocol import read_json, write_json
    from excavator_common.simulation_settings import apply_simulation_settings
    from repeat_eval import make_repeated_task
    original = output / "jobs/smolvla/scene_0079/attempt_02/evaluation"
    config = native.read(original / "config.json")
    apply_simulation_settings(config["simulation_settings"])
    reference = native.read(plan["reference"])
    folder = repair / "live_initialization_probe"
    folder.mkdir()
    profile = folder / "scene_profile.json"
    native.write(profile, reference["profile"])

    def exchange(sock, message):
        write_json(sock, message)
        reply = read_json(sock)
        if reply.get("type") == "error" or reply.get("ok") is False:
            raise RuntimeError(reply)
        return reply

    command = [str(frozen / "run_isaac_python.sh"),
        str(frozen / "ExcavatorVLA-smolvla/run_simulation.py"),
        "--sand-amount", str(reference["sand_amount"]), "--active-cuda-gpu", "0",
        "--cpu-threads", "8", "--robot-initial-joints-deg", *map(str, reference["initial_joints_deg"]),
        "--headless", "--idle-ui-hz", ".1", "--render-every-physics-step",
        "--scene-profile", str(profile),
        "--state27-dig-target-world", *map(str, reference["dig_target_xyz"]),
        "--state27-unload-target-world", *map(str, reference["profile"]["unload_landing_xyz"]),
        "--task-text", reference["task"]]
    session = SimulatorSession(command, frozen / "ExcavatorVLA-smolvla",
        folder / "simulator.log", True, exchange, reuse_process=False)
    report = dict(status="starting", scope="initialization only, excluded from all success rates",
                  model_inference_calls=0, gpu_uuid=inventory[0].strip(), started_utc=native.now())
    native.write(folder / "report.json", report)
    try:
        report.update(session.prepare(20261135))
        scene = exchange(session.sock, {"type": "scene_context"})
        if scene["simulation_settings"] != config["simulation_settings"]:
            raise ValueError("Probe settings differ from the original evaluation")
        contract = native.read(original / "episodes/episode_0001/contract.json")["request"]
        contract["observation_context"] = dict(scene["observation_context"],
            allow_task_goal_updates=True, goal_revision=0)
        ack = exchange(session.sock, contract)
        if ack.get("type") != "handshake_ack":
            raise ValueError("Initialization handshake failed")
        reply = exchange(session.sock, {"joint_velocities": [0.] * 4})
        native.write(folder / "initial_observation.json", reply)
        # Use the original strict checker, not a new tolerance or remapped IDs.
        make_repeated_task(config["repeat_spec"], reply)
        material = reply["evaluation_particle_ids"]
        report.update(status="passed", completed_utc=native.now(),
            metric_points=material["particle_count"],
            metric_point_mass_kg=material["metric_point_mass_kg"],
            strict_original_material_check="passed", policy_actions_executed=0)
    except Exception as exc:
        report.update(status="error", error=str(exc), completed_utc=native.now())
        raise
    finally:
        session.close()
        report["simulator_closed"] = True
        native.write(folder / "report.json", report)
        print(json.dumps(report), flush=True)


def run(output):
    native = load_controller(output)
    repair = output / "scene79_initialization_repair_20261128"
    plan = native.read(repair / "manifest.json")
    snapshot = native.read(repair / "source_snapshot.json")

    def check_patch():
        for relative, expected in snapshot["files"].items():
            if native.digest(Path(plan["frozen_root"]) / relative) != expected:
                raise ValueError("Repaired source changed: " + relative)
        if native.digest(plan["reference"]) != plan["reference_sha256"]:
            raise ValueError("Repaired reference changed")

    check_patch()
    previous = native.read(output / "status.json")
    pid = previous["controller_pid"]
    command_line = Path(f"/proc/{pid}/cmdline").read_bytes().decode().replace("\0", " ")
    if str(output / "resume_20261128.py") not in command_line:
        raise ValueError("Refuse to hand off an unexpected controller")
    os.kill(pid, signal.SIGSTOP)
    try:
        previous = native.read(output / "status.json")
        active = previous["active"]
        children = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True)
        live_children = {int(v) for v in children.stdout.split()}
        expected_children = {v["child_pid"] for v in active.values() if process_alive(v["child_pid"])}
        if live_children != expected_children:
            raise ValueError("Controller has an unpublished child; retry the safe handoff")
        native.write(repair / "handoff_previous_status.json", previous)
    except BaseException:
        os.kill(pid, signal.SIGCONT)
        raise
    # The episode launchers own separate process groups and keep running.
    os.kill(pid, signal.SIGKILL)
    while process_alive(pid):
        time.sleep(.05)

    original_command = native.command

    def command(output_arg, manifest, model, scene, attempt, gpu):
        if scene["source_export_episode"] != 79:
            return original_command(output_arg, manifest, model, scene, attempt, gpu)
        runtime = dict(manifest, frozen_root=plan["frozen_root"])
        cmd = original_command(output_arg, runtime, model, scene, attempt, gpu)
        return ["/usr/bin/env", "EXCAVATOR_PROJECT_ROOT=" +
                str(Path(plan["frozen_root"]) / "ExcavatorVLA-smolvla"), *cmd]

    native.command = command

    class Controller(native.Controller):
        def __init__(self):
            super().__init__(output)
            self.started_utc = previous["started_utc"]
            for scene in self.manifest["scenes"]:
                if scene["source_export_episode"] == 79:
                    scene.update(reference=plan["reference"], reference_sha256=plan["reference_sha256"])
            # Keep the infrastructure history; this explicit repair authorizes
            # a new attempt for Scene79, never replaying completed model failures.
            self.errors = previous.get("infrastructure_errors", [])
            for gpu, job in active.items():
                key = (job["policy"], job["source_export_episode"])
                if key not in self.completed:
                    self.claimed.add(key)
                    self.active[gpu] = {k: v for k, v in job.items() if k != "progress"}
                    self.processes[gpu] = AdoptedProcess(job["child_pid"])
            self.adopted = dict(self.active)

        def verify_sources(self):
            super().verify_sources()
            check_patch()

        def publish(self):
            with self.guard:
                result = super().publish()
                result["scene79_initialization_repair"] = dict(
                    manifest=str(repair / "manifest.json"),
                    next_free_gpu_priority="smolvla_scene_0079",
                    strict_original_material_and_success_checks=True)
                native.write(output / "status.json", result)
                native.write(output / "summary.json", result)
                if result["status"] == "completed":
                    native.write(output / "completion.json", result)
                return result

        def worker(self, gpu, preferred):
            job = self.adopted.get(gpu)
            if job:
                key = (job["policy"], job["source_export_episode"])
                attempt = Path(job["attempt"])
                try:
                    while process_alive(job["child_pid"]):
                        if self.stop.wait(10):
                            return
                        self.publish()
                    scene = next(s for s in self.manifest["scenes"]
                                 if s["source_export_episode"] == key[1])
                    result = native.verify_attempt(output, self.manifest, key[0], scene, attempt)
                    native.write(attempt / "handoff_verification.json", dict(
                        status="passed", verified_utc=native.now(),
                        original_launcher_pid=job["child_pid"], episode_restarted=False))
                    with self.guard:
                        self.completed[key] = result
                    print(native.now(), "adopted_completed", key, result["task_success"], flush=True)
                except Exception as exc:
                    error = dict(policy=key[0], source_export_episode=key[1],
                                 attempt=str(attempt), error=str(exc), updated_utc=native.now())
                    native.write(attempt / "controller_error.json", error)
                    with self.guard:
                        self.errors.append(error)
                        self.exhausted.add(key)
                    print(native.now(), "adopted_infrastructure_error", error, flush=True)
                finally:
                    with self.guard:
                        self.active.pop(gpu, None)
                        self.processes.pop(gpu, None)
                        self.claimed.discard(key)
                        self.publish()
            # Give the repaired final SmolVLA scene the first available slot.
            super().worker(gpu, "smolvla")

    controller = Controller()
    native.write(repair / "handoff.json", dict(status="adopted", updated_utc=native.now(),
        old_controller_pid=pid, new_controller_pid=os.getpid(),
        continued_episode_pids=[v["child_pid"] for v in active.values()],
        preserved_completed_rollouts=len(controller.completed), episode_restarts=0))
    print(native.now(), "scene79 repair queued; adopted", active, flush=True)
    controller.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.prepare:
        prepare(output)
    elif args.probe:
        probe(output, args.gpu)
    else:
        run(output)
