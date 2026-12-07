"""Run two contingency experiments only when the current ACT trials add no completed scene."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from threading import Lock
import time

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs/experiments"
FROZEN = RUNS / "act_loaded_recovery_finetune_20261201_01/closed_loop_runtime"
sys.path.insert(0, str(FROZEN))

from eval_smolvla_repeat40 import atomic_json, digest, now, read
import evaluate_act_timeout_recovery as comparison

RUNTIME = RUNS / "act_training_alternatives_runtime_20261119_01/python"
REDIG = RUNS / "act_redig_timeout_extension_20261203_01"
EMPTY = RUNS / "act_empty_return_closedloop_20261203_01"
COLLECTION = RUNS / "act_empty_return_collection_20261203_01"
TARGETS = {"50", "80", "152"}
PREPARE_LOCK = Lock()


def active(pid):
    proc = Path("/proc") / str(pid) / "stat"
    try:
        return proc.read_text().rsplit(")", 1)[-1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def results(output):
    states = {}
    completed = {}
    for directory in (REDIG, EMPTY):
        path = directory / "status.json"
        if not path.is_file():
            watcher = read(COLLECTION / "validation_watch.json")["pid"]
            audit = COLLECTION / "training_data_audit.json"
            if active(watcher):
                states[directory.name] = "waiting_for_candidate"
            elif audit.is_file() and not read(audit)["eligible_parents"]:
                states[directory.name] = "no_verified_training_clips"
            else:
                trainer = RUNS / "act_empty_return_finetune_20261203_01/status.json"
                if trainer.is_file() and read(trainer)["status"] == "trained" and not read(trainer)["offline_gate_passed"]:
                    states[directory.name] = "candidate_failed_offline_comparison"
                else:
                    raise RuntimeError("Empty-return evaluation pipeline stopped without a verified disposition")
            continue
        status = read(path)
        phase = status["status"]
        states[directory.name] = phase
        if phase == "queued_or_evaluating" and not active(status["pid"]):
            raise RuntimeError(f"Evaluation controller disappeared: {directory}")
        if phase == "evaluation_error":
            raise RuntimeError(f"An infrastructure error interrupted {directory}")
        summary = directory / "summary.json"
        if summary.is_file():
            for scene, pair in read(summary)["scenes"].items():
                case = pair.get("candidate", {})
                if scene in TARGETS and case.get("status") == "completed":
                    completed[f"{directory.name}/{scene}"] = case["completed"]
    atomic_json(output / "trigger_evidence.json", {"states": states, "completed_cycles": completed})
    if any(value == 10 for value in completed.values()):
        return "improvement_observed"
    if all(state in {"completed", "no_verified_training_clips", "candidate_failed_offline_comparison"}
           for state in states.values()):
        if not TARGETS <= {key.rsplit("/", 1)[1] for key in completed if key.startswith(REDIG.name)}:
            raise ValueError("The primary candidate lacks complete timeout evidence")
        return "no_new_ten_cycle_completion"
    return None


def inventory():
    listing = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True)
    return listing.strip().splitlines()


def verify_evaluator(manifest):
    for name, value in read(FROZEN / "source_manifest.json")["isolated"].items():
        if digest(FROZEN / name) != value:
            raise ValueError(f"Original frozen evaluation source changed: {name}")
    comparison.assert_protected(manifest)


def evaluate(output, checkpoint, gpu, replan):
    # Both schemes use the same references, seeds, and task budget.
    with PREPARE_LOCK:
        comparison.HDR = FROZEN
        comparison.LANES = ((gpu, (80, 152)),)
        manifest = comparison.prepare(output, checkpoint)
    manifest["jobs"] = [job for job in manifest["jobs"] if job["arm"] == "candidate"]
    manifest["scope"] = f"Pure ACT actions, ten-cycle timeout diagnostic, fixed execution depth {replan}."
    for job in manifest["jobs"]:
        argv = job["command"]
        argv[argv.index("--replan-interval") + 1] = str(replan)
    verify_evaluator(manifest)
    output.mkdir(exist_ok=False)
    atomic_json(output / "manifest.json", manifest)
    atomic_json(output / "status.json", {"status": "evaluating", "pid": os.getpid()})
    try:
        comparison.run_lane(gpu, manifest)
    finally:
        result = comparison.summarize(output, manifest)
        atomic_json(output / "status.json", {"status": "completed" if result["completed_runs"] == 2 else "evaluation_error",
                                             "completed_runs": result["completed_runs"], "updated_utc": now()})
    return result


def run_mixed(output, gpu):
    checkpoint_root = output / "mixed_model"
    trainer = ROOT / "scripts/train_act_loaded_recovery.py"
    args = [str(RUNTIME), "-B", "-u", str(trainer), str(RUNS / "act_redig_collection_20261202_01"),
            str(checkpoint_root), "--focus", "redig", "--extra-collection",
            str(RUNS / "act_loaded_recovery_collection_20261201_02"), "loaded_swing", "--steps", "600"]
    candidate_data = COLLECTION / "training_features/status.json"
    if candidate_data.is_file() and read(candidate_data)["status"] == "ready_for_training":
        args.extend(["--extra-collection", str(COLLECTION), "empty_return"])
    # Check GPU immediately before launching and use only this lane.
    marker = output / "mixed_gpu"
    marker.mkdir()
    comparison.wait_for_gpu(gpu, marker)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4"}
    with (output / "mixed_training.log").open("w") as log:
        subprocess.run(args, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    trained = read(checkpoint_root / "status.json")
    if not trained["offline_gate_passed"]:
        return {"status": "offline_comparison_failed", "model": str(checkpoint_root)}
    return evaluate(output / "mixed_eval", Path(trained["checkpoint"]), gpu, 3)


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    gpus = inventory()
    if len(gpus) != 2:
        raise ValueError("Expected the two evaluation GPUs")
    while True:
        atomic_json(output / "status.json", {"status": "waiting_for_current_evaluations", "pid": os.getpid(),
                                              "updated_utc": now()})
        decision = results(output)
        if decision is not None:
            break
        time.sleep(30)
    atomic_json(output / "status.json", {"status": decision, "pid": os.getpid(), "updated_utc": now()})
    if decision == "improvement_observed":
        return
    redig = Path(read(RUNS / "act_redig_finetune_20261202_01/status.json")["checkpoint"])
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = {"mixed_recovery": pool.submit(run_mixed, output, gpus[1]),
                   "one_step_execution": pool.submit(evaluate, output / "one_step_eval", redig, gpus[0], 1)}
        while pending:
            states = {name: "running" for name in pending}
            for name, future in list(pending.items()):
                if future.done():
                    try:
                        atomic_json(output / f"{name}_result.json", future.result())
                    except Exception as error:
                        atomic_json(output / f"{name}_result.json", {"status": "error", "error": repr(error)})
                    del pending[name]
            atomic_json(output / "status.json", {"status": "testing_backup_schemes" if pending else "backup_schemes_finished",
                                                  "active": states if pending else {}, "updated_utc": now()})
            if pending:
                time.sleep(20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        run(args.output.resolve())
    except Exception as error:
        atomic_json(args.output / "status.json", {"status": "blocked", "error": repr(error), "updated_utc": now()})
        raise
