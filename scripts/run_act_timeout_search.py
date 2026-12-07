"""Time-bounded, audited search for ACT ten-cycle completion."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
import time

from eval_smolvla_repeat40 import atomic_json, digest, now, read
from run_act_timeout_followup import FROZEN, ROOT, RUNS, RUNTIME, inventory, verify_evaluator
import evaluate_act_timeout_recovery as comparison

SCENES = (50, 80, 143, 152, 162)
CONTROL = 112


def train_mixture(output, name, fraction, gpu):
    directory = output / "models" / name
    status = directory / "status.json"
    if status.is_file() and read(status)["status"] == "trained":
        return Path(read(status)["checkpoint"])
    marker = output / f"{name}_gpu"
    marker.mkdir(exist_ok=True)
    comparison.wait_for_gpu(gpu, marker)
    args = [str(RUNTIME), "-B", "-u", str(ROOT / "scripts/train_act_loaded_recovery.py"),
            str(RUNS / "act_redig_collection_20261202_01"), str(directory),
            "--focus", "redig", "--steps", "600", "--recovery-fraction", str(fraction),
            "--extra-collection", str(RUNS / "act_loaded_recovery_collection_20261201_02"), "loaded_swing",
            "--extra-collection", str(RUNS / "act_empty_return_collection_20261203_01"), "empty_return"]
    with (output / f"{name}.train.log").open("a") as log:
        subprocess.run(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "OMP_NUM_THREADS": "4"})
    return Path(read(status)["checkpoint"])


def specs(model_dir, model, execution, stage, scenes, lanes, seed_change):
    comparison.HDR = FROZEN
    comparison.LANES = tuple((gpu, tuple(scene for scene in assigned if scene in scenes)) for gpu, assigned in lanes)
    base = model_dir / stage
    manifest = comparison.prepare(base, model)
    manifest["jobs"] = [job for job in manifest["jobs"] if job["arm"] == "candidate"]
    for job in manifest["jobs"]:
        command = job["command"]
        command[command.index("--replan-interval") + 1] = str(execution)
        if seed_change:
            command[command.index("--seed") + 1] = str(seed_change + job["scene"])
    manifest["scope"] = "Pure ACT ten-cycle evaluation on fixed scene/gpu/seed per comparison stage."
    verify_evaluator(manifest)
    return manifest


def run_trial(gpu, base_manifest, job, name, stage, deadline):
    if deadline - time.time() < 75 * 60:
        return {"name": name, "stage": stage, "scene": job["scene"], "status": "insufficient_time"}
    for attempt in (1, 2):
        folder = Path(job["folder"])
        if attempt == 2:
            folder = folder.with_name("scene_retry_02")
        manifest = {**base_manifest, "jobs": [{**job, "folder": str(folder), "command": job["command"].copy()}]}
        argv = manifest["jobs"][0]["command"]
        argv[argv.index("--output") + 1] = str(folder / "evaluation")
        try:
            if (folder / "status.json").is_file() and read(folder / "status.json")["status"] != "completed":
                continue
            if not folder.exists():
                comparison.run_lane(gpu, manifest)
            diagnosis = read(folder / "diagnosis.json")
            audit = read(folder / "model_actions.json")
            if audit["status"] != "passed" or diagnosis["steps"] != audit["steps"]:
                raise ValueError("Invalid model-only evidence")
            return {"name": name, "stage": stage, "scene": job["scene"], "status": "completed",
                    "finished_cycles": diagnosis["completed"], "qualified_cycles": diagnosis["successful"],
                    "full_task_passed": diagnosis["task_success"], "steps": diagnosis["steps"],
                    "seed": int(argv[argv.index("--seed") + 1]), "gpu": gpu, "evidence": str(folder / "diagnosis.json")}
        except Exception as error:
            if attempt == 2 or deadline - time.time() < 75 * 60:
                return {"name": name, "stage": stage, "scene": job["scene"], "status": "infrastructure_error",
                        "error": repr(error)}
    return {"name": name, "stage": stage, "scene": job["scene"], "status": "missing_result"}


def run_stage(output, lanes, candidates, stage, order, scenes, seed, deadline):
    tasks = {gpu: [] for gpu, _ in lanes}
    for name in order:
        model, execution = candidates[name]
        manifest = specs(output / "runs" / name, model, execution, stage, scenes, lanes, seed)
        for job in manifest["jobs"]:
            tasks[job["gpu"]].append((manifest, job, name))
    results = []

    def worker(gpu):
        for manifest, job, name in tasks[gpu]:
            result = run_trial(gpu, manifest, job, name, stage, deadline)
            yield result

    def consume(gpu):
        for result in worker(gpu):
            directory = output / "records"
            file = directory / f"{stage}_{result['name']}_{result['scene']:04d}.json"
            atomic_json(file, result)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(consume, gpu) for gpu, _ in lanes]
        while not all(future.done() for future in futures):
            results = [read(p) for p in sorted((output / "records").glob(f"{stage}_*.json"))]
            atomic_json(output / "status.json", {"status": stage, "done": len(results),
                "total": sum(map(len, tasks.values())), "stage_results": results, "updated_utc": now()})
            time.sleep(15)
        for future in futures:
            future.result()
    return [read(p) for p in sorted((output / "records").glob(f"{stage}_*.json"))]


def rank(names, rows, scenes, phases, require_control):
    wanted = {(scene, stage) for stage, group in phases.items() for scene in group}
    reports = []
    for name in names:
        valid = [r for r in rows if r["name"] == name and r["status"] == "completed"]
        found = {(r["scene"], r["stage"]) for r in valid}
        guard = [r for r in valid if r["scene"] == CONTROL]
        selected = [r for r in valid if r["scene"] in scenes]
        reports.append({"name": name, "complete_panel": wanted <= found,
            "control_passed": bool(guard) and all(r["full_task_passed"] for r in guard),
            "timeout_scenes_completed": sum(r["finished_cycles"] == 10 for r in selected),
            "timeout_tests": len(selected), "finished_cycles": sum(r["finished_cycles"] for r in selected),
            "qualified_cycles": sum(r["qualified_cycles"] for r in selected),
            "full_task_passes": sum(r["full_task_passed"] for r in selected)})
    return sorted(reports, key=lambda r: (r["complete_panel"], r["control_passed"] if require_control else True,
        r["timeout_scenes_completed"], r["finished_cycles"], r["qualified_cycles"], r["full_task_passes"]), reverse=True)


def checkpoint(experiment):
    return Path(read(RUNS / experiment / "status.json")["checkpoint"])


def search(output, deadline, dry_run):
    gpus = inventory()
    if len(gpus) != 2:
        raise ValueError("Expected two physical GPUs")
    lanes = ((gpus[0], (80, 143, 112)), (gpus[1], (152, 50, 162)))
    redig = checkpoint("act_redig_finetune_20261202_01")
    candidates = {
        "velocity_8k": (comparison.SOURCE, 3),
        "late_dig": (checkpoint("act_late_dig_finetune_20261202_01"), 3),
        "redig": (redig, 3), "redig_exec1": (redig, 1), "redig_exec2": (redig, 2),
    }
    if dry_run:
        proto = specs(output, redig, 1, "preflight", {80, 152}, lanes, 2026120300)
        assert len(proto["jobs"]) == 2 and all("--replan-interval" in j["command"] for j in proto["jobs"])
        print("Validated fixed evaluator, two independent lanes, original 5000-step ten-cycle budget")
        return
    output.mkdir(parents=True, exist_ok=True)
    (output / "records").mkdir(exist_ok=True)
    (output / "models").mkdir(exist_ok=True)
    (output / "runs").mkdir(exist_ok=True)
    atomic_json(output / "plan.json", {"deadline_utc": datetime.fromtimestamp(deadline, timezone.utc).isoformat(),
        "devices": lanes, "selection": "10-cycle completions, then total completed and qualified cycles; 112 must pass.",
        "pure_model_actions": True, "screen": [80, 152], "expansion": [112, 143, 50, 162],
        "confirmation": [112, 143, 50, 80, 152, 162], "fresh_seed_base": 2026120300})
    atomic_json(output / "status.json", {"status": "training_mixtures", "pid": os.getpid(), "updated_utc": now()})
    with ThreadPoolExecutor(max_workers=2) as pool:
        mix = {name: pool.submit(train_mixture, output, name, fraction, gpu)
               for name, fraction, gpu in (("mixed_20", .20, gpus[0]), ("mixed_08", .08, gpus[1]))}
        for name, future in mix.items():
            try:
                candidates[name] = (future.result(), 3)
            except Exception as error:
                atomic_json(output / f"{name}_error.json", {"error": repr(error)})
    atomic_json(output / "candidates.json", {name: {"checkpoint": str(path), "execute_steps": steps,
        "model_sha256": digest(path / "model.safetensors")} for name, (path, steps) in candidates.items()})
    order = [name for name in ("mixed_20", "redig_exec1", "mixed_08", "redig_exec2", "redig", "late_dig", "velocity_8k")
             if name in candidates]
    a = run_stage(output, lanes, candidates, "screen", order, {80, 152}, None, deadline)
    screen = rank(order, a, SCENES, {"screen": {80, 152}}, False)
    atomic_json(output / "screen_ranking.json", screen)
    shortlist = [r["name"] for r in screen if r["complete_panel"]][:3]
    if not shortlist:
        raise RuntimeError("No fully audited screening candidate")
    b = run_stage(output, lanes, candidates, "expansion", shortlist, {112, 143, 50, 162}, None, deadline)
    panel = {"screen": {80, 152}, "expansion": {112, 143, 50, 162}}
    expanded = rank(shortlist, a + b, SCENES, panel, True)
    atomic_json(output / "expansion_ranking.json", expanded)
    finalists = [r["name"] for r in expanded if r["complete_panel"] and r["control_passed"]][:2]
    c = run_stage(output, lanes, candidates, "confirmation", finalists, set(SCENES) | {CONTROL}, 2026120300, deadline) if finalists else []
    full_panel = {**panel, "confirmation": set(SCENES) | {CONTROL}}
    confirmed = rank(finalists, a + b + c, SCENES, full_panel, True)
    winner = next((r for r in confirmed if r["complete_panel"] and r["control_passed"]), None)
    confidence = "two_seeds_full_panel"
    if winner is None:
        confidence = "one_seed_full_panel"
        failed_retention = {r["name"] for r in c if r["scene"] == CONTROL and r["status"] == "completed" and not r["full_task_passed"]}
        winner = next((r for r in expanded if r["complete_panel"] and r["control_passed"] and r["name"] not in failed_retention), None)
    if winner is None:
        recommendation = {"name": "velocity_8k", "reason": "No candidate verified across the original seeds and 112 control."}
    else:
        path, steps = candidates[winner["name"]]
        recommendation = {**winner, "checkpoint": str(path), "execute_steps": steps, "evidence_level": confidence}
    atomic_json(output / "selection.json", {"recommendation": recommendation, "confirmation": confirmed,
        "expansion": expanded, "screen": screen, "fresh_results": c, "finished_utc": now()})
    atomic_json(output / "status.json", {"status": "completed", "recommendation": recommendation, "finished_utc": now()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--deadline", required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    try:
        search(args.output.resolve(), datetime.fromisoformat(args.deadline).timestamp(), args.check_only)
    except Exception as error:
        if not args.check_only and args.output.exists():
            atomic_json(args.output / "status.json", {"status": "search_error", "error": repr(error), "updated_utc": now()})
        raise
