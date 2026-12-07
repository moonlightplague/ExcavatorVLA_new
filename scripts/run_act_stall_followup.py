"""Compare two ACT memory fine-tunes on the scene 143 eighth-cycle stall."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import shutil

from run_act_timeout_search import (
    RUNS, atomic_json, checkpoint, comparison, digest, inventory, now, read, run_trial, specs,
)
from safetensors.torch import load_file, save_file
import torch


def blend(output, mixed, other, share):
    weights = load_file(str(mixed / "model.safetensors"))
    update = load_file(str(other / "model.safetensors"))
    if weights.keys() != update.keys():
        raise ValueError("ACT checkpoint keys differ")
    for name, tensor in weights.items():
        if name.startswith("model.memory_adapter."):
            weights[name] = torch.lerp(tensor, update[name], share)
        elif not torch.equal(tensor, update[name]):
            raise ValueError(f"Unexpected difference outside ACT memory adapter: {name}")
    output.mkdir(parents=True, exist_ok=False)
    for path in mixed.iterdir():
        if path.is_file() and path.name not in ("model.safetensors", "benchmark_provenance.json"):
            shutil.copy2(path, output / path.name)
    save_file(weights, str(output / "model.safetensors"))
    provenance = read(mixed / "benchmark_provenance.json")
    provenance["adapter_interpolation"] = [
        {"checkpoint": str(path), "sha256": digest(path / "model.safetensors"), "weight": weight}
        for path, weight in ((mixed, 1 - share), (other, share))
    ]
    atomic_json(output / "benchmark_provenance.json", provenance)
    return output


def run(output, deadline):
    output.mkdir(parents=True, exist_ok=False)
    status = output / "status.json"
    atomic_json(status, {"status": "preparing", "updated_utc": now()})
    torch.set_num_threads(4)
    try:
        primary, secondary = inventory()
        lanes = ((primary, (143, 112)), (secondary, ()))
        mixed = RUNS / "act_timeout_search_24h_20261203_01/models/mixed_08/checkpoint/pretrained_model"
        models = {
            "late_dig_blend": blend(output / "late_dig_blend", mixed, checkpoint("act_late_dig_finetune_20261202_01"), .5),
            "baseline_blend": blend(output / "baseline_blend", mixed, comparison.SOURCE, .5),
        }
        results = []
        for scene in (143, 112):
            names = list(models) if scene == 143 else [
                name for name in models if any(row["name"] == name and row.get("finished_cycles") == 10 for row in results)
            ]
            for name in names:
                trials = []
                for label, seed in (("original", None), ("fresh", 2026120300)):
                    manifest = specs(output / "runs" / name, models[name], 3, label, {scene}, lanes, seed)
                    job = manifest["jobs"][0]
                    trials.append((manifest, job, label))
                with ThreadPoolExecutor(max_workers=2) as pool:
                    futures = []
                    for gpu, (manifest, job, label) in zip((primary, secondary), trials):
                        argv = job["command"]
                        argv[argv.index("--gpus") + 1] = gpu
                        job["gpu"] = gpu
                        futures.append(pool.submit(run_trial, gpu, manifest, job, name, label, deadline))
                    atomic_json(status, {"status": "evaluating", "candidate": name, "scene": scene,
                                         "results": results, "updated_utc": now()})
                    for future in futures:
                        results.append(future.result())
                        atomic_json(status, {"status": "evaluating", "candidate": name, "scene": scene,
                                             "results": results, "updated_utc": now()})
        atomic_json(status, {"status": "completed", "results": results, "updated_utc": now()})
    except Exception as error:
        atomic_json(status, {"status": "error", "error": repr(error), "updated_utc": now()})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--deadline", required=True)
    args = parser.parse_args()
    run(args.output.resolve(), datetime.fromisoformat(args.deadline).timestamp())
