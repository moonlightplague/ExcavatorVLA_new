"""Fine-tune ACT memory on later-cycle digging, anchored on normal actions."""
import argparse
from copy import deepcopy
import os
from pathlib import Path
import shutil

import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file

from eval_smolvla_repeat40 import atomic_json, digest, now, read
from excavator_vlm.policies.act.inference import load_act
from train_act_loaded_recovery import FROZEN_FEATURE_HASHES, masked_mae, predict, tensors
from train_act_execution_focused import annotations, evaluate
import run_act_training_alternatives as common

SOURCE = common.ROOT / "outputs/experiments/act_training_alternatives_20261119_01/velocity/train/checkpoints/008000/pretrained_model"


def late_masks(ids):
    wanted = set(ids)
    result = {}
    for path in sorted((common.DATA / "data").rglob("*.parquet")):
        columns = ("episode_index", "observation.scoop_index", "observation.stage_current_id", "observation.return_to_pile")
        table = pq.read_table(path, columns=list(columns))
        episode = table["episode_index"][0].as_py()
        if episode in wanted:
            scoop, stage, returning = [np.asarray(table[key].to_pylist()).reshape(-1)[::3] for key in columns[1:]]
            result[episode] = (scoop >= 5) & (stage <= 5) & ~returning.astype(bool)
    if set(result) != wanted:
        raise ValueError("Incomplete late-cycle annotations")
    return result


@torch.no_grad()
def late_mae(memory, validation, std):
    total, count = 0., 0
    for item in validation:
        prediction = predict(memory, item, 0, len(item["features"]))
        keep = item["late"][:, None] & ~item["padding"][:, :3]
        total += ((prediction[:, :3] - item["target"][:, :3]).abs() * std)[keep].sum().item()
        count += int(keep.sum()) * 4
    return total / count


def train(output, device, steps, smoke):
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "status.json", {"status": "loading_data", "updated_utc": now()})
    torch.manual_seed(20261202)
    torch.set_num_threads(4)
    rng = np.random.default_rng(20261202)
    meta = read(SOURCE / "benchmark_provenance.json")
    split = meta["split_manifest"]
    tr, va = split["train"], split["validation"]
    if set(tr) & set(va + split["test"]) or set(va) & set(split["test"]):
        raise ValueError("Data split overlap")
    if smoke:
        tr, va = tr[:4], va[:2]
    notes, late = annotations(va), late_masks(tr + va)
    hashes = read(FROZEN_FEATURE_HASHES)

    def item(episode):
        path = common.CACHE / f"episode_{episode:04d}.npz"
        if digest(path) != hashes[str(episode)]:
            raise ValueError(f"Original ACT feature cache changed: {episode}")
        data = tensors(common.cpu_data(episode), device)
        data["late"] = torch.as_tensor(late[episode], device=device)
        if len(data["late"]) != len(data["features"]):
            raise ValueError(f"Misaligned recovery annotations: {episode}")
        data["anchors"] = np.flatnonzero(late[episode] & np.r_[True, ~late[episode][:-1]])
        return data

    training = [item(episode) for episode in tr]
    validation = []
    for episode in va:
        data, note = item(episode), notes[episode]
        masks = {"ret": note["ret"], "bridge": note["bridge"],
                 "dig": (note["stage"] <= 5) & ~note["ret"], "carry": (note["stage"] >= 6) & ~note["ret"]}
        data.update({k: torch.as_tensor(mask, device=device) for k, mask in masks.items()})
        validation.append(data)
    focused = [data for data in training if len(data["anchors"])]
    if not focused:
        raise ValueError("No later-cycle digging samples")
    policy, _, _ = load_act(SOURCE, device, original_act=True)
    for name, parameter in policy.named_parameters():
        parameter.requires_grad_(name.startswith("model.memory_adapter."))
    memory = policy.model.memory_adapter
    teacher = deepcopy(memory).eval().requires_grad_(False)
    stats = read(SOURCE.parents[2] / "normalization_stats.json")["action"]
    std, mean = (torch.tensor(stats[key], device=device) for key in ("std", "mean"))
    weight = std.new_tensor([2., 2., 2., 1., 1., 1., 1., 1., 1., 1.])[:, None]
    before = {"clean": evaluate(memory, validation, std, mean), "late_dig_executed_mae_rad_s": late_mae(memory, validation, std)}
    atomic_json(output / "baseline_metrics.json", before)
    cfg = {"steps": steps, "source": str(SOURCE), "source_sha256": digest(SOURCE / "model.safetensors"),
           "learning_rate": 1.5e-5, "focused_fraction": .5, "late_dig_loss_multiplier": 3,
           "normal_action_anchor": .35, "train_only_parent_count": len(tr), "validation_parent_count": len(va)}
    atomic_json(output / "manifest.json", cfg)
    optimizer = torch.optim.AdamW(memory.parameters(), lr=cfg["learning_rate"], weight_decay=1e-4)
    for step in range(1, steps + 1):
        losses = []
        for lane in range(4):
            pool = focused if lane < 2 else training
            data = pool[int(rng.integers(len(pool)))]
            width = 64
            maximum = len(data["features"]) - width
            start = int(np.clip(rng.choice(data["anchors"]) - 8, 0, maximum)) if lane < 2 else int(rng.integers(maximum + 1))
            end = start + width
            pred = predict(memory, data, start, end)
            pad, target, late_dig = data["padding"][start:end], data["target"][start:end], data["late"][start:end]
            importance = (1 + 2 * late_dig[:, None, None]) * weight
            loss = masked_mae(pred, target, pad, importance)
            with torch.no_grad():
                anchor = predict(teacher, data, start, end)
            losses.append(loss + .35 * masked_mae(pred, anchor, pad | late_dig[:, None], weight))
        mean_loss = torch.stack(losses).mean()
        optimizer.zero_grad(set_to_none=True)
        mean_loss.backward()
        torch.nn.utils.clip_grad_norm_(memory.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step == steps or step % 50 == 0:
            atomic_json(output / "status.json", {"status": "training", "step": step, "steps": steps,
                                                 "loss": mean_loss.item(), "updated_utc": now()})
    after = {"clean": evaluate(memory, validation, std, mean), "late_dig_executed_mae_rad_s": late_mae(memory, validation, std)}
    after["offline_gate_passed"] = (after["late_dig_executed_mae_rad_s"] < before["late_dig_executed_mae_rad_s"]
        and all(after["clean"][name]["first_action_mae"] <= 1.05 * before["clean"][name]["first_action_mae"]
                for name in ("all", "return", "carry"))
        and after["clean"]["return"]["wrong_active_swing_directions"] <= before["clean"]["return"]["wrong_active_swing_directions"] + 1)
    atomic_json(output / "validation.json", after)
    if smoke:
        atomic_json(output / "status.json", {"status": "smoke_passed"})
        return
    original = load_file(str(SOURCE / "model.safetensors"))
    for name, value in policy.state_dict().items():
        if not name.startswith("model.memory_adapter."):
            torch.testing.assert_close(original[name], value.cpu(), atol=0, rtol=0)
    checkpoint = output / "checkpoint/pretrained_model"
    checkpoint.mkdir(parents=True)
    policy.eval().save_pretrained(checkpoint)
    for path in SOURCE.glob("policy_*"):
        shutil.copy2(path, checkpoint / path.name)
    meta["late_dig_training"] = cfg
    atomic_json(checkpoint / "benchmark_provenance.json", meta)
    restored, _, _ = load_act(checkpoint, device, original_act=True)
    with torch.inference_mode():
        first = validation[0]
        torch.testing.assert_close(predict(memory, first, 0, 5),
            predict(restored.model.memory_adapter, first, 0, 5), atol=0, rtol=0)
    atomic_json(output / "status.json", {"status": "trained", "checkpoint": str(checkpoint), "step": steps,
        "offline_gate_passed": after["offline_gate_passed"], "strict_reload": "passed", "baseline_replaced": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.steps <= 0 or (args.device.startswith("cuda") and not torch.cuda.is_available()):
        parser.error("Invalid update count or device")
    train(args.output.resolve(), args.device, args.steps, args.smoke)
