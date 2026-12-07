"""Mix original ACT demonstrations with verified Newton loaded-recovery labels."""

import argparse
import copy
import math
from pathlib import Path
import shutil

import numpy as np
import torch
from safetensors.torch import load_file

from eval_smolvla_repeat40 import atomic_json, digest, now, read
from excavator_vlm.policies.act.inference import load_act
import run_act_training_alternatives as common
from train_act_execution_focused import annotations, evaluate

ROOT = Path(__file__).resolve().parents[1]
FROZEN_FEATURE_HASHES = ROOT / "outputs/experiments/act_training_alternatives_20261119_01/cache_hashes.json"


def tensors(data, device):
    return {key: torch.as_tensor(data[key], device=device) for key in ("features", "base", "target", "padding")}


def predict(memory, item, start, stop):
    features, base = item["features"], item["base"]
    hidden = memory.prefix_hidden(features[None, :start], torch.tensor([start]))
    delta, _ = memory(features[None, start:stop], hidden)
    return base[start:stop] + delta[0].reshape_as(base[start:stop])


def masked_mae(prediction, reference, padding, weights):
    mask = (~padding).unsqueeze(-1) * weights
    return ((prediction - reference).abs() * mask).sum() / mask.expand_as(prediction).sum().clamp_min(1)


def recovery_metric(memory, examples, std):
    with torch.no_grad():
        total, targets = 0., 0
        for item in examples:
            start = item["start"]
            prediction = predict(memory, item, start, len(item["features"]))
            keep = ~item["padding"][start:, :3]
            error = (prediction[:, :3] - item["target"][start:, :3]).abs() * std
            total += error[keep].sum().item()
            targets += int(keep.sum()) * 4
        return total / targets


def training_products(collection, focus, extra_collections):
    source = None
    products = []
    for directory, kind in [(collection, focus), *extra_collections]:
        audit_path = directory / "training_data_audit.json"
        audit = read(audit_path)
        material = read(directory / "training_features/status.json")
        if (audit["status"] != "passed" or material["status"] != "ready_for_training"
                or material["training_data_audit_sha256"] != digest(audit_path)):
            raise ValueError(f"Recovery data and feature audit do not match: {directory}")
        checkpoint = Path(material["source_checkpoint"])
        if digest(checkpoint / "model.safetensors") != material["source_sha256"] or (source and source != checkpoint):
            raise ValueError("Inconsistent source checkpoints")
        source = checkpoint
        captured = material["products"]
        parents = [product["parent"] for product in captured]
        if len(set(parents)) != len(parents) or set(parents) != set(audit["eligible_parents"]):
            raise ValueError(f"Recovery parent set is inconsistent: {directory}")
        products.extend({**product, "kind": kind} for product in captured)
    return source, products


def train(collection, output, device, steps, smoke, focus="loaded_swing", extra_collections=(), recovery_fraction=.20):
    source, products = training_products(collection, focus, extra_collections)
    meta = read(source / "benchmark_provenance.json")
    split = meta["split_manifest"]
    train_ids = set(split["train"])
    val_ids = split["validation"]
    if train_ids & set(val_ids + split["test"]):
        raise ValueError("Original split overlaps")
    if smoke:
        val_ids = val_ids[:2]
    parents = [product["parent"] for product in products]
    if not set(parents) <= train_ids:
        raise ValueError("Recovery parent lies outside the original training split")

    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "status.json", {"status": "loading_features", "updated_utc": now()})
    torch.set_num_threads(4)
    torch.manual_seed(20261201)
    rng = np.random.default_rng(20261201)
    policy, _, _ = load_act(source, device, original_act=True)
    for name, parameter in policy.named_parameters():
        parameter.requires_grad_(name.startswith("model.memory_adapter."))
    memory = policy.model.memory_adapter
    source_memory = copy.deepcopy(memory).eval().requires_grad_(False)
    statistics = read(source.parents[2] / "normalization_stats.json")
    std = torch.tensor(statistics["action"]["std"], device=device)
    mean = torch.tensor(statistics["action"]["mean"], device=device)
    weight = std.new_tensor([2., 2., 2., 1., 1., 1., 1., 1., 1., 1.])[:, None]
    recovery_weights = {kind: weight * std.new_tensor([1., 2., 2., 2.] if kind == "redig" else [2., 1., 1., 1.])
                        for kind in ("redig", "loaded_swing", "empty_return")}

    original_hashes = read(FROZEN_FEATURE_HASHES)

    def original(parent):
        path = common.CACHE / f"episode_{parent:04d}.npz"
        if digest(path) != original_hashes[str(parent)]:
            raise ValueError(f"Frozen cache changed: {parent}")
        return tensors(common.cpu_data(parent), device)

    train = [original(i) for i in (sorted(train_ids)[:4] if smoke else sorted(train_ids))]
    validation = []
    notes = annotations(val_ids)
    for parent in val_ids:
        item = original(parent)
        note = notes[parent]
        masks = {"ret": note["ret"], "bridge": note["bridge"],
                 "dig": np.isin(note["stage"], [2, 3, 4, 5]) & ~note["ret"],
                 "carry": (note["stage"] >= 6) & ~note["ret"]}
        item.update({name: torch.as_tensor(mask, device=device) for name, mask in masks.items()})
        validation.append(item)
    recovery_groups = {}
    for product in products:
        path = Path(product["path"])
        if digest(path) != product["sha256"]:
            raise ValueError(f"Recovery features changed: {path}")
        with np.load(path, allow_pickle=False) as data:
            item = tensors(data, device)
        supervised = ~item["padding"][:, 0]
        first = int(torch.where(supervised)[0][0])
        if not item["padding"][:first].all() or int(supervised.sum()) != product["expert_decisions"]:
            raise ValueError("Recovery feature mask disagrees with audited supervision")
        item["start"] = first
        recovery_groups.setdefault(product["kind"], []).append(item)
    recovery_kinds = sorted(recovery_groups)
    recoveries = [item for kind in recovery_kinds for item in recovery_groups[kind]]

    baseline = evaluate(memory, validation, std, mean)
    recovery_before = recovery_metric(memory, recoveries, std)
    atomic_json(output / "baseline_metrics.json", {
        "validation": baseline, "recovery_train_executed_mae_rad_s": recovery_before,
    })
    config = {"steps": steps, "max_lr": 1e-5, "normal_segments_per_update": 3,
              "recovery_segments_per_update": 1, "recovery_loss_weight": recovery_fraction, "recovery_groups": {kind: len(recovery_groups[kind]) for kind in recovery_kinds},
              "source_anchor_weight": .25, "recovery_parents": parents, "recovery_focus": focus,
              "source": str(source), "device": device, "smoke": smoke}
    atomic_json(output / "manifest.json", config)
    optimizer = torch.optim.AdamW(memory.parameters(), lr=config["max_lr"], weight_decay=1e-4)
    for step in range(1, steps + 1):
        normal = []
        for episode_index in rng.integers(0, len(train), 3):
            item = train[episode_index]
            width = 64
            start = int(rng.integers(0, len(item["features"]) - width + 1))
            stop = start + width
            result = predict(memory, item, start, stop)
            with torch.no_grad():
                teacher = predict(source_memory, item, start, stop)
            pad = item["padding"][start:stop]
            normal.append(masked_mae(result, item["target"][start:stop], pad, weight)
                          + .25 * masked_mae(result, teacher, pad, weight))
        kind = recovery_kinds[int(rng.integers(0, len(recovery_kinds)))] if len(recovery_kinds) > 1 else recovery_kinds[0]
        group = recovery_groups[kind]
        item = group[int(rng.integers(0, len(group)))]
        start = item["start"]
        prediction = predict(memory, item, start, len(item["features"]))
        recovery_loss = masked_mae(prediction, item["target"][start:], item["padding"][start:], recovery_weights[kind])
        normal_loss = torch.stack(normal).mean()
        objective = (1. - recovery_fraction) * normal_loss + recovery_fraction * recovery_loss
        optimizer.param_groups[0]["lr"] = config["max_lr"] * (.1 + .9 * (1 + math.cos(math.pi * (step - 1) / steps)) / 2)
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        norm = torch.nn.utils.clip_grad_norm_(memory.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step == steps or step % 50 == 0:
            atomic_json(output / "status.json", {"status": "training", "step": step, "steps": steps,
                "normal_loss": normal_loss.item(), "recovery_loss": recovery_loss.item(),
                "gradient_norm": norm.item(), "updated_utc": now()})

    final = evaluate(memory, validation, std, mean)
    recovery_after = recovery_metric(memory, recoveries, std)
    clean = all(final[group]["first_action_mae"] <= 1.05 * baseline[group]["first_action_mae"]
                for group in ("all", "return", "carry"))
    direction = final["return"]["wrong_active_swing_directions"] <= baseline["return"]["wrong_active_swing_directions"] + 1
    gate = clean and direction and recovery_after < recovery_before
    atomic_json(output / "validation.json", {"clean_validation": final, "recovery_train_executed_mae_rad_s": recovery_after,
        "offline_gate_passed": gate, "scope": "Recovery MAE measures training fit; closed-loop improvement is unverified."})
    if smoke:
        atomic_json(output / "status.json", {"status": "smoke_passed", "steps": steps, "offline_gate_passed": gate})
        return
    original_weights = load_file(str(source / "model.safetensors"))
    for name, tensor in policy.state_dict().items():
        if not name.startswith("model.memory_adapter."):
            torch.testing.assert_close(tensor.cpu(), original_weights[name], rtol=0, atol=0)
    destination = output / "checkpoint/pretrained_model"
    destination.mkdir(parents=True)
    policy.eval()
    policy.save_pretrained(destination)
    for path in source.glob("policy_*"):
        shutil.copy2(path, destination / path.name)
    meta[f"{'mixed' if extra_collections else focus}_recovery_training"] = config
    atomic_json(destination / "benchmark_provenance.json", meta)
    restored, _, _ = load_act(destination, device, original_act=True)
    with torch.inference_mode():
        q = recoveries[0]
        torch.testing.assert_close(predict(memory, q, q["start"], len(q["features"])),
            predict(restored.model.memory_adapter, q, q["start"], len(q["features"])), rtol=0, atol=0)
    atomic_json(output / "status.json", {"status": "trained", "step": steps, "offline_gate_passed": gate,
        "checkpoint": str(destination), "strict_reload": "passed", "baseline_replaced": False, "updated_utc": now()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collection", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--focus", choices=("loaded_swing", "redig", "empty_return"), default="loaded_swing")
    parser.add_argument("--extra-collection", nargs=2, action="append", default=[], metavar=("PATH", "KIND"))
    parser.add_argument("--recovery-fraction", type=float, default=.20)
    args = parser.parse_args()
    if not 0. < args.recovery_fraction < 1.:
        parser.error("Recovery fraction must be between zero and one")
    if args.steps < 1:
        parser.error("Positive update count required")
    if any(kind not in ("loaded_swing", "redig", "empty_return") for _, kind in args.extra_collection):
        parser.error("Unknown extra recovery collection kind")
    train(args.collection.resolve(), args.output.resolve(), args.device, args.steps, args.smoke, args.focus,
          [(Path(path).resolve(), kind) for path, kind in args.extra_collection], args.recovery_fraction)
