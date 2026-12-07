"""Prepare causal ACT features with loss targets restricted to audited expert actions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from eval_smolvla_repeat40 import atomic_json, digest, read
from excavator_vlm.policies.act.inference import load_act


def decisions_and_targets(applied, predicted_at, start, stop, stride, chunk, sources=None):
    if len(applied) != len(predicted_at) or not 0 <= start < stop == len(applied):
        raise ValueError("Invalid expert interval")
    prefix = np.flatnonzero(predicted_at[:start])
    if start:
        if len(prefix) == 0 or prefix[0] != 0 or np.any(np.diff(prefix) > stride):
            raise ValueError("Causal prefix has an irregular ACT prediction gap")
        # No ACT predictions ran during the collector-only velocity perturbation.
        # Retain that observed history gap and continue from the expert handoff.
        gap_begin = int(prefix[-1]) + stride
        if gap_begin < start and (sources is None or len(sources) != stop
                or any(source != "collection_perturbation" for source in sources[gap_begin:start])):
            raise ValueError("Unexplained gap before expert handoff")
    recovery = np.arange(start, stop, stride)
    frames = np.r_[prefix, recovery]
    future = frames[:, None] + np.arange(chunk)
    no_label = (frames[:, None] < start) | (future >= stop)
    return frames, applied[np.minimum(future, stop - 1)], no_label


@torch.inference_mode()
def encode(policy, pre, observations, rgb, frames):
    model = policy.model
    policy.reset()
    model.feature_only = True
    features, actions = [], []
    cameras = list(policy.config.image_features)
    try:
        for frame in frames:
            batch = {"observation.state": torch.from_numpy(observations[frame].copy()).unsqueeze(0)}
            for camera, key in enumerate(cameras):
                image = torch.from_numpy(rgb[str(camera)][frame].copy()).permute(2, 0, 1)
                batch[key] = image.unsqueeze(0).float().div_(255)
            base = policy.predict_action_chunk(pre(batch))
            features.append(model.cached_features[0].cpu().numpy().copy())
            actions.append(base[0].cpu().numpy().copy())
    finally:
        model.feature_only = False
        policy.reset()
    return np.stack(features), np.stack(actions)


def prepare(collection, output, device, audit_path=None):
    audit_path = audit_path or collection / "training_data_audit.json"
    audit = read(audit_path)
    if audit["status"] != "passed":
        raise ValueError("Recovery data audit did not pass")
    if not audit["eligible_parents"]:
        return
    manifest = read(collection / "manifest.json")
    source = Path(manifest["baseline_checkpoint"])
    expected = manifest["protected_sha256"][str(source / "model.safetensors")]
    if digest(source / "model.safetensors") != expected:
        raise ValueError("Source checkpoint changed")
    split = read(source / "benchmark_provenance.json")["split_manifest"]
    policy, pre, _ = load_act(source, device, original_act=True)
    stride, chunk = policy.config.n_action_steps, policy.config.chunk_size
    output.mkdir(exist_ok=False, parents=True)
    products = []
    for row in audit["records"]:
        if not row["accepted"]:
            continue
        parent = row["parent"]
        if parent not in split["train"] or parent in split["validation"] + split["test"]:
            raise ValueError(f"Invalid recovery training parent: {parent}")
        episode = Path(row["episode"])
        trajectory = episode / "trajectory"
        start, stop = row["positive_label_range_half_open"]
        with (episode / "steps.jsonl").open() as trace:
            sources = [json.loads(line)["action_source"] for line in trace]
        with np.load(trajectory / "arrays.npz", allow_pickle=False) as data:
            frames, targets, mask = decisions_and_targets(
                data["action.applied"], data["replanned"], start, stop, stride, chunk, sources)
            states = data["observation.state"]
        # Only expert targets that actually occurred have nonzero loss weight.
        normalized = pre({"observation.state": torch.from_numpy(states[frames]),
                          "action": torch.from_numpy(targets)})["action"].cpu().numpy()
        with np.load(trajectory / "frames.npz", allow_pickle=False) as images:
            rgb = {key: images[key] for key in images.files}
        features, base = encode(policy, pre, states, rgb, frames)
        destination = output / f"episode_{parent:04d}.npz"
        np.savez_compressed(destination, features=features, base=base, target=normalized,
                            padding=mask, frame_index=frames)
        products.append({"parent": parent, "path": str(destination), "sha256": digest(destination),
                         "expert_decisions": int((~mask[:, 0]).sum()),
                         "expert_action_targets": int((~mask).sum()),
                         "prefix_decisions": int(mask[:, 0].sum())})
        atomic_json(output / "status.json", {"status": "preparing", "products": products})
    atomic_json(output / "status.json", {"status": "ready_for_training", "products": products,
                                         "source_checkpoint": str(source), "source_sha256": expected,
                                         "training_data_audit_sha256": digest(audit_path)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collection", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--audit-path", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    prepare(args.collection.resolve(), args.output.resolve(), args.device, args.audit_path)
