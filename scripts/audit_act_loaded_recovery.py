"""Verify a Newton ACT recovery pilot before any expert action becomes a label."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from eval_smolvla_repeat40 import atomic_json, read
from excavator_common.evaluation_metrics import ParticleTransferTracker


def frame_digest(frame):
    return hashlib.sha256(np.ascontiguousarray(frame).tobytes()).hexdigest()


def audit_one(episode, job):
    status = read(episode / "episode_status.json")
    proof = read(episode / "recovery_supervision.json")
    if status.get("status") != "completed" or status.get("execution_source") != "training_collection_only":
        raise ValueError(f"Invalid training-only capture at {episode}")
    if status["scene_seed"] != job["seed"] or proof.get("model_evaluation") is not False:
        raise ValueError(f"Unexpected capture provenance at {episode}")
    with (episode / "steps.jsonl").open() as trace:
        rows = [json.loads(line) for line in trace]
    length = len(rows)
    if length == 0 or length != status["policy_steps_executed"] or [row["step"] for row in rows] != list(range(length)):
        raise ValueError(f"Incomplete capture at {episode}")
    sources = [row["action_source"] for row in rows]
    mask = proof["positive_label_range_half_open"]
    if not proof["accepted_for_recovery_dataset"]:
        if mask is not None:
            raise ValueError(f"Rejected capture declares positive labels at {episode}")
        return {"parent": job["parent"], "accepted": False, "supervised_frames": 0,
                "reason": proof["reason"], "expert_attempt_steps": sources.count("collection_expert")}

    handoff = proof["handoff"]
    start, stop = mask
    if not (0 <= start < stop == length and start == handoff["step"]
            and all(source in {"collection_model_prefix", "collection_perturbation"} for source in sources[:start])
            and all(source == "collection_expert" for source in sources[start:])):
        raise ValueError(f"Invalid or noncontiguous expert mask at {episode}")
    for row in rows[start:stop]:
        if row["predicted"] != row["applied"] or row["carry_guard"] is not None:
            raise ValueError(f"Expert action was modified in {episode}")
        if not np.isclose(row["bridge_timing"]["physics_time_advanced_seconds"], .1, atol=1e-5, rtol=0):
            raise ValueError(f"Unexpected physical cadence at {episode}")

    spec = read(episode / "repeat_task_spec.json")
    if proof.get("acceptance_kind") == "physical_empty_return":
        cycle = handoff["cycle"] - 1
        event = status["repeat_cycles"][cycle]
        tail = rows[-spec["return_consecutive_observations"]:]
        low, high = spec["return_height_above_ground_m"]
        if (start < 1 or handoff["training_task"] != "empty_return"
                or rows[start - 1]["repeat_bucket_particles"] > 5
                or not event["returned"] or not event["physical_cycle_completed"]
                or event["end_step"] != stop - 1 or event["dump_step"] is None
                or event["dump_step"] >= start
                or not all(row["repeat_cycle_index"] == cycle for row in rows[start:stop])
                or rows[-1]["repeat_bucket_particles"] > 5):
            raise ValueError(f"No verified empty physical return at {episode}")
        for row in tail:
            tip = np.asarray(row["bucket_landmarks_world"]["tip"])
            height = tip[2] - spec["ground_top_z"]
            if np.linalg.norm(tip[:2] - np.asarray(spec["pile_center_xy"])) > spec["pile_radius_m"] or not low <= height <= high:
                raise ValueError(f"Final observations are outside the physical return region at {episode}")
        outcome = {"physical_empty_return_verified": True,
                   "expert_return_steps": stop - start, "handoff_swing_rad": handoff["measured_handoff_swing_rad"]}
    else:
        expected_mass = float(spec["metric_point_mass_kg"])
        cycle = handoff["cycle"] - 1
        cycle_start = next(i for i, row in enumerate(rows) if row["repeat_cycle_index"] == cycle)
        prior = (rows[cycle_start - 1] if cycle_start else read(episode / "initial_observation.json"))["evaluation_particle_ids"]
        excluded = set(prior["bucket"])
        tracker = ParticleTransferTracker()
    
        def payload(ids):
            if ids["soil_backend"] != "newton_mpm" or not np.isclose(ids["metric_point_mass_kg"], expected_mass, rtol=1e-5):
                raise ValueError(f"Unverified source material at {episode}")
            report = tracker.observe(ids["particle_count"], sorted(set(ids["bucket"]) - excluded),
                                     sorted(set(ids["truck"]) - excluded))
            return report["payload_particles"]
    
        initial_payload = payload(prior)
        counts = [payload(row["evaluation_particle_ids"]) for row in rows[cycle_start:stop]]
        before_handoff = counts[start - cycle_start - 1] if start > cycle_start else initial_payload
        if before_handoff != handoff["baseline_delivered_particles"]:
            raise ValueError(f"Recorded deposit baseline differs at {episode}")
        minimum = float(proof["minimum_additional_deposit_kg"])
        if minimum != spec["minimum_per_cycle_kg"] or len(rows[start:stop]) < 5:
            raise ValueError(f"Unexpected deposit acceptance protocol at {episode}")
        for count, row in zip(counts[-5:], rows[-5:], strict=True):
            if (count - before_handoff) * expected_mass < minimum or row["bucket_position"] < -.8:
                raise ValueError(f"Stable qualifying deposit was not reproduced at {episode}")
        outcome = {"final_additional_deposit_kg": (counts[-1] - before_handoff) * expected_mass}

    trajectory = episode / "trajectory"
    meta = read(trajectory / "meta.json")
    if meta["frames"] != length or meta["fps"] != 10:
        raise ValueError(f"Invalid saved training observation count at {episode}")
    with np.load(trajectory / "arrays.npz", allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays["step"], np.arange(length))
        for key, field in (("observation.state", "input_state"), ("action.applied", "applied")):
            expected = np.asarray([row[field] for row in rows], dtype=np.float32)
            if not np.isfinite(expected).all():
                raise ValueError(f"Nonfinite training observation or action at {episode}")
            np.testing.assert_array_equal(arrays[key], expected)
    with np.load(trajectory / "frames.npz", allow_pickle=False) as images:
        for camera in ("0", "1", "2"):
            frames = images[camera]
            if frames.shape != (length, 256, 256, 3) or frames.dtype != np.uint8:
                raise ValueError(f"Invalid camera capture shape at {episode}")
            for i, frame in enumerate(frames):
                if frame_digest(frame) != rows[i]["pre_action_camera_sha256"][camera]:
                    raise ValueError(f"Camera {camera} frame {i} does not match the rollout trace")

    return {"parent": job["parent"], "accepted": True, "episode": str(episode),
            "frames": length, "supervised_frames": stop - start,
            "zero_weight_prefix_frames": start, "positive_label_range_half_open": mask,
            **outcome}


def main(collection):
    manifest = read(collection / "manifest.json")
    if read(collection / "status.json")["status"] != "pilot_completed":
        raise ValueError("Collection has not completed")
    records = []
    for job in manifest["jobs"]:
        plan = read(job["plan"])
        parent = job["parent"]
        split = read(plan["split"])["split_manifest"]
        if parent != plan["parent"] or parent not in split["train"] or parent in split["validation"] + split["test"]:
            raise ValueError(f"Non-training parent selected: {parent}")
        episode = (Path(job["previous_episode"]) if "previous_episode" in job else
                   collection / f"scene_{parent:04d}/evaluation/episodes/episode_0001")
        records.append(audit_one(episode, job))
    atomic_json(collection / "training_data_audit.json", {
        "status": "passed", "eligible_parents": [row["parent"] for row in records if row["accepted"]],
        "supervised_expert_actions": sum(row["supervised_frames"] for row in records),
        "records": records, "scope": "Training data only; pilot recovery clips are not model success-rate evidence.",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collection", type=Path)
    main(parser.parse_args().collection.resolve())
