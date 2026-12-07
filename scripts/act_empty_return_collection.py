"""Collect physical empty-bucket return recoveries for training only."""
from pathlib import Path

import numpy as np

from act_loaded_recovery_collection import LoadedRecoveryCollection
from act_redig_collection import guided_velocity
from eval_smolvla_repeat40 import atomic_json, read


class EmptyReturnCollection(LoadedRecoveryCollection):
    def __init__(self, plan_path, folder, scene, reference, repeated):
        super().__init__(plan_path, folder, scene, reference, repeated)
        plan = read(plan_path)
        with np.load(Path(plan["return_guides"]), allow_pickle=False) as data:
            self.guides = [data[f"cycle_{i}"].copy() for i in range(10)]
        self.offset = plan["return_offset_rad"]
        self.target_cycle = None
        self.waypoints = None
        self.waypoint = 0
        self.deviation_start = None
        self.deviation_goal = None
        self.deviation_steps = 0
        self.bounds = np.asarray(self.scene["canonical_joint_limits_rad"], dtype=float) if "canonical_joint_limits_rad" in self.scene else None
        self.speed = np.asarray([.75, .42, .48, .65])

    def fail(self, reason):
        self.failure = reason
        self.complete = True
        return None, "collection_finished"

    def action(self, step, state, reply):
        if self.complete:
            return None, "collection_finished"
        cycle = len(self.repeated.cycles)
        q = np.asarray(state[:4])
        command = np.asarray(reply["joint_command_positions"])
        bucket = int(reply["bucket_load_metrics"]["count"])
        if self.target_cycle is None:
            if (self.repeated.phase != "return_to_pile" or not 0 <= cycle < len(self.guides)
                    or bucket > 5 or q[3] < -.8):
                return None, "collection_model_prefix"
            guide = self.guides[cycle]
            if abs(float(guide[-1, 0] - q[0])) < .7:
                return None, "collection_model_prefix"
            direction = -1 if guide[-1, 0] > q[0] else 1
            goal = np.clip(q[0] + direction * self.offset, self.bounds[0, 0] + .13, self.bounds[0, 1] - .13)
            if (goal - q[0]) * direction < .18:
                return None, "collection_model_prefix"
            self.target_cycle = cycle
            self.deviation_start = q.copy()
            self.deviation_goal = q.copy()
            self.deviation_goal[0] = goal
        if cycle != self.target_cycle:
            return self.fail("Cycle advanced during controlled empty return")
        if bucket > 5:
            return self.fail("Bucket picked up material during controlled empty return")
        if self.waypoints is None:
            if self.deviation_steps >= 45:
                return self.fail("Empty return excursion failed to reach its target")
            if abs(q[0] - self.deviation_goal[0]) > .035:
                self.deviation_steps += 1
                return guided_velocity(self.deviation_goal, command, np.asarray([.38, .25, .25, .45])), "collection_perturbation"
            guide = self.guides[cycle]
            clearance = guide[0].copy()
            clearance[0] = q[0]
            # Clear the tray before turning toward the recorded empty-return corridor.
            clearance[1] = max(clearance[1], q[1])
            self.waypoints = np.vstack((clearance, guide))
            self.expert_start = step
            self.handoff = {"step": step, "cycle": cycle + 1, "training_task": "empty_return",
                "bucket_source_particles": bucket, "deviation_start_rad": float(self.deviation_start[0]),
                "measured_handoff_swing_rad": float(q[0]), "controlled_perturbation_steps": self.deviation_steps}
            atomic_json(self.folder / "recovery_handoff.json", self.handoff)
        if self.expert_actions >= 300:
            return self.fail("Empty return guide exhausted its physical tracking budget")
        while (self.waypoint < len(self.waypoints) - 1
               and np.max(abs(q - self.waypoints[self.waypoint])) <= .07):
            self.waypoint += 1
        goal = np.clip(self.waypoints[self.waypoint], self.bounds[:, 0], self.bounds[:, 1])
        self.expert_actions += 1
        return guided_velocity(goal, command, self.speed), "collection_expert"

    def observe(self, post, source, clipped_dimensions):
        if source == "collection_expert":
            self.contiguous_unclipped &= clipped_dimensions == 0
            if len(self.repeated.cycles) == self.target_cycle + 1:
                self.accepted = self.contiguous_unclipped and post["bucket_load_metrics"]["count"] <= 5
                self.complete = True

    def save(self, status):
        super().save(status)
        path = self.folder / "recovery_supervision.json"
        proof = read(path)
        proof["acceptance_kind"] = "physical_empty_return"
        proof.pop("minimum_additional_deposit_kg")
        atomic_json(path, proof)
