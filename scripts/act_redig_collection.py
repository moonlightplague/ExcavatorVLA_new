"""Training-only physical redig using a same-parent cut as the expert guide."""
import json
from pathlib import Path

import numpy as np

from act_loaded_recovery_collection import LoadedRecoveryCollection
from act_recovery_expert import RecoveryExpert, RecoveryFailure
from eval_smolvla_repeat40 import atomic_json, read


def guided_velocity(goal, command, speed, dt=.1):
    delta = np.asarray(goal) - np.asarray(command)
    scale = max(1., float(np.max(np.abs(delta) / speed)) / dt)
    return (delta / (scale * dt)).astype(np.float32)


class RedigCollection(LoadedRecoveryCollection):
    def __init__(self, plan_path, folder, scene, reference, repeated):
        super().__init__(plan_path, folder, scene, reference, repeated)
        plan = read(plan_path)
        with np.load(Path(plan["redig_guides"]), allow_pickle=False) as data:
            self.guides = [data[f"cycle_{i}"].copy() for i in range(10)]
        self.min_cycle = plan["redig_min_cycle"]
        self.guiding = None
        self.guide_index = 0
        self.guide_steps = 0
        self.short_cut_steps = 0
        self.weak_cut_active = False
        self.weak_cut_cycle = None
        self.dig_mode = "retract"
        self.nominal_speed = np.asarray([.45, .32, .36, 1.2])

    def fail(self, reason):
        self.complete = True
        self.failure = reason
        return None, "collection_finished"

    def action(self, step, state, reply):
        if self.complete:
            return None, "collection_finished"
        if self.expert is not None:
            return super().action(step, state, reply)
        cycle = len(self.repeated.cycles)
        retained = self.repeated.transfer["retained_particles"]
        q = np.asarray(state[:4])
        command = np.asarray(reply["joint_command_positions"])
        if self.guiding is None:
            dig_step = self.repeated.dig_step
            if self.weak_cut_active and cycle != self.weak_cut_cycle:
                return self.fail("Weak-cut prefix advanced the cycle before redig")
            if not self.weak_cut_active:
                if (cycle < self.min_cycle or self.repeated.phase != "carry_to_unload"
                        or self.repeated.carry_step is not None or dig_step is None
                        or step - dig_step < 12 or retained * self.mass >= 50
                        or float(np.linalg.norm(state[18:21])) > 2.5 or q[3] < -1.0):
                    return None, "collection_model_prefix"
                self.weak_cut_active, self.weak_cut_cycle = True, cycle
            if self.short_cut_steps < 10:
                # A shallow partial curl in the live scene makes the underfill explicit.
                self.short_cut_steps += 1
                return np.asarray([0., 0., 0., -.3], dtype=np.float32), "collection_perturbation"
            if retained * self.mass >= 50:
                return self.fail("Controlled shallow cut already reached the qualifying load")
            guide = self.guides[cycle]
            if abs(q[0] - guide[0, 0]) > .35 or np.max(abs(q[1:3] - guide[0, 1:3])) > .4:
                return self.fail("Recorded same-goal dig entry is too far from the live pose")
            self.guiding = guide
            self.expert_start = step
            self.handoff = {"step": step, "cycle": cycle + 1, "bucket_source_particles": retained,
                            "baseline_delivered_particles": self.repeated.transfer["payload_particles"],
                            "controlled_perturbation_steps": self.short_cut_steps,
                            "training_task": "low_load_redig"}
            atomic_json(self.folder / "recovery_handoff.json", self.handoff)
            self.scene["observation_context"] = dict(reply["observation_context"])

        if cycle != self.weak_cut_cycle:
            return self.fail("Task goal changed during redig")
        self.guide_steps += 1
        if self.guide_steps > 230:
            return self.fail("Recorded redig guide exhausted its tracking budget")
        entry = self.guiding[0]
        if self.dig_mode == "retract":
            target = q.copy()
            target[1] = min(float(entry[1]) + .15, self.scene["canonical_joint_limits_rad"][1][1])
            target[3] = min(float(q[3]), -.25)
            if q[1] >= target[1] - .035 and q[3] <= target[3] + .04:
                self.dig_mode = "align"
        if self.dig_mode == "align":
            target = entry.copy()
            target[1] += .12
            target[3] = min(target[3], -.25)
            if np.max(abs(q[:3] - target[:3])) <= .055 and abs(q[3] - target[3]) <= .08:
                self.dig_mode = "follow"
        if self.dig_mode == "follow":
            target = self.guiding[self.guide_index]
            if np.max(abs(q - target)) < .14:
                self.guide_index += 1
                if self.guide_index == len(self.guiding):
                    if retained * self.mass < 50:
                        return self.fail("Redig did not produce a qualifying retained load")
                    try:
                        self.expert = RecoveryExpert(self.model, self.scene, state)
                    except ValueError as error:
                        return self.fail(f"Redig transport planning failed: {error}")
                    return super().action(step, state, reply)
                target = self.guiding[self.guide_index]
        bounds = np.asarray(self.scene["canonical_joint_limits_rad"])
        target = np.clip(target, bounds[:, 0], bounds[:, 1])
        self.expert_actions += 1
        return guided_velocity(target, command, self.nominal_speed), "collection_expert"

    def save(self, status):
        super().save(status)
        atomic_json(self.folder / "redig_details.json", {
            "guide_steps": self.guide_steps,
            "guide_waypoints_consumed": self.guide_index,
            "phase": self.dig_mode, "source": "Original training parent's recorded same-goal cut",
        })
