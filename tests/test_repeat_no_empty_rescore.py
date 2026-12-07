"""Scoring-only revisions preserve physical outcomes and unrelated quality gates."""
import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from rescore_repeat_no_empty_bucket import revised_episode


def fixture():
    spec = dict(version='excavator_repeat_material_identity_reference_v4', cycles=10,
                min_payload_particles=10, min_scooped_particles=10,
                strict_min_payload_particles=100, minimum_per_cycle_kg=50.)
    cycles = [dict(cycle_index=i, success=i != 0, strict_success=False,
                   physical_cycle_completed=True, returned=True,
                   failure_mode='bucket_not_empty_after_return' if i == 0 else 'none',
                   payload_particles=10, scooped_particles=20, retained_particles=10 if i == 0 else 0,
                   delivered_mass_kg=50.) for i in range(10)]
    status = dict(repeat_cycles=cycles, repeat_final_payload_mass_kg=500.,
                  repeat_minimum_final_payload_kg=400., repeat_deposit_retention_ratio=1.,
                  repeat_minimum_retention_ratio=.8, repeat_failure_mode='one_or_more_cycle_deliveries_failed',
                  repeat_collection_success=False, repeat_cycles_successful=9)
    native = dict(successful_cycles=9, task_success=False, model_action_audit='passed', physical_returns=10,
                  failure_mode='one_or_more_cycle_deliveries_failed', executed_actions=3200,
                  video='/unchanged/evaluation.mp4')
    return native, status, spec


class NoEmptyBucketRescoreTests(unittest.TestCase):
    def test_residue_only_failure_is_promoted_without_changing_input_or_trajectory(self):
        native, status, spec = fixture()
        original = copy.deepcopy((native, status, spec))
        result, revised, changes = revised_episode(native, status, spec)
        self.assertTrue(result['task_success'])
        self.assertEqual(result['successful_cycles'], 10)
        self.assertEqual(result['physical_returns'], 10)
        self.assertEqual(result['executed_actions'], 3200)
        self.assertEqual(result['video'], native['video'])
        self.assertTrue(revised['repeat_cycles'][0]['success'])
        self.assertEqual(changes[0]['cycle'], 1)
        self.assertEqual((native, status, spec), original)

    def test_final_payload_and_retention_requirements_are_preserved(self):
        for field, value in [('repeat_final_payload_mass_kg', 399.),
                             ('repeat_deposit_retention_ratio', .79)]:
            native, status, spec = fixture()
            status[field] = value
            result, revised, _ = revised_episode(native, status, spec)
            self.assertFalse(result['task_success'])
            self.assertEqual(result['successful_cycles'], 10)
            self.assertEqual(revised['repeat_failure_mode'], 'insufficient_final_mass_or_deposit_retention')

    def test_low_delivery_and_failed_action_audit_still_fail(self):
        native, status, spec = fixture()
        status['repeat_cycles'][1].update(success=False, payload_particles=1,
                                         delivered_mass_kg=5., failure_mode='low_delivered_mass_kg')
        native['successful_cycles'] = 8
        result, _, _ = revised_episode(native, status, spec)
        self.assertFalse(result['task_success'])
        self.assertEqual(result['successful_cycles'], 9)
        native, status, spec = fixture()
        native['model_action_audit'] = 'failed'
        result, _, _ = revised_episode(native, status, spec)
        self.assertFalse(result['task_success'])

    def test_delivery_below_threshold_cannot_be_promoted_as_residue_only(self):
        native, status, spec = fixture()
        status['repeat_cycles'][0]['delivered_mass_kg'] = 49.
        with self.assertRaisesRegex(ValueError, 'contradicts'):
            revised_episode(native, status, spec)


if __name__ == '__main__':
    unittest.main()
