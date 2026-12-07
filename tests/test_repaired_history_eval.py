"""Paired scene identity, capped termination and preservation of failed policy outcomes."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'ExcavatorVLA-smolvla')]
from eval_repaired_history40_test import Controller, command, verify_attempt, write


class PairedEvaluationTests(unittest.TestCase):
    def fixture(self, output):
        scenes = [dict(source_export_episode=i, evaluation_episode=i + 1, policy_seed=1000 + i,
                       reference=str(output / f'reference_{i}.json'), reference_sha256='a' * 64)
                  for i in range(40)]
        policies = {model:dict(python=sys.executable, checkpoint=str(output / model),
                              minimum_free_gpu_mib=18000 if model == 'pi05' else 11000)
                    for model in ('pi05', 'smolvla')}
        manifest = dict(scenes=scenes, policies=policies, gpu_ids=['0', '1'],
                        dataset=str(output / 'data'), frozen_root=str(output / 'source'))
        write(output / 'manifest.json', manifest)
        write(output / 'source_snapshot.json', dict(files={}))
        for model in policies:
            write(output / 'preflight' / f'{model}_configuration_check.json', dict(status='passed'))
        return manifest

    def test_both_models_use_identical_scene_seed_and_stop_at_ten_returns(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            manifest = self.fixture(output)
            commands = [command(output, manifest, model, manifest['scenes'][24], output / model, str(i))
                        for i, model in enumerate(('pi05', 'smolvla'))]
            for key in ('--seed', '--reference-episode', '--steps', '--repeat-cycles', '--repeat-cycle-steps'):
                self.assertEqual(commands[0][commands[0].index(key) + 1], commands[1][commands[1].index(key) + 1])
            for cmd in commands:
                self.assertEqual(cmd[cmd.index('--steps') + 1], '5000')
                self.assertEqual(cmd[cmd.index('--repeat-cycles') + 1], '10')
                self.assertEqual(cmd[cmd.index('--repeat-cycle-steps') + 1], '0')
                for forbidden in ('--run-full-step-budget', '--replay-reference', '--expert-prefix-steps', '--act-carry-guard'):
                    self.assertNotIn(forbidden, cmd)

    def test_all_eighty_jobs_are_distinct_and_a_failed_completed_outcome_is_not_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            self.fixture(output)
            with patch('eval_repaired_history40_test.signal.signal'):
                controller = Controller(output)
            try:
                pending = [(m, s['source_export_episode']) for m, s in controller.pending()]
                self.assertEqual(len(set(pending)), 80)
                controller.completed[('smolvla', 2)] = dict(task_success=False)
                controller.claimed.add(('pi05', 2))
                left = [(m, s['source_export_episode']) for m, s in controller.pending()]
                self.assertEqual(len(left), 78)
                self.assertNotIn(('smolvla', 2), left)
                self.assertNotIn(('pi05', 2), left)
            finally:
                controller.lock.close()

    def test_early_completed_episode_without_ten_returns_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            manifest = self.fixture(output)
            scene = manifest['scenes'][0]
            attempt = output / 'attempt_01'
            write(attempt / 'evaluation/episodes/episode_0001/episode_status.json',
                  dict(status='completed', error=None, policy_steps_executed=100,
                       repeat_returns_completed=9, scene_seed=scene['policy_seed']))
            write(attempt / 'evaluation/config.json', dict(run_full_step_budget=False,
                seed=scene['policy_seed'], reference_setup_sha256=scene['reference_sha256'],
                checkpoint_step=40000, action_limits_rad_s=[6., 2.5, 2.5, 20.]))
            with self.assertRaisesRegex(ValueError, 'termination contract'):
                verify_attempt(output, manifest, 'smolvla', scene, attempt)


if __name__ == '__main__':
    unittest.main()
