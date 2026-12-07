"""Matched treatment commands, four-slot capacity, and isolated simulator caches."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from eval_smolvla_new100_replan import evaluation_command, can_launch, slot_environment, Queue, write, digest


class ReplanEvaluationTests(unittest.TestCase):
    def fixture(self):
        manifest = dict(policies={'smolvla':dict(python=sys.executable, checkpoint='/same/checkpoint')},
            frozen_root='/frozen', dataset='/same/data', project_root=str(ROOT), gpu_ids=['0', '1'])
        scene = dict(reference='/same/reference.json', policy_seed=17)
        return manifest, scene

    def test_only_execution_interval_changes_the_policy_protocol(self):
        manifest, scene = self.fixture()
        three = evaluation_command(manifest, scene, Path('/attempt'), '0', 3)
        five = evaluation_command(manifest, scene, Path('/attempt'), '0', 5)
        differences = [(a,b) for a,b in zip(three,five) if a != b]
        self.assertEqual(differences, [('3','5')])
        for option, expected in (('--steps','5000'),('--repeat-cycles','10'),
                ('--repeat-cycle-steps','0'),('--seed','17'),('--workers','1')):
            self.assertEqual(three[three.index(option)+1], expected)
        for flag in ('--video','--render-every-physics-step'):
            self.assertIn(flag, three)
        for flag in ('--run-full-step-budget','--replay-reference','--expert-prefix-steps','--act-carry-guard'):
            self.assertNotIn(flag, three)

    def test_two_slots_per_gpu_and_startup_reservations(self):
        active = {'a':dict(gpu='0',phase='starting')}
        self.assertTrue(can_launch('0',active,24000))
        self.assertFalse(can_launch('0',active,19000))
        active['a']['phase']='rollout'
        self.assertTrue(can_launch('0',active,15000))
        active['b']=dict(gpu='0',phase='rollout')
        self.assertFalse(can_launch('0',active,24000))
        self.assertTrue(can_launch('1',active,24000))
        self.assertFalse(can_launch('0',{'a':active['a']},15000,maximum=1))

    def test_simulators_share_physics_settings_but_have_separate_writable_caches(self):
        manifest, _ = self.fixture()
        first = slot_environment(Path('/output'),manifest,'gpu0_slot0')
        second = slot_environment(Path('/output'),manifest,'gpu0_slot1')
        self.assertNotEqual(first['EXCAVATOR_EVAL_CACHE'],second['EXCAVATOR_EVAL_CACHE'])
        first.pop('EXCAVATOR_EVAL_CACHE'); second.pop('EXCAVATOR_EVAL_CACHE')
        self.assertEqual(first,second)

    def test_real_scheduler_finishes_twenty_before_starting_five_and_preserves_failures(self):
        self.assert_scheduler(20000, (3, 5))

    def test_ten_k_checkpoint_runs_only_execute_three_and_preserves_failures(self):
        self.assert_scheduler(10000, (3,))

    def assert_scheduler(self, checkpoint_step, order):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            manifest, _ = self.fixture()
            manifest.update(checkpoint_step=checkpoint_step, execute_steps_order=list(order))
            scenes = []
            for eid in range(20):
                reference = output / f'reference_{eid}.json'
                write(reference, dict(source_export_episode=eid))
                scenes.append(dict(source_export_episode=eid, reference=str(reference),
                    reference_sha256=digest(reference), policy_seed=1000+eid))
            manifest['scenes'] = scenes
            write(output / 'manifest.json', manifest)
            write(output / 'source_snapshot.json', dict(root=str(output), files={}))
            launches, live, peaks = [], {'0':0,'1':0}, {'0':0,'1':0,'all':0}

            class Process:
                def __init__(self, command, **kwargs):
                    self.pid = 10000 + len(launches)
                    self.gpu = command[command.index('--gpus')+1]
                    self.execute = int(command[command.index('--replan-interval')+1])
                    self.folder = Path(command[command.index('--output')+1])
                    self.calls = 0
                    self.finished = False
                    self.eid = json.loads(Path(command[command.index('--reference-episode')+1]).read_text())['source_export_episode']
                    launches.append((self.execute,self.eid))
                    live[self.gpu] += 1
                    peaks[self.gpu] = max(peaks[self.gpu],live[self.gpu])
                    peaks['all'] = max(peaks['all'],sum(live.values()))
                    write(self.folder / 'config.json', dict(replan_interval=self.execute))
                    write(self.folder / 'workers/worker_00/progress.json', dict(phase='rollout'))

                def poll(self):
                    self.calls += 1
                    if self.calls <= 2:
                        return None
                    if not self.finished:
                        self.finished = True
                        live[self.gpu] -= 1
                        write(self.folder / 'episodes/episode_0001/episode_status.json', dict(status='completed'))
                    return 0

            def verify(arm, selected_manifest, model, scene, attempt, **kwargs):
                self.assertEqual(kwargs['expected_checkpoint_step'],checkpoint_step)
                eid = scene['source_export_episode']
                result = dict(source_export_episode=eid,task_success=eid!=0,
                    physical_returns=10,successful_cycles=10 if eid else 9)
                write(attempt / 'verified_result.json', result)
                return result

            with patch('eval_smolvla_new100_replan.signal.signal'), \
                    patch('eval_smolvla_new100_replan.subprocess.Popen', Process), \
                    patch('eval_smolvla_new100_replan.verify_attempt', side_effect=verify), \
                    patch('eval_smolvla_new100_replan.time.sleep'):
                queue = Queue(output / 'training', output, ROOT,
                    checkpoint_step=checkpoint_step,execute_steps=order)
                queue.free_memory = lambda: {'0':24000,'1':24000}
                try:
                    for execute in order:
                        queue.run_arm(execute)
                    self.assertEqual([execute for execute,eid in launches], [execute for execute in order for _ in range(20)])
                    self.assertEqual(len(set(launches)),20*len(order))
                    self.assertEqual(peaks, {'0':2,'1':2,'all':4})
                    summary=json.loads((output/'execute_3/summary.json').read_text())
                    self.assertEqual(summary['checkpoint_step'],checkpoint_step)
                    self.assertEqual(summary['successful_episodes'],19)
                    self.assertFalse(summary['episodes'][0]['task_success'])
                    queue.run_arm(3)
                    self.assertEqual(len(launches),20*len(order), 'Resume must not repeat completed policy failures')
                finally:
                    queue.lock.close()


if __name__ == '__main__':
    unittest.main()
