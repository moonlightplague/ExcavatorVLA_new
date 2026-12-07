"""PI05-only continuation, preserved outcomes, interrupted attempts and Scene79."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import sys
import tempfile
import threading
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from resume_pi05_test40_after_smol import dependency_complete, effective_scene, controller_class, read


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class ResumeTests(unittest.TestCase):
    def test_waits_for_all_twenty_valid_smol_episodes(self):
        self.assertFalse(dependency_complete({'status':'running'}, {'status':'completed','completed_episodes':20,'requested_episodes':20}))
        self.assertFalse(dependency_complete({'status':'completed'}, {'status':'completed','completed_episodes':19,'requested_episodes':20}))
        self.assertFalse(dependency_complete({'status':'failed'}, {'status':'completed','completed_episodes':20,'requested_episodes':20}))
        self.assertTrue(dependency_complete({'status':'completed'}, {'status':'completed','completed_episodes':20,'requested_episodes':20}))

    def fixture(self, output):
        control = output/'continuation'
        control.mkdir()
        repair_folder=output/'scene79_initialization_repair_20261128'
        reference=repair_folder/'reference.json'
        write(reference, {'archived_polygon':True})
        sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
        repair={'reference':str(reference),'reference_sha256':sha(reference),'frozen_root':str(repair_folder/'frozen_sources')}
        write(repair_folder/'manifest.json',repair)
        write(repair_folder/'source_snapshot.json',{'files':{}})
        write(output/'jobs/smolvla/summary.json',{'completed_episodes':39,'successful_episodes':1})
        write(control/'before_resume_status.json',{'infrastructure_errors':[]})
        scenes=[{'source_export_episode':eid,'reference':f'/original/{eid}.json','reference_sha256':'old'} for eid in [*range(39),79]]
        manifest={'scenes':scenes,'frozen_root':'/original/frozen'}
        plan={'already_completed':list(range(7)),'baseline_attempt_counts':{'24':1},'preserved_result_sha256':{}}
        (output/'jobs/pi05/scene_0024/attempt_01').mkdir(parents=True)

        class Base:
            def __init__(self, selected):
                self.manifest=manifest
                self.completed={('pi05',eid):{'task_success':False} for eid in range(7)}
                self.claimed=set(); self.exhausted=set()
            def verify_sources(self): pass

        native=SimpleNamespace(Controller=Base,read=read,digest=sha,
            command=lambda out,m,model,s,attempt,gpu:['python','-B','-u',m['frozen_root']+'/scripts/eval.py','--policy-type',model])
        controller=controller_class(native,output,control,plan)()
        return controller,native,repair

    def test_only_thirty_three_pi05_parents_remain_and_completed_failures_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            controller,_,_=self.fixture(Path(directory))
            pending=controller.pending()
            self.assertEqual(len(pending),33)
            self.assertEqual({model for model,scene in pending},{'pi05'})
            self.assertFalse(set(range(7)) & {scene['source_export_episode'] for model,scene in pending})

    def test_user_interrupted_scene24_does_not_consume_new_infrastructure_retries(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory); controller,_,_=self.fixture(output)
            parent=output/'jobs/pi05/scene_0024'
            (parent/'attempt_02').mkdir(); controller.exhausted.add(('pi05',24))
            self.assertIn(24,[s['source_export_episode'] for m,s in controller.pending()])
            (parent/'attempt_03').mkdir()
            self.assertNotIn(24,[s['source_export_episode'] for m,s in controller.pending()])

    def test_completed_native_outcome_is_not_repeated_after_verification_error(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory); controller,_,_=self.fixture(output)
            write(output/'jobs/pi05/scene_0008/attempt_01/evaluation/episodes/episode_0001/episode_status.json',{'status':'completed'})
            self.assertNotIn(8,[s['source_export_episode'] for m,s in controller.pending()])
            self.assertIn(('pi05',8),controller.exhausted)

    def test_only_scene79_uses_verified_repaired_reference_and_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory); controller,native,repair=self.fixture(output)
            scene79=next(s for s in controller.manifest['scenes'] if s['source_export_episode']==79)
            ordinary=next(s for s in controller.manifest['scenes'] if s['source_export_episode']==24)
            self.assertEqual(scene79['reference'],repair['reference'])
            self.assertEqual(ordinary['reference'],'/original/24.json')
            patched=native.command(output,controller.manifest,'pi05',scene79,output/'attempt','0')
            plain=native.command(output,controller.manifest,'pi05',ordinary,output/'attempt','0')
            self.assertEqual(patched[0],'/usr/bin/env')
            self.assertIn(repair['frozen_root']+'/scripts/eval.py',patched)
            self.assertIn('/original/frozen/scripts/eval.py',plain)
            with self.assertRaisesRegex(ValueError,'only for PI05'):
                native.command(output,controller.manifest,'smolvla',scene79,output/'attempt','0')


if __name__=='__main__':
    unittest.main()
