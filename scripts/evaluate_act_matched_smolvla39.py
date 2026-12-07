"""Frozen ACT velocity8k evaluation matched to SmolVLA's 39 valid test parents."""
import argparse,datetime,importlib.util,json,os,shutil,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT=Path(os.environ.get('ACT_PROJECT_ROOT',Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(ROOT/'scripts'))
from eval_repaired_history40_test import read,write,digest,video_check
from audit_act_model_only import audit_run
from resume_act_ten_round_after_driver import health
from rescore_repeat_no_empty_bucket import revised_episode,POLICY
from act_evaluation_storage import require_space
SOURCE=ROOT/'outputs/experiments/act_training_alternatives_20261119_01/velocity/train/checkpoints/008000/pretrained_model'
SMOL=ROOT/'outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01'
RUNTIME=ROOT/'outputs/experiments/act_training_alternatives_runtime_20261119_01'


def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()


def environment(output,manifest,gpu):
    from eval_smolvla_repeat40 import evaluation_environment
    frozen=Path(manifest['frozen_root'])
    return {**evaluation_environment(output),'CUDA_VISIBLE_DEVICES':gpu,'ACT_PROJECT_ROOT':str(ROOT),
        'EXCAVATOR_PROJECT_ROOT':str(frozen/'ExcavatorVLA-smolvla'),'EXCAVATOR_ISAAC_DIR':str((ROOT/'isaacsim').resolve()),
        'EXCAVATOR_EVAL_CACHE':str(output/'runtime_cache'),'PYTHONPATH':str(RUNTIME)+':'+str(frozen/'ExcavatorVLA-vlm'),
        'OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','MKL_NUM_THREADS':'4',
        'LD_LIBRARY_PATH':str(Path(sys.executable).parents[1]/'lib/python3.12/site-packages/nvidia/cudnn/lib')+':'+os.environ.get('LD_LIBRARY_PATH','')}


def command(manifest,scene,attempt,gpu):
    return [sys.executable,'-B','-u',str(Path(manifest['frozen_root'])/'scripts/eval_smolvla_success.py'),
        '--policy-type','act','--checkpoint',str(SOURCE),'--dataset',manifest['dataset'],'--output',str(attempt/'evaluation'),
        '--reference-episode',scene['reference'],'--episodes','1','--steps','5000','--repeat-cycles','10','--repeat-cycle-steps','0',
        '--replan-interval','3','--seed',str(scene['policy_seed']),'--gpus',gpu,'--workers','1','--soil-backend','newton_mpm',
        '--cpu-threads','8','--video','--preview-steps','600','--headless','--fresh-simulator','--render-every-physics-step','--progress-interval','15']


def verify(manifest):
    for path,sha in manifest['protected_sha256'].items():
        if digest(Path(path))!=sha:raise ValueError('Frozen dependency changed '+path)


def prepare(output):
    original=read(SMOL/'manifest.json');compared=read(SMOL/'jobs/smolvla/scoring_no_empty_bucket/summary.json');meta=read(SOURCE/'benchmark_provenance.json')
    ids={r['source_export_episode'] for r in compared['episodes']};scenes=[s for s in original['scenes'] if s['source_export_episode'] in ids]
    split=meta['split_manifest']
    if len(scenes)!=39 or 79 in ids or not ids<=set(split['test']) or ids&set(split['train']+split['validation']):raise ValueError('Matched39/split mismatch')
    if original['dataset_fingerprint']!=meta['dataset_fingerprint']:raise ValueError('Dataset fingerprints differ')
    protected={str(path):digest(path) for path in SOURCE.iterdir() if path.is_file()}
    snapshot=read(SMOL/'source_snapshot.json');frozen=Path(original['frozen_root'])
    for relative,sha in snapshot['files'].items():protected[str(frozen/relative)]=sha
    for scene in scenes:
        if digest(Path(scene['reference']))!=scene['reference_sha256']:raise ValueError('Reference changed')
        protected[scene['reference']]=scene['reference_sha256']
    for path in [ROOT/'scripts/audit_act_model_only.py',ROOT/'scripts/rescore_repeat_no_empty_bucket.py',SMOL/'jobs/smolvla/scoring_no_empty_bucket/summary.json']:
        protected[str(path)]=digest(path)
    output.mkdir(parents=True,exist_ok=False);shutil.copy2(Path(__file__),output/'run.py')
    gpus=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).strip().splitlines()
    if len(gpus)!=2:raise ValueError('Expected two GPUs')
    manifest=dict(created_utc=now(),checkpoint=str(SOURCE),checkpoint_sha256=digest(SOURCE/'model.safetensors'),model='ACT velocity8k',dataset=original['dataset'],frozen_root=str(frozen),
        scenes=scenes,gpus=gpus,protected_sha256=protected,repeat_cycles=10,steps=5000,replan_interval=3,hz=10,scoring_policy=POLICY,return_empty_bucket_required=False,
        native_scoring_preserved=True,canonical_revision='Identical no-empty-bucket rescore used by matched SmolVLA; raw evidence remains unchanged',
        reporting_target_local='2026-12-08T15:00:00+08:00',reporting_target_is_hard_stop=False,
        excluded_scenes=[79],scoring_target_rounds=390,first_formal_scene=112,no_training_or_weight_selection=True,model_only=True,
        historical_comparison='Same frozen scene/seed/physics/termination; SmolVLA historical GPU runs are not simultaneous hardware-matched A/B',
        split_scope='No train/validation overlap; some test parents were previously used for ACT development, so this is not untouched generalization',
        expected_runtime_hours_after_hardware_ready=[14,22],parallelism=2)
    verify(manifest);write(output/'manifest.json',manifest);write(output/'status.json',dict(status='prepared',valid_completed=0,requested=39,updated_utc=now()))
    return manifest


def configuration_check(output,manifest):
    from unittest.mock import patch
    scene=next(s for s in manifest['scenes'] if s['source_export_episode']==112);attempt=output/'preflight/configuration'
    if attempt.exists():attempt=output/'preflight'/f'configuration_{time.time_ns()}'
    argv=command(manifest,scene,attempt,manifest['gpus'][0])
    spec=importlib.util.spec_from_file_location('matched39_native_config',argv[3]);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    with patch.dict(os.environ,environment(output,manifest,manifest['gpus'][0]),clear=True),patch.object(sys,'argv',argv[3:]),patch.object(module,'resolve_gpu_ids',return_value=[manifest['gpus'][0]]),patch.object(module,'run_workers',return_value=0):
        try:module.main()
        except SystemExit as error:
            if error.code:raise
    config=read(attempt/'evaluation/config.json')
    for field,value in dict(policy_type='act',steps=5000,repeat_cycles=10,repeat_cycle_steps=0,replan_interval=3,execution_source='model',supervisor=False,act_carry_guard=False,expert_prefix_steps=0,replay_reference=False,action_limits_rad_s=[6.,2.5,2.5,20.]).items():
        if config.get(field)!=value:raise ValueError('Evaluator config mismatch '+field)
    if config.get('action_transfer') is not None:raise ValueError('Unexpected external action transfer')
    manifest['evaluation_checkpoint_sha256']=config['checkpoint_sha256']
    write(output/'manifest.json',manifest)
    write(output/'preflight/configuration_check.json',dict(status='passed',scope='Real ACT parser/provenance path, no GPU launch, no model result claimed',checkpoint_sha256=manifest['checkpoint_sha256'],scenes=39,minimum_mass_kg=50))


def wait_health(output):
    while True:
        result=health();write(output/'driver_health.json',result)
        if result['healthy']:return
        completed=len(list((output/'scenes').glob('scene_*/result.json')))
        write(output/'status.json',dict(status='waiting_for_gpu_driver_health',valid_completed=completed,requested=39,automatic_start_after_health=True,updated_utc=now(),reporting_target_local='2026-12-08T15:00:00+08:00'))
        time.sleep(30)


def capacity(gpu):
    while True:
        values=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        free,util=[int(v.strip()) for v in values.split(',')]
        if free>=12000 and util<=15:return
        time.sleep(20)


def score_attempt(output,manifest,scene,attempt,gpu):
    ep=attempt/'evaluation/episodes/episode_0001';status=read(ep/'episode_status.json');config=read(attempt/'evaluation/config.json');spec=read(ep/'repeat_task_spec.json')
    steps=status['policy_steps_executed']
    if status.get('status')!='completed' or status.get('error') or not 0<steps<=5000 or (steps<5000 and status['repeat_returns_completed']!=10):raise ValueError('Invalid complete rollout')
    if status['gpu_id']!=gpu or status['scene_seed']!=scene['policy_seed'] or config['reference_setup_sha256']!=scene['reference_sha256'] or config['checkpoint_sha256']!=manifest['evaluation_checkpoint_sha256']:raise ValueError('Scene/seed/GPU/model mismatch')
    if read(ep/'repeat_audit.json')['status']!='passed':raise ValueError('Frozen physical-event audit failed')
    actions=audit_run(attempt);write(ep/'model_action_audit.json',actions)
    if actions['status']!='passed':raise ValueError('Model action audit failed')
    media=video_check(ep/'evaluation.mp4',status);write(ep/'video_check.json',media)
    native=dict(source_export_episode=scene['source_export_episode'],seed=scene['policy_seed'],reference_sha256=scene['reference_sha256'],executed_actions=steps,
        physical_returns=status['repeat_returns_completed'],physical_cycles=status['repeat_cycles_completed'],successful_cycles=status['repeat_cycles_successful'],task_success=bool(status['repeat_collection_success']),
        model_action_audit='passed',scored_payload_kg=status['repeat_final_payload_mass_kg'],retention_ratio=status.get('repeat_deposit_retention_ratio'),failure_mode=status['repeat_failure_mode'],
        status_file=str(ep/'episode_status.json'),video=str(ep/'evaluation.mp4'),video_check=media,rollout_wall_seconds=status.get('rollout_time_from_policy_start_seconds'))
    result,revised,changes=revised_episode(native,status,spec)
    canonical=output/'scoring_no_empty_bucket/episodes'/f"scene_{scene['source_export_episode']:04d}";canonical.mkdir(parents=True,exist_ok=True)
    write(canonical/'episode_status.json',revised);write(canonical/'revision.json',dict(scoring_policy=POLICY,changes=changes,native_status_sha256=digest(ep/'episode_status.json'),actions_and_trajectory_unchanged=True))
    cycles=[c for c in revised['repeat_cycles'] if c.get('physical_cycle_completed')]
    result.update(canonical_status_file=str(canonical/'episode_status.json'),cycle_deliveries_kg=[c['delivered_mass_kg'] for c in cycles],
        first_cycle_success=bool(cycles and cycles[0]['success']),first_five_success=len(cycles)>=5 and all(c['success'] for c in cycles[:5]),at_least_eight_qualified=sum(c['success'] for c in cycles)>=8)
    write(attempt/'result.json',result)
    alias=output/'videos'/f"scene_{scene['source_export_episode']:04d}.mp4";alias.parent.mkdir(exist_ok=True)
    if not alias.exists():alias.symlink_to(os.path.relpath(ep/'evaluation.mp4',alias.parent))
    return result


def trial(output,manifest,scene,gpu):
    scene_dir=output/'scenes'/f"scene_{scene['source_export_episode']:04d}"
    if (scene_dir/'result.json').exists():return read(scene_dir/'result.json')
    for index in [1,2]:
        attempt=scene_dir/f'attempt_{index:02d}'
        if attempt.exists():
            progress=attempt/'evaluation/workers/worker_00/progress.json'
            if (attempt/'infrastructure_error.json').exists() and progress.exists() and read(progress).get('steps')==0:
                continue
            raise RuntimeError('Existing attempt requires review; refusing to overwrite evidence '+str(attempt))
        attempt.mkdir(parents=True,exist_ok=False)
        wait_health(output);capacity(gpu);require_space(ROOT,12);verify(manifest);argv=command(manifest,scene,attempt,gpu);write(attempt/'launch.json',dict(command=argv,started_utc=now()))
        try:
            with (attempt/'launch.log').open('w') as log:
                process=subprocess.Popen(argv,cwd=ROOT,env=environment(output,manifest,gpu),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                write(attempt/'process.json',dict(pid=process.pid,gpu=gpu));code=process.wait()
            write(attempt/'launch_result.json',dict(exit_code=code))
            if code:raise RuntimeError('Evaluator exit '+str(code))
            verify(manifest);result=score_attempt(output,manifest,scene,attempt,gpu);write(attempt.parent/'result.json',result);return result
        except Exception as error:
            write(attempt/'infrastructure_error.json',dict(error=repr(error),updated_utc=now()))
            status=attempt/'evaluation/episodes/episode_0001/episode_status.json'
            if status.exists() and read(status).get('status')=='completed' and not read(status).get('error'):
                raise RuntimeError('Completed model outcome failed evidence checks; not rerunning for a better score') from error
            if index==2:raise
    raise AssertionError('Unreachable')


def summary(output,manifest):
    rows=[read(p) for p in sorted((output/'scenes').glob('scene_*/result.json'))];n=len(rows);completed=sum(r['physical_cycles'] for r in rows);qualified=sum(r['successful_cycles'] for r in rows)
    report=dict(updated_utc=now(),valid_completed=n,requested=39,target_rounds=390,ten_return_scenes=sum(r['physical_returns']==10 for r in rows),qualified_rounds=qualified,completed_rounds=completed,
        qualified_rate_of_completed=qualified/completed if completed else None,first_round_success_scenes=sum(r['first_cycle_success'] for r in rows),
        first_five_all_qualified_scenes=sum(r['first_five_success'] for r in rows),at_least_eight_qualified_scenes=sum(r['at_least_eight_qualified'] for r in rows),
        all_ten_qualified_scenes=sum(r['physical_cycles']==10 and r['successful_cycles']==10 for r in rows),full_task_success_scenes=sum(r['task_success'] for r in rows),infrastructure_errors=[str(p) for p in (output/'scenes').glob('scene_*/attempt_02/infrastructure_error.json')],episodes=rows,
        scoring_policy=POLICY,return_empty_bucket_required=False,partial=n!=39,baseline_weights_replaced=False)
    write(output/'summary.json',report);return report


def main(args):
    if args.run_prepared:manifest=read(args.output/'manifest.json');verify(manifest)
    else:manifest=prepare(args.output);configuration_check(args.output,manifest)
    if args.prepare_only:
        write(args.output/'status.json',dict(status='prepared_configuration_passed',valid_completed=0,requested=39,updated_utc=now()));return
    wait_health(args.output);verify(manifest)
    first=next(s for s in manifest['scenes'] if s['source_export_episode']==112)
    write(args.output/'status.json',dict(status='first_formal_scene',scene=112,requested=39,updated_utc=now()));trial(args.output,manifest,first,manifest['gpus'][0]);summary(args.output,manifest)
    others=[s for s in manifest['scenes'] if s['source_export_episode']!=112]
    def lane(index):
        for scene in others[index::2]:trial(args.output,manifest,scene,manifest['gpus'][index])
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(lane,i) for i in [0,1]]
        while not all(f.done() for f in futures):
            report=summary(args.output,manifest);write(args.output/'status.json',dict(status='evaluating',valid_completed=report['valid_completed'],requested=39,updated_utc=now()));time.sleep(15)
        for f in futures:f.result()
    report=summary(args.output,manifest)
    if report['valid_completed']!=39:raise RuntimeError('Incomplete cohort')
    write(args.output/'status.json',dict(status='completed',valid_completed=39,requested=39,summary=str(args.output/'summary.json'),updated_utc=now()))
    if (args.output/'runtime_cache').exists():shutil.rmtree(args.output/'runtime_cache')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=lambda p:Path(p).resolve(),required=True);p.add_argument('--prepare-only',action='store_true');p.add_argument('--run-prepared',action='store_true');args=p.parse_args()
    try:main(args)
    except Exception as error:
        if args.output.exists():write(args.output/'status.json',dict(status='infrastructure_or_audit_error',error=repr(error),updated_utc=now()))
        raise
