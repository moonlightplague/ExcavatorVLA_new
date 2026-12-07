"""Model-only parameter search ranked by ten-cycle completion and qualified cycles."""
import argparse,ast,json,math,os,shutil,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT=Path(os.environ.get('ACT_PROJECT_ROOT',Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(ROOT/'scripts'))
from eval_smolvla_repeat40 import atomic_json,read,digest,now,evaluation_environment
from audit_act_model_only import audit_run
from act_evaluation_storage import require_space,release_completed_caches
SOURCE=ROOT/'outputs/experiments/act_training_alternatives_20261119_01/velocity/train/checkpoints/008000/pretrained_model'
RECOVERY=ROOT/'outputs/experiments/act_timeout_search_24h_20261203_01/models/mixed_08/checkpoint/pretrained_model'
FROZEN=ROOT/'outputs/experiments/act_loaded_recovery_finetune_20261201_01/closed_loop_runtime'
HISTORY=ROOT/'outputs/experiments/act_velocity_holdout8_20261119_01'
RUNTIME=ROOT/'outputs/experiments/act_training_alternatives_runtime_20261119_01'
SCENES=[143,112,50,80]


def pin_evaluation(output):
    manifest=read(FROZEN/'source_manifest.json')
    for name,sha in manifest['isolated'].items():
        if digest(FROZEN/name)!=sha:raise ValueError('Frozen evaluator changed '+name)
    target=output/'evaluation_runtime';target.mkdir()
    pending=['evaluator_single_hdr','repeat_eval','repeat_mass_physical'];done=set();files={}
    while pending:
        name=pending.pop()
        if name in done:continue
        done.add(name);path=FROZEN/(name+'.py')
        if not path.exists():path=ROOT/'scripts'/(name+'.py')
        if not path.exists():continue
        content=path.read_text();shutil.copy2(path,target/path.name);files[str(target/path.name)]=digest(path)
        for node in ast.walk(ast.parse(content)):
            names=[n.name.split('.')[0] for n in node.names] if isinstance(node,ast.Import) else [node.module.split('.')[0]] if isinstance(node,ast.ImportFrom) and node.module and node.level==0 else []
            for module in names:
                if (ROOT/'scripts'/(module+'.py')).exists() or (FROZEN/(module+'.py')).exists():pending.append(module)
    scoring=(target/'repeat_mass_physical.py').read_text()
    if 'bucket_not_empty_after_return' not in scoring or 'delivered and scooped and empty' not in scoring:raise ValueError('Original qualification rule missing')
    atomic_json(output/'evaluation_source_manifest.json',dict(profile='single_authored_hdr_v1',original_empty_bucket_qualification_preserved=True,files=files))
    return files


def prepare_models(output):
    import torch
    from safetensors.torch import load_file,save_file
    from excavator_vlm.policies.act.inference import load_act
    import importlib.util
    torch.set_num_threads(4)
    original=load_file(str(SOURCE/'model.safetensors'));recovered=load_file(str(RECOVERY/'model.safetensors'))
    if original.keys()!=recovered.keys():raise ValueError('Model state schemas differ')
    for key in original:
        if not key.startswith('model.memory_adapter.') and not torch.equal(original[key],recovered[key]):raise ValueError('Frozen core differs '+key)
    source_meta=read(SOURCE/'benchmark_provenance.json');recovery_meta=read(RECOVERY/'benchmark_provenance.json')
    parent=recovery_meta['mixed_recovery_training']
    if Path(parent['source'])!=SOURCE or not set(parent['recovery_parents'])<=set(source_meta['split_manifest']['train']):raise ValueError('Recovery source or training split mismatch')
    for name in ['config.json',*[p.name for p in SOURCE.glob('policy_*')]]:
        if digest(SOURCE/name)!=digest(RECOVERY/name):raise ValueError('Processor/config differs '+name)
    models={'velocity_8k':SOURCE};proof={}
    for alpha in [.25,.5]:
        name=f'memory_mix_{int(alpha*100):03d}';checkpoint=output/'models'/name/'pretrained_model';checkpoint.mkdir(parents=True)
        for path in SOURCE.iterdir():
            if path.is_file() and path.name not in ['model.safetensors','benchmark_provenance.json']:shutil.copy2(path,checkpoint/path.name)
        values={key:torch.lerp(value,recovered[key],alpha) if key.startswith('model.memory_adapter.') else value for key,value in original.items()}
        for key in original:
            if not key.startswith('model.memory_adapter.'):assert torch.equal(values[key],original[key])
        save_file(values,str(checkpoint/'model.safetensors'))
        meta={**source_meta,'offline_memory_parameter_interpolation':dict(source=str(SOURCE),source_sha256=digest(SOURCE/'model.safetensors'),recovery=str(RECOVERY),recovery_sha256=digest(RECOVERY/'model.safetensors'),recovery_share=alpha,
            scope='One saved learned model; no inference ensemble, state-dependent switching, controller, guard or action mixing',frozen_core_unchanged=True)}
        atomic_json(checkpoint/'benchmark_provenance.json',meta)
        policy,pre,_=load_act(checkpoint,'cpu',original_act=True)
        restored,_,_=load_act(checkpoint,'cpu',original_act=True)
        spec=importlib.util.spec_from_file_location('ten_round_rgb_reader',ROOT/'ExcavatorVLA-vlm/excavator_vlm/policies/act/visual_training.py');visual=importlib.util.module_from_spec(spec);spec.loader.exec_module(visual)
        episode=visual.RGBEpisodes(ROOT/'outputs/experiments/act_repeat_control_repair_data_20261118_01/dataset').load(source_meta['split_manifest']['validation'][0],3)
        policy.reset();restored.reset()
        with torch.no_grad():
            for frame in range(3):
                raw,_,_,_=visual.batch_at([episode],frame);batch=pre(raw)
                a=policy.predict_action_chunk(dict(batch));b=restored.predict_action_chunk(dict(batch))
                assert a.shape==(1,10,4) and torch.isfinite(a).all();torch.testing.assert_close(a,b,rtol=0,atol=0)
        proof[name]=dict(strict_load=True,native_rgb_three_observations=True,exact_repeatability=True,frozen_core_unchanged=True,sha256=digest(checkpoint/'model.safetensors'),recovery_share=alpha)
        models[name]=checkpoint;del policy,restored,values
    atomic_json(output/'model_preflight.json',dict(status='passed',models=proof,train_parents_only=True,source_preserved=True))
    return models


def protected_sources(output,models,pinned):
    protected=dict(pinned)
    for checkpoint in models.values():
        for path in checkpoint.iterdir():
            if path.is_file():protected[str(path)]=digest(path)
    for path in [ROOT/'scripts/audit_act_model_only.py',ROOT/'scripts/act_evaluation_storage.py',ROOT/'ExcavatorVLA-vlm/excavator_vlm/policies/act/inference.py',ROOT/'ExcavatorVLA-isaac/assets/usd/excavator_scene.usd',ROOT/'outputs/experiments/act_hdr_baseline_repeatability_20261120_02/simulator_single_hdr.py',*list((ROOT/'ExcavatorVLA-smolvla/excavator_common').glob('*.py'))]:
        protected[str(path)]=digest(path)
    for scene in SCENES:
        argv=read(HISTORY/f'scene_{scene:04d}/launch.json')['command'];path=Path(argv[argv.index('--reference-episode')+1]);protected[str(path)]=digest(path)
    return protected


def verify(protected):
    for name,sha in protected.items():
        if digest(Path(name))!=sha:raise ValueError('Protected dependency changed '+name)


def inventory():
    text=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True)
    gpus=text.strip().splitlines()
    if len(gpus)!=2:raise RuntimeError('Expected two GPUs')
    return gpus


def wait_capacity(gpu,folder):
    while True:
        result=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        free,util=[int(v.strip()) for v in result.strip().split(',')]
        if free>=12000 and util<=15:return
        atomic_json(folder/'status.json',dict(status='waiting_for_gpu_capacity',free_mib=free,utilization=util,updated_utc=now()));time.sleep(20)


def command(output,job,model):
    argv=list(read(HISTORY/f"scene_{job['scene']:04d}/launch.json")['command'])
    argv[argv.index(str(ROOT/'scripts/eval_smolvla_success.py'))]=str(output/'evaluation_runtime/evaluator_single_hdr.py')
    changes={'--checkpoint':str(model),'--output':str(Path(job['folder'])/'evaluation'),'--gpus':job['gpu'],'--steps':'5000','--replan-interval':'3','--seed':str(job['seed'])}
    for flag,value in changes.items():
        if argv.count(flag)!=1:raise ValueError('Ambiguous argument '+flag)
        argv[argv.index(flag)+1]=value
    return argv


def make_jobs(output,stage,names,models,gpus):
    jobs=[]
    for i,scene in enumerate(SCENES):
        gpu=gpus[0 if scene in [143,112] else 1]
        recorded=read(HISTORY/f'scene_{scene:04d}/launch.json')['command'];seed=int(recorded[recorded.index('--seed')+1]) if stage=='original_seed' else 2026120500+scene
        ordering=names[i%len(names):]+names[:i%len(names)]
        for name in ordering:
            jobs.append(dict(scene=scene,model=name,stage=stage,gpu=gpu,seed=seed,folder=str(output/'runs'/stage/name/f'scene_{scene:04d}')))
    return jobs


def worker(output,jobs,gpu,models,protected,resume=False):
    for job in [j for j in jobs if j['gpu']==gpu]:
        folder=Path(job['folder'])
        if folder.exists():
            if not resume:raise RuntimeError('Run directory already exists '+str(folder))
            if (folder/'result.json').exists():
                previous=read(folder/'result.json')
                if previous['gpu']!=gpu or previous['seed']!=job['seed'] or audit_run(folder)['status']!='passed':raise ValueError('Completed run cannot be resumed under changed conditions')
                continue
            episode=folder/'evaluation/episodes/episode_0001';trace=episode/'steps.jsonl';status=episode/'episode_status.json'
            if (trace.exists() and trace.stat().st_size) or (status.exists() and read(status).get('policy_steps_executed',0)):
                raise RuntimeError('Refusing to replace or splice any executed trajectory: '+str(folder))
            archive=output/'aborted_startup'/str(time.time_ns())/job['stage']/job['model']/folder.name
            archive.parent.mkdir(parents=True,exist_ok=True);folder.rename(archive)
        folder.mkdir(parents=True)
        wait_capacity(gpu,folder);require_space(ROOT,12);verify(protected)
        argv=command(output,job,models[job['model']]);env=evaluation_environment(folder);env.update(CUDA_VISIBLE_DEVICES=gpu,PYTHONPATH=str(RUNTIME)+':'+str(ROOT/'ExcavatorVLA-vlm'))
        cudnn=Path(argv[0]).parents[1]/'lib/python3.12/site-packages/nvidia/cudnn/lib';env['LD_LIBRARY_PATH']=str(cudnn)+':'+env.get('LD_LIBRARY_PATH','')
        atomic_json(folder/'launch.json',dict(command=argv,job=job,started_utc=now()))
        try:
            with (folder/'launch.log').open('w') as log:
                process=subprocess.Popen(argv,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                atomic_json(folder/'status.json',dict(status='evaluating',pid=process.pid,updated_utc=now()));code=process.wait()
            atomic_json(folder/'launch_result.json',dict(exit_code=code))
            if code:raise RuntimeError('Evaluator exited '+str(code))
            episode=folder/'evaluation/episodes/episode_0001';status=read(episode/'episode_status.json');spec=read(episode/'repeat_task_spec.json')
            if status.get('error') or status.get('status')!='completed' or status['gpu_id']!=gpu:raise RuntimeError('Incomplete or wrong-GPU rollout')
            if spec.get('return_empty_bucket_particles')!=5 or spec.get('return_empty_bucket_required') is False:raise ValueError('Original success policy not preserved')
            audit=audit_run(folder);atomic_json(folder/'model_action_audit.json',audit)
            if audit['status']!='passed' or read(episode/'repeat_audit.json')['status']!='passed':raise ValueError('Action or physical-event audit failed')
            verify(protected)
            bad=[dict(cycle=c['cycle_index']+1,reason=c.get('failure_mode'),delivered_kg=c.get('delivered_mass_kg')) for c in status['repeat_cycles'] if c.get('returned') and not c.get('success')]
            row={**job,'status':'completed','completed_cycles':status['repeat_cycles_completed'],'qualified_cycles':status['repeat_cycles_successful'],'full_task_success':bool(status['repeat_collection_success']),
                'executed_steps':status['policy_steps_executed'],'final_truck_mass_kg':status['repeat_final_payload_mass_kg'],'terminal_phase':status['repeat_phase'],'failed_qualified_cycles':bad,'action_audit':'passed'}
            atomic_json(folder/'result.json',row);atomic_json(folder/'status.json',dict(status='completed',updated_utc=now()));release_completed_caches(folder.parent)
        except Exception as error:
            atomic_json(folder/'status.json',dict(status='infrastructure_or_audit_error',error=repr(error),updated_utc=now()));raise


def summarize(output,jobs,names):
    results=[];active=[]
    for job in jobs:
        folder=Path(job['folder'])
        if (folder/'result.json').exists():results.append(read(folder/'result.json'))
        else:
            progress=folder/'evaluation/workers/worker_00/progress.json';state=folder/'status.json'
            if progress.exists():active.append({**job,'progress':read(progress)})
            elif state.exists():active.append({**job,'progress':read(state)})
    ranking=[]
    for name in names:
        rows=[r for r in results if r['model']==name]
        ranking.append(dict(model=name,runs=len(rows),panel_complete=len(rows)==4,ten_round_scenes=sum(r['completed_cycles']==10 for r in rows),qualified_cycles=sum(r['qualified_cycles'] for r in rows),completed_cycles=sum(r['completed_cycles'] for r in rows),full_task_successes=sum(r['full_task_success'] for r in rows),
            scene112_completed=next((r['completed_cycles'] for r in rows if r['scene']==112),None)))
    ranking.sort(key=lambda r:(r['panel_complete'],r['ten_round_scenes'],r['qualified_cycles'],r['completed_cycles'],r['full_task_successes']),reverse=True)
    report=dict(updated_utc=now(),completed_runs=len(results),requested_runs=len(jobs),results=results,ranking=ranking,active=active,
        scope='Full 5000-step ten-round development comparison; ranking prioritizes scenes reaching ten rounds, then qualified rounds; no action interventions or automatic baseline replacement')
    return report


def stage(output,label,names,models,gpus,protected,resume=False):
    jobs=make_jobs(output,label,names,models,gpus);atomic_json(output/f'{label}_jobs.json',jobs)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(worker,output,jobs,gpu,models,protected,resume) for gpu in gpus]
        while not all(f.done() for f in futures):
            report=summarize(output,jobs,names);atomic_json(output/f'{label}_summary.json',report);atomic_json(output/'status.json',dict(status='evaluating',stage=label,completed_runs=report['completed_runs'],requested_runs=len(jobs),active=report['active'],updated_utc=now()));time.sleep(15)
        for future in futures:future.result()
    report=summarize(output,jobs,names);atomic_json(output/f'{label}_summary.json',report)
    if report['completed_runs']!=len(jobs):raise RuntimeError('Incomplete panel')
    return report


def run(args):
    if args.run_prepared:
        manifest=read(args.output/'manifest.json');models={k:Path(v) for k,v in manifest['models'].items()};protected=manifest['protected_sha256'];verify(protected)
    else:
        args.output.mkdir(parents=True,exist_ok=False);atomic_json(args.output/'status.json',dict(status='preparing',updated_utc=now()));shutil.copy2(Path(__file__),args.output/'run.py')
        pinned=pin_evaluation(args.output);models=prepare_models(args.output);protected=protected_sources(args.output,models,pinned)
        manifest=dict(created_utc=now(),models={k:str(v) for k,v in models.items()},protected_sha256=protected,scenes=SCENES,steps=5000,repeat_cycles=10,replan_interval=3,
            objective='Maximize scenes with ten physically completed rounds, then total qualified rounds; preserve scene112 ten-round ability',
            original_success_policy_preserved=True,source_preserved=True,no_runtime_blending=True,heldout_parents_used_for_training=False,automatic_model_promotion=False)
        atomic_json(args.output/'manifest.json',manifest)
    if args.prepare_only:
        atomic_json(args.output/'status.json',dict(status='prepared_preflight_passed',updated_utc=now()));return
    require_space(ROOT,16);gpus=inventory();atomic_json(args.output/'hardware.json',dict(gpus=gpus,updated_utc=now()))
    first=stage(args.output,'original_seed',list(models),models,gpus,protected,args.resume)
    base=next(r for r in first['ranking'] if r['model']=='velocity_8k');candidates=[r for r in first['ranking'] if r['model']!='velocity_8k' and r['scene112_completed']==10]
    score=lambda r:(r['ten_round_scenes'],r['qualified_cycles'],r['completed_cycles'],r['full_task_successes'])
    best=max(candidates,key=score) if candidates else None
    if best and score(best)>score(base):
        atomic_json(args.output/'decision.json',dict(action='fresh_seed_confirmation',candidate=best,baseline=base,scope='Original-seed development screening only'))
        confirmation=stage(args.output,'fresh_seed',['velocity_8k',best['model']],models,gpus,protected,args.resume)
        atomic_json(args.output/'status.json',dict(status='completed',baseline_replaced=False,confirmation_ranking=confirmation['ranking'],updated_utc=now()))
    else:
        atomic_json(args.output/'decision.json',dict(action='retain_original_baseline',baseline=base,ranking=first['ranking'],reason='No candidate improved ten-round/qualified-round objective while retaining ten-round scene112 completion'))
        atomic_json(args.output/'status.json',dict(status='completed_no_verified_upgrade',baseline_replaced=False,updated_utc=now()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=lambda p:Path(p).resolve(),required=True);p.add_argument('--prepare-only',action='store_true');p.add_argument('--run-prepared',action='store_true');p.add_argument('--resume',action='store_true');args=p.parse_args()
    try:run(args)
    except Exception as error:
        if args.output.exists():atomic_json(args.output/'status.json',dict(status='infrastructure_or_audit_error',error=repr(error),baseline_replaced=False,updated_utc=now()))
        raise
