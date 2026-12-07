"""Wait for real NVML/driver health before resuming untouched ACT model trials."""
import argparse,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(os.environ.get('ACT_PROJECT_ROOT',Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(ROOT/'scripts'))
from eval_smolvla_repeat40 import atomic_json,read,now,digest
RUNTIME=ROOT/'outputs/experiments/act_training_alternatives_runtime_20261119_01/python'


def health():
    probes=[]
    # CUDA/NVML can work while the graphics device open blocks indefinitely.
    # Probe in an expendable subprocess so no renderer starts in that state.
    graphics_probe=[sys.executable,'-c','import os; fd=os.open("/dev/nvidia-modeset", os.O_RDWR|os.O_NONBLOCK); os.close(fd); print("modeset open/close passed")']
    for args in [graphics_probe,['/usr/bin/nvidia-smi','--query-gpu=uuid,persistence_mode','--format=csv,noheader'],['/usr/bin/nvidia-smi','-q']]:
        started=time.time()
        try:
            result=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=6)
            probes.append(dict(command=args,exit_code=result.returncode,elapsed_seconds=time.time()-started,output_bytes=len(result.stdout),output_tail=result.stdout[-900:]))
            if result.returncode!=0:return dict(healthy=False,probes=probes,checked_utc=now())
        except subprocess.TimeoutExpired as error:
            value=error.stdout or b'';value=value.decode(errors='replace') if isinstance(value,bytes) else value
            probes.append(dict(command=args,timed_out=True,elapsed_seconds=time.time()-started,output_tail=value[-900:]))
            return dict(healthy=False,probes=probes,checked_utc=now())
    return dict(healthy=True,probes=probes,checked_utc=now())


def run(output):
    manifest=read(output/'manifest.json')
    for file,sha in manifest['protected_sha256'].items():
        if digest(Path(file))!=sha:raise ValueError('Protected dependency changed '+file)
    shutil.copy2(ROOT/'scripts/run_act_ten_round_parameter_search.py',output/'recovery_runner.py')
    atomic_json(output/'driver_recovery.json',dict(started_utc=now(),reason='Both first attempts timed out before any policy action; nvidia-smi persistence/full queries hang',automatic_resume=True,
        driver_or_gpu_reset_performed=False,model_or_scoring_changes=False,retry_only_zero_action_startup_attempts=True,recovery_runner_sha256=digest(output/'recovery_runner.py')))
    attempt=0
    while attempt<2:
        result=health();atomic_json(output/'driver_health.json',result)
        if not result['healthy']:
            completed=len(list((output/'runs/original_seed').glob('*/scene_*/result.json')))
            atomic_json(output/'status.json',dict(status='waiting_for_gpu_driver_health',valid_completed_runs=completed,requested_runs=12,automatic_resume=True,
                reason='NVML persistence/full query timed out or failed; model actions not started',checked_utc=result['checked_utc'],baseline_replaced=False))
            time.sleep(30);continue
        attempt+=1
        atomic_json(output/'status.json',dict(status='restarting_after_driver_health_check',attempt=attempt,updated_utc=now(),baseline_replaced=False))
        argv=[str(RUNTIME),'-u','-B',str(output/'recovery_runner.py'),'--output',str(output),'--run-prepared','--resume']
        with (output/f'driver_recovery_attempt_{attempt:02d}.log').open('w') as log:
            process=subprocess.Popen(argv,cwd=ROOT,env={**os.environ,'ACT_PROJECT_ROOT':str(ROOT),'OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','HF_HUB_OFFLINE':'1'},stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            atomic_json(output/'recovery_child.json',dict(pid=process.pid,command=argv,started_utc=now()));code=process.wait()
        if code==0:return
        status=read(output/'status.json')
        if 'Protected dependency' in status.get('error','') or 'splice' in status.get('error',''):return
        time.sleep(30)
    atomic_json(output/'status.json',dict(status='stopped_infrastructure_error_after_retries',automatic_resume=False,baseline_replaced=False,updated_utc=now()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=lambda p:Path(p).resolve(),required=True);p.add_argument('--probe-only',action='store_true');a=p.parse_args()
    try:
        if a.probe_only:print(health())
        else:run(a.output)
    except Exception as error:
        if a.output.exists():atomic_json(a.output/'status.json',dict(status='recovery_infrastructure_error',error=repr(error),baseline_replaced=False,updated_utc=now()))
        raise
