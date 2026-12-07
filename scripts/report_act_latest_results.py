"""Reproduce detailed recent ACT comparisons from immutable episode records."""
import argparse,csv,json,math,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/experiments/act_hdr_baseline_repeatability_20261120_02/repeats'
THREE=ROOT/'outputs/experiments/act_visual_direction_validation_20261120_02'
DRIFT=ROOT/'outputs/experiments/act_executed_drift_20261121_02'
FOCUS=ROOT/'outputs/experiments/act_execution_focused_20261121_01'


def read(p):return json.loads(Path(p).read_text())


def row(folder,model,scene,repeat,prefix=2000):
    ep=folder/'evaluation/episodes/episode_0001';status=read(ep/'episode_status.json');final=None
    with (ep/'steps.jsonl').open() as trace:
        for line in trace:
            r=json.loads(line)
            if r['step']>=prefix:break
            final=r
    assert final['step']==prefix-1
    cycles=[c for c in status['repeat_cycles'] if c.get('returned') and isinstance(c.get('end_step'),int) and c['end_step']<prefix]
    completed_ids={c['cycle_index'] for c in cycles}
    active=[c for c in status['repeat_cycles'] if isinstance(c.get('start_step'),int) and c['start_step']<prefix and c['cycle_index'] not in completed_ids]
    phase='seek_dig'
    if active:
        current=active[0]
        if isinstance(current.get('dump_step'),int) and current['dump_step']<prefix:phase='return_to_pile'
        elif isinstance(current.get('carry_departure_step'),int) and current['carry_departure_step']<prefix:phase='carry_to_unload'
    if status['policy_steps_executed']==prefix:phase=status['repeat_phase']
    mass=final['particle_transfer_metrics']['payload_particles']*final['evaluation_particle_ids']['metric_point_mass_kg']
    if status['policy_steps_executed']==prefix:assert abs(mass-status['repeat_final_payload_mass_kg'])<1e-6
    bad=[dict(cycle=c['cycle_index']+1,reason=c.get('failure_mode'),delivered_kg=c.get('delivered_mass_kg')) for c in cycles if not c.get('success')]
    result=dict(model=model,scene=scene,repeat=repeat,steps=prefix,completed_cycles=len(cycles),successful_cycles=sum(bool(c.get('success')) for c in cycles),
        failed_completed_cycles=len(bad),final_truck_kg=mass,mean_completed_cycle_seconds=statistics.mean(c['cycle_time_seconds'] for c in cycles),
        cutoff_phase=phase,failed_cycle_details=bad,per_cycle_delivered_kg=[c.get('delivered_mass_kg') for c in cycles],
        source_folder=str(folder),source_full_steps=status['policy_steps_executed'],full_record_success=bool(status['repeat_collection_success']))
    return result,cycles


def joint_validation(output):
    import sys,numpy as np,torch
    sys.path.insert(0,str(ROOT/'scripts'))
    import run_act_training_alternatives as common
    from excavator_vlm.policies.act.inference import load_act
    source=ROOT/'outputs/experiments/act_training_alternatives_20261119_01/velocity/train/checkpoints/008000/pretrained_model'
    checkpoints=dict(baseline=source,executed_drift=Path(read(DRIFT/'pilot/status.json')['checkpoint']),execution_focused=Path(read(FOCUS/'pilot/status.json')['checkpoint']))
    stats=read(source.parents[2]/'normalization_stats.json');std=torch.tensor(stats['action']['std']);torch.set_num_threads(4)
    ids=read(source/'benchmark_provenance.json')['split_manifest']['validation'];result={}
    for name,checkpoint in checkpoints.items():
        policy,_,_=load_act(checkpoint,'cpu',original_act=True);sums=torch.zeros(4);count=0
        with torch.no_grad():
            for episode in ids:
                d=common.cpu_data(episode);features=torch.from_numpy(d['features']);base=torch.from_numpy(d['base']);target=torch.from_numpy(d['target'])
                prediction=base+policy.model.memory_adapter(features[None])[0][0].reshape_as(base)
                valid=~torch.from_numpy(d['padding'])[:,0];sums+=((prediction[valid,0]-target[valid,0]).abs()*std).sum(0);count+=int(valid.sum())
        values=(sums/count).tolist();result[name]=dict(first_action_joint_mae_rad_s=dict(zip(['swing','boom','arm','bucket'],values)),observations=count)
        if name!='baseline':assert abs(sum(values)/4-read(checkpoint.parents[3]/'status.json')['validation']['all']['first_action_mae'])<1e-5
        del policy
    (output/'joint_validation.json').write_text(json.dumps(result,indent=2)+'\n');return result


def main(args):
    args.output.mkdir(parents=True,exist_ok=True);rows=[];cycles={}
    for scene in [50,112]:
        for repeat in [1,2,3]:
            folder=BASE/f'scene_{scene:04d}_repeat_{repeat:02d}' if repeat<3 else THREE/f'scene_{scene:04d}_baseline'
            item,c=row(folder,'baseline',scene,repeat);rows.append(item);cycles[('baseline',scene,repeat)]=c
        for name,root in [('executed_drift',DRIFT),('execution_focused',FOCUS)]:
            for repeat in [1,2]:
                item,c=row(root/f'hdr_repeats/scene_{scene:04d}_repeat_{repeat:02d}',name,scene,repeat);rows.append(item);cycles[(name,scene,repeat)]=c
    aggregates={};matched={}
    for scene in [50,112]:
        aggregates[str(scene)]={};matched[str(scene)]={};length=3 if scene==50 else 6
        for model in ['baseline','executed_drift','execution_focused']:
            selected=[r for r in rows if r['scene']==scene and r['model']==model]
            aggregates[str(scene)][model]=dict(runs=len(selected),successful_cycle_mean=statistics.mean(r['successful_cycles'] for r in selected),
                completed_cycle_mean=statistics.mean(r['completed_cycles'] for r in selected),truck_mass_mean_kg=statistics.mean(r['final_truck_kg'] for r in selected),
                failed_completed_cycles=sum(r['failed_completed_cycles'] for r in selected),successful_completed_cycles=sum(r['successful_cycles'] for r in selected),
                completed_cycles=sum(r['completed_cycles'] for r in selected))
            subset=[c for key,values in cycles.items() if key[0]==model and key[1]==scene for c in values[:length]]
            assert len(subset)==length*len(selected)
            matched[str(scene)][model]=dict(matched_first_cycles=length,observations=len(subset),
                dig_seconds=statistics.mean((c['carry_departure_step']-c['dig_step'])*.1 for c in subset),
                carry_dump_seconds=statistics.mean((c['dump_step']-c['carry_departure_step'])*.1 for c in subset),
                return_seconds=statistics.mean((c['end_step']-c['dump_step'])*.1 for c in subset),
                cycle_seconds=statistics.mean(c['cycle_time_seconds'] for c in subset),delivered_mass_mean_kg=statistics.mean(c['delivered_mass_kg'] for c in subset))
    full=[]
    for folder in [ROOT/'outputs/experiments/act_velocity_holdout8_20261119_01/scene_0112',THREE/'scene_0112_baseline']:
        ep=folder/'evaluation/episodes/episode_0001';s=read(ep/'episode_status.json');cfg=read(folder/'evaluation/config.json')
        full.append(dict(folder=str(folder),lighting=cfg.get('render_lighting_profile','authored_original'),completed=s['repeat_cycles_completed'],successful=s['repeat_cycles_successful'],success=s['repeat_collection_success'],steps=s['policy_steps_executed'],truck_mass_kg=s['repeat_final_payload_mass_kg'],retention=s['repeat_deposit_retention_ratio']))
    report=dict(scope='Recent 2000-step development comparisons, baseline three runs vs two per candidate. Third baseline reconstructed strictly at step 1999 from its longer run. All current-model mass checks match stored final summaries.',rows=rows,aggregates=aggregates,matched_phases=matched,baseline_full_success_examples=full)
    if args.joint_validation:report['joint_validation']=joint_validation(args.output)
    (args.output/'detailed_results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    with (args.output/'runs.csv').open('w',newline='') as file:
        fields=['model','scene','repeat','steps','completed_cycles','successful_cycles','failed_completed_cycles','final_truck_kg','mean_completed_cycle_seconds','cutoff_phase','source_folder']
        writer=csv.DictWriter(file,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--joint-validation',action='store_true');main(p.parse_args())
