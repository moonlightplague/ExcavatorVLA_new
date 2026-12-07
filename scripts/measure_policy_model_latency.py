"""Record one synchronized predict_action_chunk call on a real held-out input."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(os.environ.get('EXCAVATOR_PROJECT_ROOT', Path(__file__).resolve().parents[1]))
sys.path[:0] = [str(ROOT / 'ExcavatorVLA-vlm'), str(ROOT / 'scripts')]


def gpu_snapshot():
    result = subprocess.run(
        ['nvidia-smi', '--query-gpu=index,uuid,name,memory.used,memory.free,utilization.gpu',
         '--format=csv,noheader'], capture_output=True, text=True, check=True)
    return result.stdout.strip().splitlines()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('smolvla', 'pi05'), required=True)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--memory-limit-gib', type=float, required=True)
    parser.add_argument('--cpu-stage-pi05', action='store_true',
                        help='Load/verify final mixed-precision weights on CPU before moving to CUDA.')
    parser.add_argument('--warmup-calls', type=int, default=0)
    parser.add_argument('--frame-index', type=int, default=0)
    parser.add_argument('--shared-gpu', action='store_true')
    args = parser.parse_args()
    if args.warmup_calls < 0 or args.frame_index < 0:
        parser.error('Warmup count and frame index must be nonnegative')
    if args.output.exists():
        raise FileExistsError(args.output)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.update(HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                      TOKENIZERS_PARALLELISM='false')

    import torch
    from torch.utils.data import default_collate
    from excavator_vlm.policies.pi05.dataset import make_pi05_dataset
    from excavator_vlm.policies.pi05.history import make_history, observation_batch

    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_device(0)
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    limit_bytes = int(args.memory_limit_gib * 1024**3)
    if free_bytes < limit_bytes + 512 * 1024**2:
        raise RuntimeError('Not enough free GPU memory for the capped measurement plus headroom')
    torch.cuda.set_per_process_memory_fraction(limit_bytes / total_bytes, device=0)
    before = gpu_snapshot()
    prepared = args.experiment / 'prepared'
    audit = json.loads((prepared / 'dataset_audit.json').read_text())
    split = json.loads((prepared / 'split_manifest.json').read_text())
    episode = split['test'][0]
    dataset = make_pi05_dataset('local/excavator', audit['dataset'], [episode],
                                10, 'pyav', make_history([-6, -3, 0]))
    raw = observation_batch(default_collate([dataset[args.frame_index]]))
    if args.model == 'smolvla':
        from smolvla_history import load_history
        policy, preprocess, postprocess = load_history(args.checkpoint, 'cuda')
    else:
        from excavator_vlm.policies.pi05.inference import load_pi05
        if args.cpu_stage_pi05:
            from excavator_vlm.policies.pi05.checkpoints import asset_overrides
            from excavator_vlm.policies.pi05.precision import precision_summary
            from excavator_vlm.policies.pi05.processors import make_processors
            manifest = json.loads((args.checkpoint / 'checkpoint.json').read_text())
            saved_config = json.loads((args.checkpoint / 'config.json').read_text())
            # An indexed CPU device preserves the saved BF16 configuration;
            # load_pi05's plain 'cpu' mode intentionally promotes to FP32.
            policy, _, _ = load_pi05(args.checkpoint, 'cpu:0')
            if (policy.config.dtype != saved_config['dtype']
                    or precision_summary(policy) != manifest['parameter_precision']):
                raise RuntimeError('CPU staging changed the saved parameter precision')
            policy.to('cuda')
            policy.config.device = 'cuda'
            stats = json.loads((args.checkpoint / 'normalization_stats.json').read_text())
            preprocess, postprocess = make_processors(
                policy.config, stats, asset_overrides(manifest)['tokenizer_path'])
            if precision_summary(policy) != manifest['parameter_precision']:
                raise RuntimeError('CUDA transfer changed the saved parameter precision')
        else:
            policy, preprocess, postprocess = load_pi05(args.checkpoint, 'cuda')

    with torch.inference_mode():
        processed = preprocess(raw)
    torch.manual_seed(1000)
    torch.cuda.manual_seed_all(1000)
    with torch.inference_mode():
        for _ in range(args.warmup_calls):
            policy.predict_action_chunk(processed)
    torch.cuda.synchronize()
    torch.manual_seed(1000)
    torch.cuda.manual_seed_all(1000)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    # Initialize timing events outside the measured prediction call.
    start.record()
    end.record()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        torch.cuda.synchronize()
        wall_start = time.perf_counter()
        start.record()
        prediction = policy.predict_action_chunk(processed)
        end.record()
        torch.cuda.synchronize()
        synchronized_wall_ms = (time.perf_counter() - wall_start) * 1000
        cuda_event_ms = start.elapsed_time(end)

    # Validation, CPU transfer, and action unnormalization are outside the timer.
    if tuple(prediction.shape) != (1, 10, 4) or not torch.isfinite(prediction).all():
        raise RuntimeError('Invalid prediction; expected finite [1, 10, 4]')
    with torch.inference_mode():
        first_action = postprocess(prediction[:, 0]).detach().cpu().tolist()
    config = policy.config
    weight = args.checkpoint / 'model.safetensors'
    digest = hashlib.file_digest(weight.open('rb'), 'sha256').hexdigest()
    report = {
        'status': 'passed', 'recorded_utc': datetime.now(timezone.utc).isoformat(),
        'model': args.model, 'checkpoint': str(args.checkpoint.resolve()),
        'checkpoint_weight_sha256': digest,
        'scope': 'one predict_action_chunk call; batch=1; saved 10-action horizon',
        'measurement_count': 1, 'model_warmup_calls': args.warmup_calls,
        'cold_first_model_call': args.warmup_calls == 0,
        'synchronized_wall_ms': synchronized_wall_ms, 'cuda_event_ms': cuda_event_ms,
        'cuda_synchronize_before_and_after': True,
        'excluded': ['checkpoint_load', 'dataset_and_video_decode', 'external_input_preprocessor',
                     'external_action_postprocessor', 'action_cpu_transfer', 'simulator', 'rendering'],
        'observation': {'split': 'test', 'episode': episode, 'local_frame': args.frame_index,
                        'dataset': audit['dataset'], 'dataset_fingerprint': audit['fingerprint'],
                        'history_offsets': [-6, -3, 0], 'history_padding': 'repeat_first_with_mask',
                        'state_shape': list(raw['observation.state'].shape),
                        'camera_shapes': {key: list(value.shape) for key, value in raw.items()
                                          if key.startswith('observation.images.') and torch.is_tensor(value)}},
        'prediction_shape': list(prediction.shape), 'first_physical_action': first_action,
        'config': {'dtype': getattr(config, 'dtype', None),
                   'num_steps': getattr(config, 'num_steps', None),
                   'num_inference_steps': getattr(config, 'num_inference_steps', None)},
        'runtime': {'python': sys.executable, 'torch': torch.__version__,
                    'cuda': torch.version.cuda, 'device': torch.cuda.get_device_name(0),
                    'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                    'shared_gpu': args.shared_gpu, 'gpu_before': before, 'gpu_after': gpu_snapshot(),
                    'cpu_staged_loading': args.model == 'pi05' and args.cpu_stage_pi05,
                    'allocator_limit_gib': args.memory_limit_gib,
                    'peak_allocated_mib': torch.cuda.max_memory_allocated() / 1024**2,
                    'peak_reserved_mib': torch.cuda.max_memory_reserved() / 1024**2},
        'limitations': [('Single un-warmed call, not a steady-state mean.' if args.warmup_calls == 0
                         else 'One measured call after warmup, not a latency distribution.'),
                        *(['Existing evaluation processes share the GPU; compute contention is possible.']
                          if args.shared_gpu else [])],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
