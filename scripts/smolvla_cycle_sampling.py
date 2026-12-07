"""Recorded-cycle sampling with deterministic global draws and DDP sharding."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Sampler


class CycleWeightedSampler(Sampler):
    """Draw complete global batches; resume from the optimizer update counter."""
    def __init__(self, weights, global_batch, seed, start_step=0):
        self.weights = torch.as_tensor(weights, dtype=torch.float64, device='cpu')
        if (self.weights.ndim != 1 or not len(self.weights)
                or not torch.isfinite(self.weights).all() or (self.weights < 0).any()
                or not (self.weights > 0).any() or global_batch < 1 or start_step < 0):
            raise ValueError('Invalid cycle weights, global batch or resume step')
        self.draws_per_epoch = math.ceil(int((self.weights > 0).sum()) / global_batch) * global_batch
        self.epoch, self.offset = divmod(start_step * global_batch, self.draws_per_epoch)
        self.seed = int(seed)

    def __iter__(self):
        epoch, offset = self.epoch, self.offset
        self.epoch += 1
        self.offset = 0
        generator = torch.Generator().manual_seed(self.seed + epoch)
        indices = torch.multinomial(self.weights, self.draws_per_epoch,
                                    replacement=True, generator=generator)
        return iter(indices[offset:].tolist())

    def __len__(self):
        return self.draws_per_epoch


def checked_weights(dataset, specification, train_episodes):
    if (specification.get('kind') != 'recorded_cycle_weighted_v1'
            or specification.get('feature') != 'observation.scoop_index'
            or specification.get('early_weight') != 1.
            or specification.get('late_weight') != 2.
            or specification.get('recovery_multiplier') != 1.
            or specification.get('replacement') is not True):
        raise ValueError('This experiment requires cycle weights 1/2 and no extra recovery multiplier')
    arrays = {}
    for name, filename in [('weights', 'weights_file'), ('anchors', 'anchors_file')]:
        path = Path(specification[filename])
        if hashlib.sha256(path.read_bytes()).hexdigest() != specification[name + '_sha256']:
            raise ValueError('Frozen sampling array checksum changed')
        arrays[name] = np.load(path, allow_pickle=False)
    actual = np.asarray(dataset.hf_dataset['index'], dtype=np.int64)
    episodes = np.asarray(dataset.hf_dataset['episode_index'], dtype=np.int64)
    cycles = np.asarray(dataset.hf_dataset['observation.scoop_index'], dtype=np.int64).reshape(len(actual), -1)[:, 0]
    if (set(map(int, episodes)) != set(train_episodes)
            or arrays['anchors'].shape != actual.shape
            or not np.array_equal(arrays['anchors'], actual)
            or not np.isin(cycles, np.arange(10)).all()
            or not np.array_equal(arrays['weights'], np.where(cycles >= 5, 2., 1.))):
        raise ValueError('Sampling rows differ from the selected training decision anchors/cycles')
    return arrays['weights'].copy(), cycles


def install_loader(holder, cfg, accelerator, specification):
    """Modify only this training process; Accelerate shards the shared draw stream."""
    original = torch.utils.data.DataLoader

    class CycleWeightedDataLoader(original):
        def __init__(self, dataset, *args, **kwargs):
            if dataset is holder.get('dataset'):
                weights, cycles = checked_weights(dataset, specification, cfg.dataset.episodes)
                existing = kwargs.get('sampler')
                if existing is not None:
                    # Preserve any existing EpisodeAwareSampler tail exclusions.
                    eligible = np.zeros(len(weights), dtype=bool)
                    eligible[np.asarray(list(existing), dtype=np.int64)] = True
                    weights[~eligible] = 0
                step = 0
                if cfg.resume:
                    step = json.loads((cfg.checkpoint_path / 'training_state/training_step.json').read_text())['step']
                sampler = CycleWeightedSampler(weights, cfg.batch_size * accelerator.num_processes,
                                               cfg.seed, start_step=step)
                kwargs.update(sampler=sampler, shuffle=False)
                audit = dict(status='passed', frames=len(weights),
                    eligible_frames=int((weights > 0).sum()),
                    early_weight=1., late_weight=2., recovery_multiplier=1.,
                    expected_late_sampling_fraction=float(weights[cycles >= 5].sum() / weights.sum()),
                    seed=cfg.seed, resume_optimizer_step=step,
                    draws_per_virtual_epoch=sampler.draws_per_epoch,
                    global_effective_batch=cfg.batch_size * accelerator.num_processes,
                    rank=accelerator.process_index,
                    policy_inputs_changed=False, action_loss_weights_changed=False,
                    scope='training decision anchors only; Accelerate shards identical global index streams')
                from success_eval_runtime import atomic_json
                atomic_json(cfg.output_dir / f'sampling_audit_rank_{accelerator.process_index}.json', audit)
            super().__init__(dataset, *args, **kwargs)

    torch.utils.data.DataLoader = CycleWeightedDataLoader
