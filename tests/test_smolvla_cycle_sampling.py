"""Weighted anchor sampling, deterministic resume and real Accelerate sharding."""
import itertools
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from torch.utils.data import BatchSampler
from accelerate.data_loader import BatchSamplerShard

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from smolvla_cycle_sampling import CycleWeightedSampler


class CycleSamplingTests(unittest.TestCase):
    def test_late_cycles_have_twice_the_sampling_probability(self):
        weights = [1.] * 30000 + [2.] * 30000
        sampler = CycleWeightedSampler(weights, 32, 1000)
        draws = np.asarray(list(sampler))
        self.assertLess(abs(float((draws >= 30000).mean()) - 2 / 3), .01)
        self.assertEqual(len(draws) % 32, 0)

    def test_resume_reproduces_the_global_stream_across_epochs(self):
        weights = [1., 2.] * 50
        original = CycleWeightedSampler(weights, 32, 17)
        sequence = list(itertools.chain.from_iterable(list(original) for _ in range(5)))
        resumed = CycleWeightedSampler(weights, 32, 17, start_step=6)
        continuation = list(itertools.chain.from_iterable(list(resumed) for _ in range(3)))
        self.assertEqual(continuation, sequence[6 * 32:6 * 32 + len(continuation)])

    def test_two_ranks_partition_the_same_global_draws(self):
        weights = [1.] * 48 + [2.] * 48
        serial = list(CycleWeightedSampler(weights, 32, 19))
        ranks = []
        for rank in range(2):
            batch = BatchSampler(CycleWeightedSampler(weights, 32, 19), 16, drop_last=False)
            ranks.append(list(BatchSamplerShard(batch, num_processes=2,
                                               process_index=rank, split_batches=False)))
        actual = list(itertools.chain.from_iterable(
            item for pair in zip(*ranks) for item in pair))
        self.assertEqual(actual, serial)

    def test_excluded_tail_frames_remain_unsampled(self):
        weights = [1., 1., 2., 2., 0., 0.]
        sampler = CycleWeightedSampler(weights, 4, 9)
        draws = list(itertools.chain.from_iterable(list(sampler) for _ in range(100)))
        self.assertTrue(all(index < 4 for index in draws))


if __name__ == '__main__':
    unittest.main()
