# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import math
import random

import numpy as np
import pandas as pd
import torch
import torch.utils.data

import healda.utils.distributed as dist


def fixed_validation_indices(
    times: pd.DatetimeIndex,
    init_frame: int,
    samples: int,
    batch_size: int,
    num_windows: int,
) -> list[int]:
    """Spread complete validation batches across months and six-hourly UTC cycles."""
    year = times[0].year
    grid = pd.date_range(f"{year}-01-01", f"{year}-12-31 18:00", freq="6h")
    if not times.equals(grid):
        raise ValueError("Fixed validation requires a complete six-hourly year")

    count = max(1, samples // batch_size) * batch_size
    offset = init_frame - 1
    if count > num_windows:
        raise ValueError(
            f"Requested {count} validation inits from {num_windows} windows"
        )

    # Symmetric margins keep the targets independent of the forecast tail.
    starts = times.month.searchsorted(range(1, 14)) - offset
    starts[0] = 0
    starts[-1] -= offset
    slots = np.arange(count)
    boundaries = np.rint(np.linspace(0, count, 13)).astype(int)
    quotas = np.diff(boundaries)
    months = np.repeat(np.arange(12), quotas)
    fraction = (slots - boundaries[months] + 0.5) / quotas[months]

    # Skip only whole days to rotate UTC cycles without repeating any window.
    slack = (starts - boundaries) / 4
    days = np.rint(slack[months] + fraction * np.diff(slack)[months])
    days = days.clip(np.ceil(slack[:-1])[months], np.floor(slack[1:])[months]).astype(
        int
    )
    days = np.maximum.accumulate(days.clip(0, (num_windows - count) // 4))
    return (slots + 4 * days).tolist()


def subsample(dataset, min_samples):
    """Subsample datset using quasi-random fibbonacci sampler. Ideal when ``len(dataset)`` >> ``min_samples``.
    Otherwise may get duplicates.
    """
    samples = min_samples % dist.get_world_size() + min_samples
    golden_ratio = 1.618033988749
    n = len(dataset)
    sampler = [int((i * n * golden_ratio) % n) for i in range(samples)]
    sampler = sorted(sampler)
    return sampler


def sample(dataset, samples):
    """Sample ``samples`` number of indices from ``dataset`` using quasi-random fibbonacci sampler.
    with guaranteed unique indices. Robust even when ``samples`` is close to ``len(dataset)``."""
    n = len(dataset)

    if samples > n:
        raise ValueError(f"Cannot sample {samples} items from dataset of length {n}")

    if samples == n:
        return list(range(n))

    golden_ratio = 1.618033988749
    seen = set()
    indices = []
    i = 0
    while len(indices) < samples:
        idx = int((i * n * golden_ratio) % n)
        if idx not in seen:
            seen.add(idx)
            indices.append(idx)
        i += 1

    return sorted(indices)


def distributed_split(tasks, drop_last=True, group=None):
    n = len(tasks)

    rank = torch.distributed.get_rank(group=group)
    world_size = torch.distributed.get_world_size(group=group)

    chunk = math.ceil(len(tasks) / world_size)
    start = rank * chunk
    stop = n if drop_last and (rank == world_size - 1) else start + chunk
    return [t for i, t in enumerate(tasks) if start <= i < stop]


class InfiniteSequentialSampler(torch.utils.data.Sampler):
    """An infinite sampler that iterates sequentially through a dataset
    reshuffling every ``shuffle_every`` iterations
    """

    def __init__(
        self,
        dataset: torch.utils.data.Dataset,
        shuffle: bool = True,
        shuffle_every: int = 48,
    ):
        self.shuffle = shuffle
        self.shuffle_every = shuffle_every
        self.n = len(dataset)
        self.rank = dist.get_rank()
        self.replicas = dist.get_world_size()

    def __iter__(self):
        i = random.randint(0, self.n - 1)
        k = 0
        while True:
            if (self.shuffle_every > 0) and (k % self.shuffle_every == 0):
                i = random.randint(0, self.n - 1)

            yield i

            i = (i + 1) % self.n
            k += 1


class InfiniteChunkedIterable(torch.utils.data.IterableDataset):
    """
    Infinitely yields batches of contiguous samples from the dataset, reshuffling every
    ``chunk_size // batch_size`` batches. As each worker runs __iter__ in its own process,
    workers are assigned independent chunks. Data is yielded from workers round-robin, so
    chunks will be interleaved across iterations.
    """

    def __init__(
        self,
        base_dataset: torch.utils.data.Dataset,
        chunk_size: int = 48,
        batch_size: int = 4,
    ):
        """
        Args:
            base_dataset: A map-style dataset (e.g. HealpixDatasetV5).
            chunk_size: Number of consecutive samples in each chunk.
            batch_size: Size of the mini-batches yielded to the main loop.
        """
        super().__init__()
        self.dataset = base_dataset
        self.n = len(base_dataset)
        self.chunk_size = chunk_size
        self.batch_size = batch_size

    def __iter__(self):
        while True:
            start_idx = random.randint(0, self.n - 1)
            indices = [(start_idx + j) % self.n for j in range(self.chunk_size)]

            for i in range(0, len(indices), self.batch_size):
                batch = [self.dataset[idx] for idx in indices[i : i + self.batch_size]]
                yield torch.utils.data.default_collate(batch)  # batch the list of dicts


class ChunkedDistributedSampler(torch.utils.data.Sampler):
    """A chunked random sampler. This allows accessing the dataset sequentially
    within chunks, for better performance w/ chunked datasets that have caching
    implemented.
    """

    def __init__(
        self,
        dataset: torch.utils.data.Dataset,
        chunk_size: int = 1,
        rank=0,
        num_replicas=1,
        shuffle=False,
        shuffle_within_chunk=False,
        drop_last=True,
        seed=42,
        sampler_fn=None,
    ):
        """
        Args:
            base_dataset: A map-style dataset (e.g. HealpixDatasetV5).
            chunk_size: Number of consecutive samples in each chunk.
            batch_size: Size of the mini-batches yielded to the main loop.
            shuffle: Whether to shuffle order of chunks.
            shuffle_within_chunk: Whether to shuffle indices within each chunk.
            seed: random seed for the sampler, will be broadcasted from rank 0 to all other ranks
        """
        super().__init__()
        self.n = len(dataset)
        nchunks = self.n // chunk_size
        chunks = list(range(nchunks))

        if torch.distributed.is_initialized():
            seed = torch.tensor(seed).cuda()
            torch.distributed.broadcast(seed, src=0)
            seed = seed.item()

        self._chunk_sampler = (
            sampler_fn(chunks)
            if sampler_fn is not None
            else torch.utils.data.DistributedSampler(
                chunks,
                num_replicas=num_replicas,
                rank=rank,
                shuffle=shuffle,
                seed=seed,
                drop_last=drop_last,
            )
        )
        self.chunk_size = chunk_size
        self.shuffle_within_chunk = shuffle_within_chunk
        self.seed = seed
        self.rank = rank
        self.epoch = 0
        self.index_within_chunk = 0
        self._chunk_iter = iter(self._chunk_sampler)
        self._current_chunk_indices = None

        if self.shuffle_within_chunk:
            self.rng = random.Random(seed + rank)

    def set_epoch(self, epoch):
        try:
            self._chunk_sampler.set_epoch(epoch)
        except AttributeError:
            pass
        self.epoch = epoch

    def __len__(self):
        return self.n

    def __iter__(self):
        return self

    def __next__(self):
        if self.index_within_chunk == 0:
            try:
                self.active_chunk = next(self._chunk_iter)
            except StopIteration:
                self.set_epoch(self.epoch + 1)  # reset sampler's rng
                self._chunk_iter = iter(self._chunk_sampler)
                raise StopIteration()

            chunk_start = self.active_chunk * self.chunk_size
            self._current_chunk_indices = list(
                range(chunk_start, chunk_start + self.chunk_size)
            )

            if self.shuffle_within_chunk:
                self.rng.shuffle(self._current_chunk_indices)

        i = self._current_chunk_indices[self.index_within_chunk]
        self.index_within_chunk = (self.index_within_chunk + 1) % self.chunk_size
        return i


class RestartableDistributedSampler(torch.utils.data.Sampler):
    """With legacy_rank_shuffle=True, each rank shuffles independently before
    slicing, so indices can repeat within an epoch. With legacy_rank_shuffle=False,
    ranks take disjoint slices of the same permutation, avoiding repeats.
    """

    def __init__(
        self,
        dataset: torch.utils.data.Dataset,
        rank=0,
        num_replicas=1,
        shuffle=True,
        seed=42,
        legacy_rank_shuffle: bool = True,
    ):
        super().__init__()
        self.iteration = 0
        self.epoch = 0
        self.len = len(dataset)
        self.seed = seed
        self.legacy_rank_shuffle = legacy_rank_shuffle
        self.permutation = None
        self.rank = rank
        self.num_replicas = num_replicas

    def __len__(self):
        return self.len // self.num_replicas

    def set_epoch(self, epoch):
        self.epoch = epoch
        self.iteration = 0
        seed = self.seed + epoch
        if self.legacy_rank_shuffle:
            seed += self.rank
        rng = torch.Generator().manual_seed(seed)
        permutation = torch.randperm(self.len, generator=rng)

        rem = self.len % self.num_replicas
        if rem > 0:
            permutation = permutation[:-rem]
        self.permutation = permutation[self.rank :: self.num_replicas]

    def restart(self, epoch, iteration):
        """Resume at the number of samples already consumed by this rank."""
        self.set_epoch(epoch)
        self.iteration = iteration

    def __iter__(self):
        return self

    def __next__(self):
        if self.iteration >= len(self):
            self.set_epoch(self.epoch + 1)
            raise StopIteration()

        idx = self.permutation[self.iteration]
        self.iteration += 1
        return idx
