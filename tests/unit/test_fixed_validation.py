# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import dataclasses
from collections import Counter
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

import healda.cli.train as train
from healda.datasets.samplers import fixed_validation_indices


class Windows:
    transform = SimpleNamespace(compile_pixel_ops=lambda device: None)

    def __init__(self, year=2022, frames=12):
        self.times = pd.date_range(f"{year}-01-01", f"{year}-12-31 18:00", freq="6h")
        self.frames = frames

    def __len__(self):
        return len(self.times) - self.frames + 1

    def __getitem__(self, index):
        return self.times[index + 7]


@pytest.mark.parametrize("frames, ranks", [(8, 4), (12, 3)])
def test_fixed_validation_repeats_across_ticks_ranks_and_restarts(
    monkeypatch, frames, ranks
):
    monkeypatch.setattr(train, "collate", lambda batch: batch[0])
    dataset = Windows(frames=frames)
    expected = Counter(
        {(month, hour): 2 for month in range(1, 13) for hour in (0, 6, 12, 18)}
    )
    loop = dataclasses.replace(
        train.LOOPS["v2-nnja-latlon-dense"],
        time_length=frames,
        time_parallel=frames,
        batch_size=ranks,
        batch_gpu=1,
        valid_min_samples=expected.total(),
        fixed_validation_frame=8,
        prefetch_to_gpu=False,
        dataloader_num_workers=0,
    )
    inits = []
    for rank in range(ranks):
        for t in range(frames):
            loop._device_mesh = SimpleNamespace(
                get_local_rank=(rank, t, 0).__getitem__, shape=(ranks, frames, 1)
            )
            loader = loop._get_loader(dataset, batch_size=1, train=False)
            if t == 0:
                reference = list(loader)
                assert len(reference) == expected.total() // ranks
                inits.extend(reference)
            assert list(loader) == reference
            loop.seed += 1
            assert list(loop._get_loader(dataset, 1, train=False)) == reference

    assert Counter((d.month, d.hour) for d in inits) == expected
    ordered = sorted(inits)
    gaps = [b - a for a, b in zip(ordered, ordered[1:])]
    assert max(gaps) - min(gaps) <= pd.Timedelta(days=1)


def test_fixed_validation_rejects_gaps():
    dataset = Windows()
    with pytest.raises(ValueError, match="complete six-hourly year"):
        fixed_validation_indices(dataset.times.delete(60), 8, 16, 4, len(dataset))


@pytest.mark.parametrize("year", [2022, 2024])
@pytest.mark.parametrize("count", [16, 32, 128, 256, 512])
def test_requested_calendar_balances_months_and_cycles(year, count):
    dataset = Windows(year)
    indices = fixed_validation_indices(dataset.times, 8, count, 4, len(dataset))
    assert len(indices) == count
    assert indices == sorted(set(indices))
    assert indices == fixed_validation_indices(
        dataset.times, 8, count, 4, len(Windows(year, frames=8))
    )
    dates = [dataset[i] for i in indices]
    monthly = Counter(d.month for d in dates)
    assert len(monthly) == 12
    assert max(monthly.values()) - min(monthly.values()) <= 1
    assert Counter(d.hour for d in dates) == {
        hour: count // 4 for hour in range(0, 24, 6)
    }


def test_fixed_validation_rounds_before_sharding(monkeypatch):
    monkeypatch.setattr(train, "collate", lambda batch: {"dates": batch})
    loop = train.TrainingLoop(
        time_length=12,
        fixed_validation_frame=8,
        valid_min_samples=17,
        batch_size=32,
        dataloader_num_workers=0,
        prefetch_to_gpu=False,
        bf16=False,
    )
    dates = []
    loop.test_step = lambda **batch: dates.extend(batch["dates"])
    for rank in range(2):
        loop._device_mesh = SimpleNamespace(
            get_local_rank=(rank, 0, 0).__getitem__, shape=(2, 1, 1)
        )
        loop.valid_loader = loop._get_loader(Windows(), batch_size=4, train=False)
        loop.validate(torch.nn.Identity())
    assert len(dates) == len(set(dates)) == 16
    assert {d.quarter for d in dates} == {1, 2, 3, 4}


@pytest.mark.parametrize(
    "frames,anchor,tag,owner,value",
    [
        (8, 8, "test", 3, 8),
        (12, 8, "test", 2, 8),
        (12, None, "test", 3, 12),
        (12, 8, "train", 3, 12),
    ],
)
def test_metrics_score_frame_on_owning_rank(
    monkeypatch, frames, anchor, tag, owner, value
):
    loop = train.TrainingLoop(
        time_length=frames, time_parallel=4, fixed_validation_frame=anchor
    )
    loop.batch_info = SimpleNamespace(channels=["x"])
    loop.target_channel_stats = loop.residual_channel_stats = None
    loop.background_channel_stats = SimpleNamespace(denormalize=lambda x: x)
    loop._skill_channel_indices = [(0, 0, "x")]
    loop.channel_mask = loop.loss_weights = loop.ddp = None
    loop.log_metric = lambda *args, **kwargs: None
    step = loop.train_step if tag == "train" else loop.test_step
    metrics = {}

    def record(keys, values, disable, **kwargs):
        assert disable == (loop.time_rank != owner)
        if not disable:
            metrics[keys[0]] = values.item()

    loop.log_multiple_metrics = record
    for rank in range(4):
        loop._device_mesh = SimpleNamespace(
            get_local_rank=(0, rank, 0).__getitem__, shape=(1, 4, 1)
        )
        x = torch.arange(1, frames + 1, dtype=torch.float32).view(4, 1, 1, -1, 1)[rank]
        out = SimpleNamespace(
            physical_prediction=x, physical_target=x * 0, huber_loss=x, mse=x**2, loss=0
        )
        monkeypatch.setattr(train.training_step, "run_model_step", lambda **kwargs: out)
        step(
            target=x,
            background=x + 4,
            condition=None,
            day_of_year=None,
            second_of_day=None,
            timestamp=None,
        )
    assert metrics == pytest.approx(
        {
            f"rmse/x/{tag}": value,
            f"bias/x/{tag}": value,
            f"huber/x/{tag}": value,
            f"skill/x/{tag}": 1 - value / (value + 4),
        }
    )
