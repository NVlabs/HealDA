# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import multiprocessing as mp

import pytest
import torch

from healda.datasets.base import BatchInfo, TimeUnit
from healda.datasets.prefetch_map import prefetch_map
from healda.datasets.samplers import RestartableDistributedSampler
from healda.training import loop


class MockLoop(loop.TrainingLoopBase):
    def get_data_loaders(self, batch_gpu: int):
        class MockDataset:
            def __init__(self):
                self.batch_info = BatchInfo(
                    channels=["channel_0", "channel_1"],
                    time_step=1,
                    time_unit=TimeUnit.HOUR,
                    scales=[1.0, 1.0],
                    center=[0.0, 0.0],
                )

        dataset = MockDataset()
        return dataset, None, None

    def get_network(self) -> torch.nn.Module:
        return torch.nn.Linear(10, 10)

    def get_optimizer(self, parameters):
        return torch.optim.Adam(parameters)

    def get_loss_fn(self):
        return torch.nn.MSELoss()


def test_loop_save_load(tmp_path):
    rundir = tmp_path
    loop = MockLoop(rundir.as_posix(), batch_gpu=1)
    loop.setup()
    loop.save_training_state(0)

    loop = MockLoop.loads((rundir / "loop.json").read_text())
    loop.setup()
    loop.resume_from_rundir(rundir)


@pytest.mark.parametrize("steps", [1, 2])
def test_resume_after_gradient_accumulation(tmp_path, steps):
    # The second six-sample step spans two eight-sample epochs.
    data = [{"x": torch.full((10,), float(i))} for i in range(8)]

    def batches(run):
        sampler = RestartableDistributedSampler(data)
        sampler.restart(run.epoch_idx, run.samples_processed_this_epoch_per_rank)
        run.train_loader = torch.utils.data.DataLoader(
            data, batch_size=run.batch_gpu, sampler=sampler, drop_last=True
        )
        return run._batch_iterator()

    run = MockLoop(str(tmp_path), batch_size=6, batch_gpu=2)
    run.setup()
    run.train_step = lambda x: run.net(x).sum()
    stream = batches(run)
    for _ in range(steps):
        run.backward_batch(stream)
        run.cur_nimg += run.batch_size
        run.step_optimizer(run.cur_nimg)
    run.save_training_state(run.cur_nimg)

    resumed = MockLoop.loads(run.dumps())
    resumed.setup()
    resumed.resume_from_rundir()
    assert torch.equal(next(batches(resumed))["x"], next(stream)["x"])


class StepLoop(MockLoop):
    def _batch_iterator(self):
        while True:
            yield None

    def backward_batch(self, dataset_iterator):
        next(dataset_iterator)

    def step_optimizer(self, cur_nimg):
        pass

    def validate(self, net):
        pass

    def log_tick(self, *args):
        pass

    def flush_training_stats(self):
        pass


@pytest.mark.parametrize("single_batch", [False, True])
def test_training_closes_prefetch_loaders(tmp_path, monkeypatch, single_batch):
    monkeypatch.setattr(loop.signals, "install", lambda: None)
    trainer = StepLoop(
        str(tmp_path), batch_gpu=1, stop_nimg=0, test_with_single_batch=single_batch
    )
    loaders = [prefetch_map(range(10), int, queue_size=1) for _ in range(2)]
    dataset, _, _ = trainer.get_data_loaders(1)
    trainer.get_data_loaders = lambda batch_gpu: (dataset, *loaders)
    trainer.setup()
    assert next(iter(trainer.train_loader)) == next(iter(trainer.valid_loader)) == 0
    trainer.train()
    assert trainer.train_loader is trainer.valid_loader is None
    assert all(not loader.thread.is_alive() for loader in loaders)


def _stop_with_persistent_worker(run_dir):
    trainer = StepLoop(run_dir, batch_gpu=1, stop_nimg=0)
    trainer.setup()
    trainer.train_loader = prefetch_map(
        torch.utils.data.DataLoader(
            range(10),
            num_workers=1,
            persistent_workers=True,
            multiprocessing_context="spawn",
            worker_init_fn=loop.signals.ignore_in_worker,
        ),
        int,
        queue_size=1,
    )
    assert next(iter(trainer.train_loader)) == 0
    assert mp.active_children()
    trainer.train()
    assert not mp.active_children()


def test_training_exits_with_persistent_worker(tmp_path):
    # The original hang occurred during interpreter shutdown, after train() returned.
    process = mp.get_context("spawn").Process(
        target=_stop_with_persistent_worker, args=(str(tmp_path),)
    )
    process.start()
    process.join(timeout=60)
    if process.is_alive():
        process.kill()
        process.join()
        pytest.fail("Training process hung during shutdown")
    assert process.exitcode == 0


def test_coordinated_stop_saves_without_joining_loaders(tmp_path, monkeypatch):
    trainer = StepLoop(str(tmp_path), batch_gpu=1, batch_size=1, steps_per_tick=1)
    trainer.setup()
    monkeypatch.setattr(loop.signals, "install", lambda: None)
    monkeypatch.setattr(loop, "STOP_CHECK_STEPS", 1)
    monkeypatch.setattr(loop.dist, "should_stop", lambda: True)
    monkeypatch.setattr(trainer, "_close_loaders", lambda: pytest.fail("loader join"))
    monkeypatch.setattr(loop.os, "_exit", loop.sys.exit)
    with pytest.raises(SystemExit) as exit_info:
        trainer.train()
    assert exit_info.value.code == 0
    assert (tmp_path / "training-state-000000001.checkpoint").exists()


def test_loop_stops_at_stop_nimg(tmp_path):
    loop = StepLoop(
        tmp_path.as_posix(),
        batch_gpu=1,
        batch_size=1,
        total_ticks=10,
        steps_per_tick=5,
        state_dump_ticks=None,
        save_final_state=False,
        stop_nimg=7,
    )
    loop.setup()
    loop._train()
    assert loop.cur_nimg == 7
    assert (tmp_path / "training-state-000000007.checkpoint").exists()

    # A launch that resumes at stop_nimg exits without training.
    loop._train()
    assert loop.cur_nimg == 7


def test_setup_for_inference_builds_no_optimizer(tmp_path):
    class NoOptimizer(MockLoop):
        def get_optimizer(self, parameters):
            raise AssertionError("an inference setup built an optimizer")

    loop = NoOptimizer(tmp_path.as_posix(), batch_gpu=1)
    loop.setup(train=False)
    assert loop.optimizer is None
