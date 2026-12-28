# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import threading

import pytest
import torch

from healda.datasets.prefetch_map import prefetch_map


def test_prefetch_map_basic_functionality():
    """Test basic async dataloader functionality with simple data."""
    # Create simple test data using range
    data = list(range(10))  # [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

    # Simple transform that doubles the data
    def transform(x):
        return 2 * x

    # Create async loader
    async_loader = prefetch_map(data, transform)
    assert list(async_loader) == list(range(0, 20, 2))


def test_prefetch_map_error_handling():
    """Test error handling when transform raises an exception."""
    data = ["bad"]
    loader = prefetch_map(data, int)
    with pytest.raises(ValueError, match="invalid literal"):
        list(loader)
    assert loader.dataloader_iter is None
    data[0] = "1"
    assert list(loader) == [1]


def test_close_prefetch_with_full_queue():
    ahead = threading.Event()

    def transform(value):
        if value == 2:
            ahead.set()
        return value

    loader = prefetch_map(range(4), transform, queue_size=1)
    assert next(iter(loader)) == 0
    assert ahead.wait(timeout=5)
    # The second batch fills the queue while the producer tries to publish the third.
    closer = threading.Thread(target=loader.close, daemon=True)
    closer.start()
    closer.join(timeout=5)
    assert not closer.is_alive()
    assert not loader.thread.is_alive()
    loader.close()
    assert list(loader) == list(range(4))


def test_prefetch_map_uses_stream_dependency_without_host_sync():
    data = [torch.ones(4, device="cuda")]
    loader = prefetch_map(data, lambda value: value * 3)

    torch.cuda.set_sync_debug_mode("error")
    try:
        output = next(iter(loader))
        consumed = output + 1
    finally:
        torch.cuda.set_sync_debug_mode("default")
        loader.close()

    torch.testing.assert_close(consumed.cpu(), torch.full((4,), 4.0))
