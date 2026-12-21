# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import h5py
import numpy as np
import pandas as pd
import pytest

from healda.datasets.era5_hourly_h5 import SIDECAR, VALID_STEPS, Era5HourlyH5


def write_pack(root, channels, values):
    (root / "metadata").mkdir(parents=True)
    metadata = {
        "h5_path": "fields",
        "dhours": 6,
        "coords": {"lat": [10.0, 0.0], "lon": [0.0, 1.0, 2.0], "channel": channels},
    }
    (root / SIDECAR).write_text(json.dumps(metadata))
    with h5py.File(root / "2025.h5", "w") as f:
        f["fields"] = values


def test_a_channel_subset_reads_the_same_values_as_the_whole_pack(tmp_path):
    channels = ["u50", "v50", "t50", "z50"]
    rng = np.random.default_rng(0)
    values = rng.standard_normal((8, len(channels), 2, 3)).astype(np.float32)
    write_pack(tmp_path, channels, values)
    times = pd.DatetimeIndex(["2025-01-01T18", "2025-01-01T06", "2025-01-01T18"])
    steps = [3, 1, 3]

    whole = Era5HourlyH5(str(tmp_path), channels).read(times)
    np.testing.assert_array_equal(whole, values[steps])

    subset = Era5HourlyH5(str(tmp_path), ["z50", "u50"]).read(times)
    np.testing.assert_array_equal(subset, values[steps][:, [3, 0]])


def test_steps_past_the_valid_marker_come_from_the_next_pack(tmp_path):
    channels = ["t2m", "z500"]
    rng = np.random.default_rng(1)
    final = rng.standard_normal((8, 2, 2, 3)).astype(np.float32)
    final[4:] = np.nan
    preliminary = rng.standard_normal((8, 2, 2, 3)).astype(np.float32)
    write_pack(tmp_path / "final", channels, final)
    write_pack(tmp_path / "preliminary", channels, preliminary)
    (tmp_path / "final" / VALID_STEPS).write_text(json.dumps({"2025": 4}))
    roots = [str(tmp_path / "final"), str(tmp_path / "preliminary")]
    times = pd.date_range("2025-01-01", periods=8, freq="6h")

    reader = Era5HourlyH5(roots, channels)

    assert reader.steps_by_year[2025] == 8
    out = reader.read(times)
    np.testing.assert_array_equal(out[:4], final[:4])
    np.testing.assert_array_equal(out[4:], preliminary[4:])


def test_a_step_past_every_valid_marker_is_an_error_not_nan(tmp_path):
    write_pack(tmp_path, ["t2m"], np.zeros((8, 1, 2, 3), dtype=np.float32))
    (tmp_path / VALID_STEPS).write_text(json.dumps({"2025": 4}))

    reader = Era5HourlyH5(str(tmp_path), ["t2m"])

    assert reader.steps_by_year[2025] == 4
    with pytest.raises(ValueError, match="no pack holds"):
        reader.read(pd.DatetimeIndex(["2025-01-02T06"]))


def test_a_partial_year_file_keeps_the_dataset_to_its_time_range(tmp_path):
    from healda.datasets.da.hourly_latlon_dataset import _pack_times

    write_pack(tmp_path, ["t2m"], np.zeros((8, 1, 2, 3), dtype=np.float32))
    with h5py.File(tmp_path / "2025.h5", "r+") as f:
        f.attrs["valid_time_range"] = ["2025-01-01T12:00", "2025-01-02T06:00"]

    reader = Era5HourlyH5(str(tmp_path), ["t2m"])
    times = _pack_times(reader.steps_by_year, reader.step)
    first, last = reader.time_ranges[0]
    kept = times[(times >= first) & (times <= last)]
    assert list(kept) == list(
        pd.date_range("2025-01-01T12", "2025-01-02T06", freq="6h")
    )
