# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("release", REPO / "ci" / "release.py")
release = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(release)


def _citation_field(name: str) -> str | None:
    match = re.search(rf"^{name}: (.+)$", (REPO / "CITATION.cff").read_text(), re.M)
    return match.group(1).strip() if match else None


def test_citation_names_the_latest_release():
    changelog = (REPO / "CHANGELOG.md").read_text()
    match = re.search(r"^## \[(\d+\.\d+\.\d+)\] - (\S+)$", changelog, re.M)
    if match is None:
        assert _citation_field("version") is None
        return
    assert _citation_field("version") == match.group(1)
    assert _citation_field("date-released") == match.group(2)


def test_cut_changelog():
    text = (
        "# Changelog\n\n## [Unreleased]\n\n### Added\n\n- b\n\n### Changed\n\n"
        "### Fixed\n\n- c\n\n## [0.1.0] - 2026-01-01\n\n### Added\n\n- a\n"
    )
    cut, notes = release.cut_changelog(text, "0.2.0", "2026-02-01")
    assert notes == "### Added\n\n- b\n\n### Fixed\n\n- c\n"
    assert cut == (
        "# Changelog\n\n"
        + release.UNRELEASED
        + "## [0.2.0] - 2026-02-01\n\n"
        + notes
        + "\n## [0.1.0] - 2026-01-01\n\n### Added\n\n- a\n"
    )
    for version in ("0.1.0", "0.0.9", "v0.2.0", "0.2"):
        with pytest.raises(ValueError):
            release.cut_changelog(text, version, "2026-02-01")
    with pytest.raises(ValueError, match="no entries"):
        release.cut_changelog(cut, "0.3.0", "2026-03-01")


def test_set_citation():
    text = "title: HealDA\nlicense: Apache-2.0\n"
    once = release.set_citation(text, "0.1.0", "2026-01-01")
    assert (
        once
        == "title: HealDA\nversion: 0.1.0\ndate-released: 2026-01-01\nlicense: Apache-2.0\n"
    )
    assert release.set_citation(once, "0.2.0", "2026-02-01") == once.replace(
        "0.1.0", "0.2.0"
    ).replace("2026-01-01", "2026-02-01")


def test_changelog_lists_are_not_split():
    assert release.split_lists((REPO / "CHANGELOG.md").read_text()) == []
    text = "## [Unreleased]\n\n### Added\n\n- a\n\n- b\n\n### Fixed\n\n- c\n"
    assert release.split_lists(text) == ["### Added: a blank line splits its list"]
    with pytest.raises(ValueError, match="splits"):
        release.cut_changelog(text, "0.2.0", "2026-02-01")
