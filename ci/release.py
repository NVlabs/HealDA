# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cut a release in CHANGELOG.md and CITATION.cff; run by .github/workflows/release.yml.

``## [Unreleased]`` becomes ``## [X.Y.Z] - YYYY-MM-DD`` without its empty sections, a new
empty ``## [Unreleased]`` goes above it, and CITATION.cff gets the version and date. The
package version needs no edit: it comes from the tag.

Usage:
    python3 ci/release.py X.Y.Z --notes notes.md   # edits both files, writes the notes
"""

import argparse
import datetime
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SECTIONS = ("Added", "Changed", "Deprecated", "Removed", "Fixed")
UNRELEASED = "## [Unreleased]\n\n" + "".join(f"### {name}\n\n" for name in SECTIONS)


def _key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def split_lists(text: str) -> list[str]:
    """The ``### `` sections of ``text`` whose list a blank line splits in two."""
    found = []
    for section in re.split(r"^(?=### )", text, flags=re.M)[1:]:
        heading, _, entries = section.partition("\n")
        if "\n\n- " in entries.strip():
            found.append(f"{heading}: a blank line splits its list")
    return found


def cut_changelog(text: str, version: str, date: str) -> tuple[str, str]:
    """Return the changelog with ``version`` released on ``date``, and its notes."""
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError(f"version {version!r} is not X.Y.Z")
    released = re.findall(r"^## \[(\d+\.\d+\.\d+)\]", text, re.M)
    if released and _key(version) <= max(map(_key, released)):
        raise ValueError(
            f"{version} is not above the latest release {max(released, key=_key)}"
        )
    match = re.search(r"^## \[Unreleased\]\n(.*?)(?=^## \[|\Z)", text, re.M | re.S)
    if match is None:
        raise ValueError("CHANGELOG.md has no ## [Unreleased] section")
    body = match.group(1)
    head, *sections = re.split(r"^(?=### )", body, flags=re.M)
    kept = [s.strip() for s in sections if s.strip().count("\n")]
    if not kept:
        raise ValueError("## [Unreleased] has no entries")
    if problems := split_lists(body):
        raise ValueError("; ".join(problems))
    notes = "\n\n".join(([head.strip()] if head.strip() else []) + kept) + "\n"
    rest = text[match.end() :]
    section = f"{UNRELEASED}## [{version}] - {date}\n\n{notes}" + ("\n" if rest else "")
    return text[: match.start()] + section + rest, notes


def set_citation(text: str, version: str, date: str) -> str:
    """Return CITATION.cff naming ``version``, released on ``date``."""
    for field, value in (("version", version), ("date-released", date)):
        line = f"{field}: {value}"
        if re.search(rf"^{field}: ", text, re.M):
            text = re.sub(rf"^{field}: .*$", line, text, count=1, flags=re.M)
        else:
            text = re.sub(r"^(license: .*)$", rf"{line}\n\1", text, count=1, flags=re.M)
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("version", help="X.Y.Z, no leading v")
    parser.add_argument(
        "--notes", type=Path, required=True, help="where to write the notes"
    )
    parser.add_argument("--date", default=datetime.date.today().isoformat())
    args = parser.parse_args()
    changelog, citation = REPO / "CHANGELOG.md", REPO / "CITATION.cff"
    text, notes = cut_changelog(changelog.read_text(), args.version, args.date)
    changelog.write_text(text)
    citation.write_text(set_citation(citation.read_text(), args.version, args.date))
    args.notes.write_text(notes)


if __name__ == "__main__":
    main()
