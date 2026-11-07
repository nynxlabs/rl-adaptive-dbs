# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Fetch Fleming, Dunn & Lowery (2020)'s model code from the authors' official GPL-3.0 repository.

The code is never committed to rl-adaptive-dbs. This script clones it at install time, pinned to
one commit, into ``extras/fleming2020/.upstream/`` (gitignored), checks the commit and the
LICENSE, and applies our patches from ``patches/`` (none at the moment).

    python extras/fleming2020/fetch.py           # fetch (no-op when already at the pin)
    python extras/fleming2020/fetch.py --check   # exit 1 unless .upstream/ is at the pin
    python extras/fleming2020/fetch.py --force   # wipe .upstream/ and fetch again

Stdlib only, so it runs under any Python 3.8+ before the extra's environment exists.
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

URL = "https://github.com/John-E-Fleming/Parkinsons_Cortical_Basal_Ganglia_Network_Model"
COMMIT = "ab1d9da88ce88516f57148e9957ff7a6ceb09801"  # main, 2024-07-09 "Update readme.md"
# sha256 of upstream's LICENSE at COMMIT: byte-identical to https://www.gnu.org/licenses/gpl-3.0.txt
LICENSE_SHA256 = "3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986"

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE / ".upstream"
PATCHES = HERE / "patches"


def _git(*args: str, cwd: Path = UPSTREAM) -> str:
    out = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return out.stdout.strip()


def head(path: Path = UPSTREAM) -> str | None:
    """The commit checked out in ``path``, or None if it's not a git checkout."""
    if not (path / ".git").exists():
        return None
    try:
        return _git("rev-parse", "HEAD", cwd=path)
    except subprocess.CalledProcessError:
        return None


def license_ok(path: Path = UPSTREAM) -> bool:
    lic = path / "LICENSE"
    return lic.exists() and hashlib.sha256(lic.read_bytes()).hexdigest() == LICENSE_SHA256


def is_fetched(path: Path = UPSTREAM) -> bool:
    return head(path) == COMMIT and license_ok(path)


def patches() -> list[Path]:
    return sorted(PATCHES.glob("*.patch")) if PATCHES.exists() else []


def fetch(force: bool = False) -> Path:
    if force and UPSTREAM.exists():
        shutil.rmtree(UPSTREAM)
    if is_fetched():
        return UPSTREAM
    if UPSTREAM.exists():
        sys.exit(f"{UPSTREAM} exists but is not at {COMMIT[:12]}; rerun with --force")
    UPSTREAM.mkdir(parents=True)
    _git("init", "-q")
    _git("remote", "add", "origin", URL)
    _git("fetch", "-q", "--depth", "1", "origin", COMMIT)
    _git("checkout", "-q", "--detach", "FETCH_HEAD")
    if head() != COMMIT:
        sys.exit(f"fetched {head()} but the pin is {COMMIT}")
    if not license_ok():
        sys.exit("upstream LICENSE is not the GPL-3.0 text we pinned; stopping")
    for p in patches():
        _git("apply", "--whitespace=nowarn", str(p))
        print(f"applied {p.name}")
    return UPSTREAM


def main(argv: list[str]) -> int:
    if "--check" in argv:
        ok = is_fetched()
        print(f"{'ok' if ok else 'missing'}  {UPSTREAM} @ {COMMIT[:12]}")
        return 0 if ok else 1
    path = fetch(force="--force" in argv)
    print(f"ok  {path} @ {COMMIT[:12]} (GPL-3.0)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
