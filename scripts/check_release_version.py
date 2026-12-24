#!/usr/bin/env python3
"""Verify workspace crate versions match CHANGELOG.md and an optional vX.Y.Z tag."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]


def workspace_version(cargo_toml: str) -> str:
    in_pkg = False
    for line in cargo_toml.splitlines():
        s = line.strip()
        if s.startswith("["):
            in_pkg = s == "[workspace.package]"
            continue
        if in_pkg:
            m = re.match(r'^version\s*=\s*"([^"]+)"', s)
            if m:
                return m.group(1)
    raise ValueError("Missing [workspace.package] version in Cargo.toml")


def verify(cargo_toml: str, changelog: str, tag: str | None) -> str:
    ver = workspace_version(cargo_toml)
    if not re.match(r"^\d+\.\d+\.\d+$", ver):
        raise ValueError(f"Non-semver workspace version: {ver}")
    if f"## [{ver}]" not in changelog:
        raise ValueError(f"CHANGELOG.md missing section header '## [{ver}]'")
    if tag is not None and tag != f"v{ver}":
        raise ValueError(f"Tag {tag} does not match workspace version v{ver}")
    return ver


def self_test() -> None:
    toml = '[workspace.package]\nversion = "0.1.0"\n'
    cl = "# Changelog\n\n## [0.1.0] - 2026-12-24\n\n### Added\n- Initial.\n"
    assert verify(toml, cl, "v0.1.0") == "0.1.0"
    try:
        verify(toml, cl, "v0.2.0")
        raise AssertionError("expected tag mismatch")
    except ValueError:
        pass
    print("Release version check self-tests passed.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd")
    chk = sub.add_parser("check")
    chk.add_argument("--tag", default=None)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.cmd != "check":
        parser.print_help()
        raise SystemExit(2)
    try:
        ver = verify(
            (ROOT / "Cargo.toml").read_text(encoding="utf-8"),
            (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"),
            args.tag,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
    print(ver)


if __name__ == "__main__":
    main()
