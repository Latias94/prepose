#!/usr/bin/env python3
"""Validate release manifests, licenses, changelog section, and optional vX.Y.Z tag."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PUBLISH = ("prepose", "prepose-cook")
STANDALONE_PUBLISH = ("prepose-baozi",)
ALL_PUBLISH = PUBLISH + STANDALONE_PUBLISH
LICENSES = ("LICENSE-MIT", "LICENSE-APACHE")
VERSION = re.compile(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}")


def workspace_versions(text: str) -> tuple[str, dict[str, str]]:
    if sys.version_info >= (3, 11):
        import tomllib

        workspace = tomllib.loads(text)["workspace"]
        deps = workspace["dependencies"]
        pins = {name: deps[name]["version"] for name in PUBLISH}
        return workspace["package"]["version"], pins

    def assignment(section: str, key: str) -> str:
        header = re.search(rf"(?m)^\s*\[{re.escape(section)}\]\s*(?:#.*)?$", text)
        if header:
            body = re.split(r"(?m)^\s*\[", text[header.end():], maxsplit=1)[0]
            match = re.search(rf"(?m)^\s*{re.escape(key)}\s*=\s*(.+)$", body)
            if match:
                return match[1].split("#", 1)[0].strip()
        raise ValueError(f"Missing [{section}] {key}")

    version = assignment("workspace.package", "version").strip("\"'")
    pins: dict[str, str] = {}
    for name in PUBLISH:
        spec = assignment("workspace.dependencies", name)
        pin = re.search(r'''(?:\{|,)\s*version\s*=\s*["']([^"']+)["']''', spec)
        if not pin:
            raise ValueError(f"Expected an inline {name} version in [workspace.dependencies]")
        pins[name] = pin[1]
    return version, pins


def extract_changelog_section(changelog: str, version: str) -> str:
    """Mirror release-crates.yml awk extraction: require unique non-empty level-2 section."""
    target = f"[{version}]"
    matches: list[list[str]] = []
    current: list[str] | None = None
    for line in changelog.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] == "##":
            if current is not None:
                matches.append(current)
                current = None
            if parts[1] == target:
                current = []
            continue
        if current is not None:
            current.append(line)
    if current is not None:
        matches.append(current)
    if len(matches) != 1:
        raise ValueError(
            f"CHANGELOG.md must contain exactly one level-2 heading '## {target}', found {len(matches)}"
        )
    body = "\n".join(matches[0]).strip()
    if not body:
        raise ValueError(f"CHANGELOG.md section '## {target}' is empty")
    return body


def validate(text: str, changelog: str, packages: list[dict], tag: str | None) -> str:
    version, pins = workspace_versions(text)
    if not VERSION.fullmatch(version):
        raise ValueError(f"Expected workspace version X.Y.Z, got {version!r}")
    for name, pin in pins.items():
        if pin != version:
            raise ValueError(f"Workspace {name} pin {pin!r} must match {version}")
    extract_changelog_section(changelog, version)
    if tag is not None and tag != f"v{version}":
        raise ValueError(f"Expected tag v{version}, got {tag!r}")

    public = {p["name"]: p for p in packages if p["publish"] != []}
    expected_publish = ALL_PUBLISH if any(name in public for name in STANDALONE_PUBLISH) else PUBLISH
    if set(public) != set(expected_publish):
        raise ValueError(f"Publishable crates {sorted(public)} differ from release plan {expected_publish}")
    for index, name in enumerate(expected_publish):
        package = public[name]
        if package["publish"] is not None and "crates-io" not in package["publish"]:
            raise ValueError(f"{name} must allow publication to crates-io")
        if package["version"] != version:
            raise ValueError(f"{name} version must match {version}")
        for key in ("repository", "homepage", "documentation", "license"):
            if not (package.get(key) or "").strip():
                raise ValueError(f"{name} is missing package.{key}")
        if not (package["metadata"] or {}).get("docs", {}).get("rs"):
            raise ValueError(f"{name} is missing [package.metadata.docs.rs]")
        for dep in package["dependencies"]:
            dep_kind = dep.get("kind")
            if dep["name"] not in public:
                # On an actual release tag, forbid local path overrides for external crates
                # (such as the pre-release crates/verim mirror) so registry consumers match CI.
                if tag is not None and dep_kind in (None, "normal", "build") and dep.get("path"):
                    raise ValueError(
                        f"{name} depends on external crate {dep['name']} via local path "
                        f"{dep['path']!r}; switch to published crates.io dependency before tagging {tag}"
                    )
                continue
            if dep_kind in (None, "normal", "build") and dep["name"] not in expected_publish[:index]:
                raise ValueError(f"Publish order requires {dep['name']} before {name}: {expected_publish}")
            if dep["req"] not in (f"^{version}", f"={version}"):
                raise ValueError(f"{name} must depend on {dep['name']} {version}, got {dep['req']}")
    return version


def validate_licenses(root: Path, packages: list[dict]) -> None:
    expected = {name: (root / name).read_bytes() for name in LICENSES}
    by_name = {p["name"]: p for p in packages}
    for name in by_name:
        if name not in ALL_PUBLISH:
            continue
        crate_dir = Path(by_name[name]["manifest_path"]).parent
        for license_name, content in expected.items():
            target = crate_dir / license_name
            if not target.is_file():
                raise ValueError(f"{name} is missing {license_name} at {target}")
            if target.read_bytes() != content:
                raise ValueError(f"{name}/{license_name} differs from repository root {license_name}")


def self_test() -> None:
    text = '''[workspace.package]
version = "1.2.3"
[workspace.dependencies]
prepose = { path = "crates/prepose", version = "1.2.3" }
prepose-cook = { path = "crates/prepose-cook", version = "1.2.3" }
'''
    cl = "# Changelog\n\n## [1.2.3] - 2026-12-24\n\n### Added\n- Release.\n"
    packages = [
        dict(
            name=name,
            version="1.2.3",
            publish=None,
            license="MIT OR Apache-2.0",
            repository="https://example.org",
            homepage="https://example.org",
            documentation=f"https://docs.rs/{name}",
            metadata={"docs": {"rs": {"all-features": True}}},
            dependencies=[],
        )
        for name in PUBLISH
    ]
    packages.append({"name": "prepose-bench", "publish": []})
    packages[0]["publish"] = ["crates-io"]
    packages[1]["dependencies"] = [{"name": "prepose", "req": "^1.2.3"}]
    validate(text, cl, packages, "v1.2.3")
    validate(text, cl, packages, None)

    def reject(manifest=text, changelog=cl, tag="v1.2.3", **changes):
        try:
            validate(manifest, changelog, [packages[0], {**packages[1], **changes}], tag)
        except ValueError:
            return
        raise AssertionError(f"Unexpectedly accepted {manifest!r}, {tag!r}, {changes!r}")

    reject(tag="1.2.3")
    reject(tag="v1.2.4")
    reject(changelog="# Changelog\n\n## [Unreleased]\n")
    reject(changelog="# Changelog\n\n### [1.2.3]\n- Wrong heading level.\n")
    reject(changelog="# Changelog\n\n## [1.2.3]\n\n## [1.2.2]\n- Empty target section.\n")
    reject(changelog="# Changelog\n\n## [1.2.3]\n- First.\n## [1.2.3]\n- Duplicate.\n")
    reject(manifest=text.replace('prepose-cook = { path = "crates/prepose-cook", version = "1.2.3" }',
                                 'prepose-cook = { path = "crates/prepose-cook", version = "1.2.2" }'))
    reject(manifest=text.replace("1.2.3", "1.2.4", 1), tag="v1.2.4")
    reject(version="1.2.4")
    reject(dependencies=[{"name": "prepose", "req": "*"}])
    # External local path mirror allowed in dev check (tag=None), rejected on release tag!
    local_verim = {"name": "verim", "req": "^0.1.0", "path": "/repo/crates/verim", "kind": None}
    validate(text, cl, [{**packages[0], "dependencies": [local_verim]}, packages[1]], None)
    try:
        validate(text, cl, [{**packages[0], "dependencies": [local_verim]}, packages[1]], "v1.2.3")
        raise AssertionError("Expected local external path dependency failure on tagged release")
    except ValueError:
        pass
    reject(publish=[])
    reject(publish=["internal"])
    for key in ("repository", "homepage", "documentation", "license", "metadata"):
        reject(**{key: None})

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        for lic in LICENSES:
            (tmp_root / lic).write_bytes(f"{lic}\n".encode())
        mock_pkgs = []
        for name in PUBLISH:
            crate_dir = tmp_root / "crates" / name
            crate_dir.mkdir(parents=True)
            for lic in LICENSES:
                (crate_dir / lic).write_bytes(f"{lic}\n".encode())
            mock_pkgs.append({"name": name, "manifest_path": str(crate_dir / "Cargo.toml")})
        validate_licenses(tmp_root, mock_pkgs)
        (tmp_root / "crates" / PUBLISH[0] / LICENSES[0]).write_bytes(b"drift\n")
        try:
            validate_licenses(tmp_root, mock_pkgs)
            raise AssertionError("Expected license drift failure")
        except ValueError:
            pass
        (tmp_root / "crates" / PUBLISH[0] / LICENSES[0]).unlink()
        try:
            validate_licenses(tmp_root, mock_pkgs)
            raise AssertionError("Expected missing license failure")
        except ValueError:
            pass
    print("Release version check self-tests passed.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd")
    chk = sub.add_parser("check")
    chk.add_argument("--tag", default=None)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.cmd != "check":
        parser.print_help()
        return 2
    try:
        metadata = subprocess.check_output(
            ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"],
            cwd=ROOT,
        )
        manifest = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
        changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        packages = json.loads(metadata)["packages"]
        for standalone in STANDALONE_PUBLISH:
            sub_meta = subprocess.check_output(
                [
                    "cargo",
                    "metadata",
                    "--locked",
                    "--no-deps",
                    "--format-version",
                    "1",
                    "--manifest-path",
                    str(ROOT / "crates" / standalone / "Cargo.toml"),
                ],
                cwd=ROOT,
            )
            packages.extend(json.loads(sub_meta)["packages"])
        version = validate(manifest, changelog, packages, args.tag)
        validate_licenses(ROOT, packages)
        print(version)
    except (KeyError, TypeError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"Release check failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
