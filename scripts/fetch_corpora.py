#!/usr/bin/env python3
"""Fetch pinned Khronos glTF-Sample-Assets for external_corpus_dir_sweep.

Use --list for provenance and license links. Download with --out-dir DIR or
set PREPOSE_CORPUS_DIR and run without arguments. Preserve the credits and
upstream license notices when redistributing. No downloads during self-test.
"""

import argparse
import hashlib
import os
from pathlib import Path
import sys
from urllib.request import urlopen

REVISION = "6927e3f720516e33929f0361d564a2c075f4b3d2"
ROOT = f"KhronosGroup/glTF-Sample-Assets/{REVISION}/Models"
ASSETS = {
    "Fox": (
        "CC0-1.0 model by PixelMannen, CC-BY-4.0 rig and animation by tomkranis, "
        "conversion by AsoboStudio and scurest (CC-BY-4.0)",
        "d97044e701822bac5a62696459b27d7b375aada5de8574ed4362edbba94771f7",
    ),
    "RiggedFigure": (
        "CC-BY-4.0 by Cesium",
        "d6be85417d3e256861ee733eea6916093a7af7c79c16366181fd8abcaeb38cf5",
    ),
}


def url(name: str) -> str:
    return f"https://raw.githubusercontent.com/{ROOT}/{name}/glTF-Binary/{name}.glb"


def credits(name: str) -> str:
    return f"{name} - {ASSETS[name][0]}\nhttps://raw.githubusercontent.com/{ROOT}/{name}/README.md"


def verify(data: bytes, expected: str) -> None:
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Unexpected SHA-256 digest")


def fetch(directory: Path, name: str) -> None:
    path = directory / f"{name}.glb"
    expected = ASSETS[name][1]
    if path.exists():
        verify(path.read_bytes(), expected)
        print(f"Verified existing {path}")
        return
    with urlopen(url(name), timeout=60) as response:
        data = response.read()
    verify(data, expected)
    with path.open("xb") as output:
        output.write(data)
    print(f"Downloaded and verified {path}")


def self_test() -> None:
    for name, (_, digest) in ASSETS.items():
        assert len(bytes.fromhex(digest)) == 32
        assert url(name).endswith(f"/{name}.glb") and REVISION in credits(name)
    verify(b"abc", hashlib.sha256(b"abc").hexdigest())
    try:
        verify(b"corrupt", ASSETS["Fox"][1])
    except ValueError:
        print("Corpus self-test passed")
    else:
        raise AssertionError("Corrupted data accepted")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--list", action="store_true")
    parser.add_argument("--out-dir", default=os.environ.get("PREPOSE_CORPUS_DIR"))
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.list and not args.out_dir:
        parser.error("Specify --out-dir or set PREPOSE_CORPUS_DIR")
    for name in ASSETS:
        print(credits(name))
        if args.list:
            print(url(name))
            continue
        try:
            directory = Path(args.out_dir)
            directory.mkdir(parents=True, exist_ok=True)
            fetch(directory, name)
        except (OSError, ValueError) as error:
            print(f"{name} failed: {error}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
