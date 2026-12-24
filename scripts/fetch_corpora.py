#!/usr/bin/env python3
"""Fetch pinned skeletal animation samples to an external directory.

Use --list for provenance, licenses and SHA-256. Keep upstream notices and
credits when redistributing. The self-test never downloads anything.
"""

import argparse
import hashlib
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

RAW = "https://raw.githubusercontent.com"
KHR = f"{RAW}/KhronosGroup/glTF-Sample-Assets/6927e3f720516e33929f0361d564a2c075f4b3d2/Models"
THREE = f"{RAW}/mrdoob/three.js/0af9729d0c143a86a1d725d6e2c3ad83301f3f34/examples"
CMU = f"{RAW}/una-dinosauria/cmu-mocap/09a07f54f3bbb58797325f009282d0b2048a2871"
CREDITS = {
    "Fox": "CC0 model by PixelMannen, CC-BY-4.0 rig and animation by tomkranis, "
           "CC-BY-4.0 conversion by AsoboStudio and scurest",
    "RiggedFigure": "CC-BY-4.0 by Cesium",
    "RiggedSimple": "CC-BY-4.0 by Cesium",
    "CesiumMan": "CC-BY-4.0 by Cesium (non-copyrightable Cesium logo remains a trademark)",
    "SimpleSkin": "CC0 by Marco Hutter",
}
# Three.js's MIT license does not cover third-party Mixamo characters.
ROBOT = "CC0 by Tomás Laulhé, modified by Don McCurdy"
MOCAP = ("CMU Graphics Lab Motion Capture Database, free research and commercial use, "
         "NSF EIA-0196217, BVH conversion by Bruce Hahne")
DIGESTS = {
    "02_01.bvh": "cf56db43157acc3d200b3d4215523f54d354a8926bea67e1f6c8031bd335ba7e",  # walk
    "02_07.bvh": "40999e80d85823b2a10f0d1175065d86543d22cd115bad759d3c10ddf712c6de",  # swordplay
    "05_06.bvh": "75efb43842bd4c847a411749b00516a1aec69483f4b14a6cf2d1298670d78a7d",  # dance - cartwheel-like start, pirouettes, jete
    "06_02.bvh": "eee115a4d646fe07caa23807d5d42d59d0a9d018f989c67bdc1a294cf0d04812",  # basketball - forward dribble
    "09_01.bvh": "90641ccca814b9d8d59f63576a548bb5612477364462d142a9f741268fbe3b78",  # run
    "10_01.bvh": "eae9408ca4e979439700a537ab488e95dfef6b9804936af792c6daafd1ad497d",  # soccer - kick ball
    "13_01.bvh": "f9e1fa1da61569a14ca8ecd7bd7782e02a55e6189351148e958c9b75ab89889f",  # sit on high stool, stand up
    "13_17.bvh": "5eba9811c5031d661f013e7269233c21878a9b70be0a1a4bed49baaec0161634",  # boxing
    "13_33.bvh": "8ec161c5a4c7b87928fef64bee383f353ab34da511b7285b960f19affa13fe56",  # climb ladder
    "16_03.bvh": "6cab2d9485e5c449670bbbf7fdd184b6eabf5cc461ef766811b3d4bd89ae3a25",  # high jump
    "16_51.bvh": "e4148e953e377708efa28fc1df59c0693e9a6e7f1f298eb17eb571ec16fe25be",  # run, 90-degree left turn
    "49_06.bvh": "96c742ccc9f412d0d2b3f9d7bb11e6672d99db6c35b093f875fb4b82efa476ce",  # cartwheel
    "85_06.bvh": "cb47c3f4dd2877d579b5e6d9a615ee7995de24dbfdb272027da8343759f7bd3a",  # KickFlip
    "87_03.bvh": "4216793f27ce563675b61898d02d416d7b995aff3cd7b54eb78433e9be5bb4b5",  # Backflip
    "90_08.bvh": "70f23145641083906f4a7f3d228ee19eb336a7152259718e5f6b7c47e2070b95",  # side flip
    "CesiumMan.glb": "b7001eaeea8254bd44773bcd247e78696d94169388fbb2a1800fc69434e777d9",
    "Fox.glb": "d97044e701822bac5a62696459b27d7b375aada5de8574ed4362edbba94771f7",
    "RiggedFigure.glb": "d6be85417d3e256861ee733eea6916093a7af7c79c16366181fd8abcaeb38cf5",
    "RiggedSimple.glb": "3a79dabb67bb0cd598a18d08b954d9d357c27c30672f82ef5d3f4e7fe6ca3401",
    "RobotExpressive.glb": "047f5e5fb3bb6d378bd1df16ca6137f2a596c99b3a1b5690b4020c05aaf6f319",
    "SimpleSkin.gltf": "8d92e9888340eb98e82a65a1f8b037d9a1d9f09e5fd0b6ba6d40fd93700b3239",
    "SimpleSkin_animation.bin": "ff21b1bc3d0abbe53f7665060ec6c22d873b6e85a7669171a2b6b8ae01c39347",
    "SimpleSkin_geometry.bin": "35f0ca6bc07976c0aadc163d4737758989cfcc9870a99800004c4478fe698b63",
    "SimpleSkin_inverseBindMatrices.bin": "5844ab221cd2ad367420a248f6387b46e5f8498604427730a37ee96b4d4ec599",
    "SimpleSkin_skinningData.bin": "413bc8a8c0da673df767874e6f05f0b00c9261756a08586b9d555bd5535414b5",
}


def provenance(name):
    if name.endswith(".bvh"):
        subject = name.split("_")[0].zfill(3)
        return "bvh", f"{CMU}/data/{subject}/{name}", MOCAP, f"{CMU}/READMEFIRST.txt"
    if name == "RobotExpressive.glb":
        return ("gltf", f"{THREE}/models/gltf/RobotExpressive/{name}", ROBOT,
                f"{THREE}/webgl_animation_skinning_morph.html")
    model = Path(name).stem.split("_")[0]
    variant = "glTF-Binary" if name.endswith(".glb") else "glTF"
    return "gltf", f"{KHR}/{model}/{variant}/{name}", CREDITS[model], f"{KHR}/{model}/README.md"


def verify(data: bytes, expected: str) -> None:
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Unexpected SHA-256 digest")


def fetch(directory: Path, name: str, url: str, expected: str) -> None:
    path = directory / name
    if path.is_symlink():
        raise ValueError(f"Refusing corpus symlink {path}")
    if path.exists():
        verify(path.read_bytes(), expected)
        print(f"Verified existing {path}")
        return
    with urlopen(url, timeout=60) as response:
        if response.status != 200:
            raise ValueError(f"Unexpected HTTP {response.status}")
        data = response.read()
    verify(data, expected)
    with path.open("xb") as output:
        output.write(data)
    print(f"Downloaded and verified {path}")


def self_test() -> None:
    for name, digest in DIGESTS.items():
        pack, url, license_text, notice = provenance(name)
        assert len(bytes.fromhex(digest)) == 32
        assert name == Path(name).name and url.endswith("/" + name)
        assert len(url.split("/")[5]) == 40 and license_text and notice.startswith(RAW)
        assert (pack == "bvh") == name.endswith(".bvh")
    assert sum(n.endswith(".bvh") for n in DIGESTS) >= 15
    digest = hashlib.sha256(b"abc").hexdigest()
    verify(b"abc", digest)
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        target = directory / "source"
        target.write_bytes(b"abc")
        link = directory / "linked.bin"
        link.symlink_to(target)
        for dangling in (False, True):
            if dangling:
                target.unlink()
            try:
                fetch(directory, link.name, "", digest)
            except ValueError as error:
                assert "symlink" in str(error)
            else:
                raise AssertionError("Corpus symlink accepted")
    try:
        verify(b"corrupt", DIGESTS["Fox.glb"])
    except ValueError:
        print("Corpus self-test passed")
    else:
        raise AssertionError("Corrupted data accepted")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--list", action="store_true")
    parser.add_argument("--pack", choices=("all", "gltf", "bvh"), default="all")
    parser.add_argument("--out-dir", default=os.environ.get("PREPOSE_CORPUS_DIR"))
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.list:
        if not args.out_dir:
            parser.error("Specify --out-dir or set PREPOSE_CORPUS_DIR")
        directory = Path(args.out_dir).resolve()
        if any((p / ".git").exists() for p in (directory, *directory.parents)):
            parser.error("Choose an external directory outside Git repositories")
        directory.mkdir(parents=True, exist_ok=True)
    for name, digest in DIGESTS.items():
        pack, url, license_text, notice = provenance(name)
        if args.pack not in (pack, "all"):
            continue
        print(f"{name} - {license_text}\n{notice}")
        if args.list:
            print(f"{url}\nSHA-256 {digest}")
            continue
        try:
            fetch(directory, name, url, digest)
        except (OSError, ValueError) as error:
            print(f"{name} failed: {error}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
