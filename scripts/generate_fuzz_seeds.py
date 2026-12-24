#!/usr/bin/env python3
"""Generate minimal valid and boundary `.pclip` seeds for `cargo-fuzz`."""

from __future__ import annotations

import argparse
import pathlib
import struct
import sys


def _crc32c(data: bytes) -> int:
    crc = 0xFFFF_FFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            mask = -(crc & 1)
            crc = (crc >> 1) ^ (0x82F6_3B78 & mask)
    return crc ^ 0xFFFF_FFFF


def make_empty_valid_pclip() -> bytes:
    """Build a minimal 128-byte (32-word) valid empty `pclip` v0.1 container."""
    words = [0] * 32
    words[0] = 0x504C_4350  # MAGIC "PCLP"
    words[1] = 0 | (1 << 16)  # major=0, minor=1
    words[2] = 32  # total_words (128 bytes, multiple of 4 words)
    words[3] = 0  # required_features
    words[4] = 0  # optional_flags
    words[5] = 0  # joint_count=0, scalar_track_count=0
    words[6] = 0  # logical_frames=0
    words[7] = 30  # sample_rate_num=30
    words[8] = 1  # sample_rate_den=1
    words[9] = 0  # segment_count=0
    words[10] = 4  # segment_shift=4 (16 frames), default_pose=0, additive=0
    words[11] = 0  # skeleton_hash lo
    words[12] = 0  # skeleton_hash hi
    words[13] = 0  # anim_rot=0, anim_trans=0
    words[14] = 0  # anim_scale=0, const_rot=0
    words[15] = 0  # content_hash placeholder
    raw = struct.pack("<32I", *words)
    # CRC32C covers words 0..15 and 16..32 with word 15 zeroed
    words[15] = _crc32c(raw)
    return struct.pack("<32I", *words)


def write_seeds(out_dir: pathlib.Path) -> list[pathlib.Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds: dict[str, bytes] = {
        "empty_valid.pclip": make_empty_valid_pclip(),
        "truncated_magic.bin": b"PCLP\x00\x00\x01\x00",
        "zero_128.bin": b"\x00" * 128,
    }
    written: list[pathlib.Path] = []
    for name, payload in seeds.items():
        path = out_dir / name
        path.write_bytes(payload)
        written.append(path)
    return written


def self_test() -> int:
    seed = make_empty_valid_pclip()
    assert len(seed) == 128, f"expected 128 bytes, got {len(seed)}"
    assert seed[:4] == b"PCLP", "bad magic"
    total_words = struct.unpack_from("<I", seed, 8)[0]
    assert total_words == 32, f"bad total_words {total_words}"
    print("generate_fuzz_seeds.py self-test OK (128-byte valid empty seed verified)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        help="Destination directory for generated fuzz seeds",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Validate seed generation logic without writing files",
    )
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if not args.out_dir:
        parser.error("--out-dir is required unless --self-test is passed")
    written = write_seeds(args.out_dir)
    print(f"Wrote {len(written)} fuzz seeds into {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
