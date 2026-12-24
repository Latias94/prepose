# prepose

Pure-Rust, `#![no_std]`, `#![forbid(unsafe_code)]`, cross-ISA bit-exact deterministic skeletal animation frontend — offline compression (`prepose-cook`), stateless $O(1)$ random-access decompression, wide-SIMD `AoSoA<8>` pose blending, cycle-aware SE(3) root motion, synchronized scalar/morph curves, and fast-path LOD forward kinematics.

Built as the upstream companion to [`afterpose`](https://github.com/Latias94/afterpose) (IK, inertialization, foot-planting, spring bone, motion matching), with ABI-identical 48-byte `Transform` and zero-staging-buffer `PoseWriter` handoff.

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![MSRV: 1.85](https://img.shields.io/badge/MSRV-1.85-orange.svg)](#crates--msrv)

## Key Capabilities

- **`pclip` v0.1 Wire Format**: 16-byte-aligned little-endian `u32` word container (WebGPU Mega-SSBO ready), arbitrary 1-byte-aligned zero-copy `ClipView::parse_with_limits` with strict untrusted-input bounds, CRC32C integrity, `BNDS` per-segment bounding spheres, and `BFSL` depth-bucketed GPU FK schedules.
- **Stateless $O(1)$ Random-Access Decompression**: Zero per-instance playback cursors — instant random scrubbing for Motion Matching and rollback netcode, $O(1)$ single-joint queries (`sample_joint`), direct `AoSoA<8>` linear-cursor decoding (`sample_pose`), zero-staging-buffer `PoseWriter` sinks, and exact analytic & smoothed parent-frame velocities.
- **5-Backend Cross-ISA Bit-Exact Determinism**: Zero transcendentals, zero FMA, exact IEEE-754 `div`/`sqrt`, and fixed reduction trees guarantee **0-bit deviation** across `Scalar4 == SSE2 == AVX2 == NEON == Wasm128` — verified in real execution across Linux, macOS, Windows, and `wasm32-wasip1` (`node:wasi`, portable `Scalar4` and `+simd128` `Wasm128`) against BLAKE3 golden hash `72befe381ab287f9d8306f61bed6df93d973c4006d911ef72771130c875fc327`.
- **Cache-Friendly `AoSoA<8>` Blending & Zero-Alloc Runtime**: Split `TrBlock8` (224 B) + optional `ScaleBlock8` (96 B) completely skips scale memory for rigid rigs; streaming & batch `PoseBlender` supports per-joint masks, `ClipBinding` coverage masks, threshold rest-pose completion, local & mesh-space additive/subtractive layers, and `DirectionAndLength` root motion blending — verified at **0 heap allocations** on every runtime hot path.
- **Offline V2 Bit-Rate Optimizer (`prepose-cook`)**: Layered bone precision presets (`PrecisionContact` ≤ 0.01 mm for feet/pelvis, `StandardLimb` ≤ 0.1 mm, `SocketAttachment` enlarged weapon/camera shell, `Cosmetic`), continuous-sphere spectral error bounds, Per-Segment Drop-Largest + 4-component physical XYZW clip ranges, real runtime `f32` `local_to_model` certification, and byte-identical serial vs. `rayon` output.
- **Fast-Path LOD FK, Mapped Skinning & DQS**: `FullAffine` and Maya `segmentScaleCompensate` (`IgnoreParentScale`), `CompiledLodMask` ancestor closures, mapped GPU `Mat4`/`Affine3A` palettes, and rigid `DualQuat` skinning export.

## Pipeline Architecture

```text
  DCC / glTF / FBX (host importer)
              │  RawSkeleton + RawClip (pure in-memory slices)
              ▼
        prepose-cook  (std, optional rayon)
              │  pclip v0.1 bytes (16 B aligned, CRC32C, real-decode certified)
              ▼
          prepose     (#![no_std], alloc-free hot path, #![forbid(unsafe_code)])
              ├── Near-field hero rigs ──▶ PoseWriter / Transform ──▶ afterpose (IK / Foot / Spring)
              └── Far-LOD crowds       ──▶ local_to_skinning_matrices / local_to_dual_quats ──▶ GPU
```

## Measured Performance & Compression

Measured on Apple Silicon (`release` profile, 65-joint humanoid rig, 120 frames @ 30 Hz, 100% safe Rust, bit-exact deterministic):

| Operation (65 joints) | Median Latency | Notes |
|---|---:|---|
| `sample_joint` (single joint, $O(1)$) | **12.9 ns** | 32-joint rank checkpoints + 8-track prefixes |
| `local_to_model_lod` (16 active joints) | **165.5 ns** | Precompiled ancestor closure |
| `PoseBlender::blend_layers` (4 layers, NEON `Auto`) | **389.7 ns** | **8.65×** faster than `Scalar4` (0-bit deviation) |
| `sample_pose` (random Motion Matching scrub) | **707.1 ns** | 4/8-wide SIMD safe decode, identical to sequential (`707.2 ns`) |
| `sample_pose_writer` (direct AoS `[Transform]`) | **860.1 ns** | Zero intermediate `AoSoA<8>` copy |
| `sample_with_velocity` (pose + analytic $\dot{t}, \omega$) | **958.6 ns** | Exact `f64`-diff linear & NLERP angular velocity |
| `local_to_skinning_matrices` (full 65 joints) | **962.3 ns** | Full `Affine3A` FK + GPU `Mat4` palette |
| `local_to_dual_quats` (65 rigid joints) | **3.01 µs** | Signed quaternion continuity + rigidity check |

Cold-cache single-core crowd scaling (2.08 MB 16-clip bank, 65-joint rigs) and offline `prepose-cook` throughput:

| Workload | Median | Notes |
|---|---:|---|
| 1,000 characters, full pipeline (`2× sample` + blend + 65j skinning) | **5.63 ms/frame** | **177.6 K chars/s** on 1 core |
| 2,000 characters, full pipeline (`2× sample` + blend + 65j skinning) | **11.27 ms/frame** | Full 2,000-char crowd under 60 FPS on 1 core |
| 2,000 characters, far-LOD fast lane (`1× sample` + 16j LOD FK) | **4.68 ms/frame** | **427.8 K chars/s** on 1 core |
| 256 joints × 1,000 frames deep chain (`sample_pose` / skinning) | **3.63 µs / 4.03 µs** | Random-access scrub / full `Mat4` palette |
| `prepose-cook` 65j × 120f (serial → Rayon parallel) | **34.0 ms → 7.11 ms** | **4.78×** speedup, 100% byte-identical |

Paired C++ comparison against **ACL 2.2.99** & **ozz-animation 0.17.0** (evaluated by one shared independent `f64` FK shell-error oracle over 297,110 keyframe + midpoint samples):

| Engine (`humanoid_65j_120f`, 0.1 mm uniform target) | Bytes | Raw / packed | Cook (1T / Rayon) | Random scrub | Independent Max Error |
|---|---:|---:|---:|---:|---:|
| **`prepose` uniform (safe Rust, deterministic)** | 29,872 | **10.44×** | 28.9 / **5.96 ms** | **817 ns** | **0.088 mm** |
| **`prepose` layered** (`0.01 mm` feet, `1.0 mm` cosmetic) | **26,240** | **11.89×** | 27.3 / **5.75 ms** | **811 ns** | 0.859 mm (**0.009 mm** feet) |
| **ACL 2.2** (C++ `-O3`, NEON) | 27,459 | 11.36× | 9.79 ms | **369 ns** | 0.100 mm (`0.479 mm` agile mocap) |
| **ozz-animation** (C++ Release, scalar on ARM64) | 55,963 | 5.58× | 0.67 ms | 3,145 ns (`9,032 ns` agile) | 3.286 mm |

See the full [C++ Shootout](https://latias94.github.io/prepose/benchmarks/cpp-shootout/) and [`shootout/`](shootout/README.md) for all 4 clips, methodology, and reproduction commands, plus [`fuzz/`](fuzz/README.md) for standalone `cargo-fuzz` targets.

## Quickstart

```rust
use glam::{Affine3A, Mat4, Quat, Vec3};
use prepose::{
    ClipBinding, ClipView, LocalPose, ScaleInheritance, SkeletonView, Transform,
    local_to_skinning_matrices, sample_time_from_seconds_f64,
};
use prepose_cook::{
    BonePrecisionPreset, CookConfig, PrecisionOutcome, RawClip, RawJointTrack,
    RawKeyframeTrack, RawSkeleton, cook,
};

// 1. Offline compression (asset pipeline / build tool)
let skeleton = RawSkeleton {
    parents: vec![prepose::NO_PARENT, 0, 1],
    rest_pose: vec![
        Transform::IDENTITY,
        Transform::new(Vec3::Y * 0.5, Quat::IDENTITY, Vec3::ONE),
        Transform::new(Vec3::Y * 0.5, Quat::IDENTITY, Vec3::ONE),
    ],
    ..Default::default()
};
let clip = RawClip {
    sample_rate_num: 30,
    sample_rate_den: 1,
    looping: true,
    joints: vec![
        RawJointTrack::default(),
        RawJointTrack {
            rotation: Some(RawKeyframeTrack::Uniform(
                (0..30)
                    .map(|f| {
                        let a = (f as f32 / 30.0) * core::f32::consts::TAU;
                        Quat::from_xyzw(0.0, 0.0, (0.25 * a.sin()).sin(), (0.25 * a.sin()).cos())
                    })
                    .collect(),
            )),
            ..Default::default()
        },
        RawJointTrack::default(),
    ],
    ..Default::default()
};
let report = cook(
    &skeleton,
    &clip,
    &CookConfig {
        per_bone_precision: vec![(2, BonePrecisionPreset::PrecisionContact)],
        ..Default::default()
    },
)?;
assert_eq!(report.precision_outcome, PrecisionOutcome::Certified);

// 2. Runtime zero-copy mount & stateless sampling (no_std / zero-alloc hot path)
let view = ClipView::parse(&report.bytes)?;
let rest_pose = LocalPose::from_transforms(&skeleton.rest_pose);
let sk = SkeletonView {
    parents: &skeleton.parents,
    rest_pose: rest_pose.as_ref(),
    skeleton_hash: view.header().skeleton_hash,
};
let binding = ClipBinding::try_identity(&view, &sk)?;

let t = sample_time_from_seconds_f64(view.header(), 0.42)?;
let mut local = LocalPose::identity(3, false);
view.sample_pose(t, binding.as_ref(), Some(rest_pose.as_ref()), &mut local.as_mut())?;

// 3. Fast-path skinning export
let inv_bind = [
    Affine3A::IDENTITY,
    Affine3A::from_translation(Vec3::new(0.0, -0.5, 0.0)),
    Affine3A::from_translation(Vec3::new(0.0, -1.0, 0.0)),
];
let mut models = [Affine3A::IDENTITY; 3];
let mut skin_mats = [Mat4::IDENTITY; 3];
local_to_skinning_matrices(
    &sk,
    local.as_ref(),
    Affine3A::IDENTITY,
    Affine3A::IDENTITY,
    ScaleInheritance::FullAffine,
    &inv_bind,
    &mut models,
    &mut skin_mats,
)?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Crates & MSRV

| Crate | Purpose | `no_std` | `#![forbid(unsafe_code)]` | MSRV |
|---|---|---:|---:|---:|
| `prepose` | Runtime validator, O(1) decompressor, wide-SIMD blender, root motion, scalars, fast-path FK | Yes (`no_alloc` hot path) | Yes | `1.85` |
| `prepose-cook` | Offline canonicalizer, V2 bit-rate optimizer, `BNDS`/`BFSL` emitter, `pclip` packer & certifier | `std` (optional `rayon`) | Yes | `1.85` |

See [`SCOPE.md`](SCOPE.md) for explicit non-goals and the [documentation site](https://latias94.github.io/prepose/) for wire-format details, determinism guarantees, and the live WebAssembly sandbox.

## License

Dual-licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.
