# prepose

Pure-Rust, `#![no_std]`, `#![forbid(unsafe_code)]`, cross-ISA bit-exact deterministic skeletal animation frontend — offline compression (`prepose-cook`), stateless $O(1)$ random-access decompression, wide-SIMD `AoSoA<8>` pose blending, cycle-aware SE(3) root motion, synchronized scalar/morph curves, and fast-path LOD forward kinematics.

Built as the upstream companion to [`afterpose`](https://github.com/Latias94/afterpose) (IK, inertialization, foot-planting, spring bone, motion matching), with ABI-identical 48-byte `Transform` and zero-staging-buffer `PoseWriter` handoff.

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![MSRV: 1.85](https://img.shields.io/badge/MSRV-1.85-orange.svg)](#crates--msrv)

## Key Capabilities

- **`pclip` v0.1 Wire Format**: 16-byte-aligned little-endian `u32` word container (WebGPU Mega-SSBO ready), arbitrary 1-byte-aligned zero-copy `ClipView::parse_with_limits` with strict untrusted-input bounds, CRC32C integrity, `BNDS` per-segment bounding spheres, and `BFSL` depth-bucketed GPU FK schedules.
- **Stateless $O(1)$ Random-Access Decompression**: Zero per-instance playback cursors — instant random scrubbing for Motion Matching and rollback netcode, $O(1)$ single-joint queries (`sample_joint`), direct `AoSoA<8>` linear-cursor decoding (`sample_pose`), zero-staging-buffer `PoseWriter` sinks, and exact analytic & smoothed parent-frame velocities.
- **5-Backend Cross-ISA Bit-Exact Determinism**: Zero transcendentals, zero FMA, exact IEEE-754 `div`/`sqrt`, and fixed reduction trees guarantee **0-bit deviation** across `Scalar4 == SSE2 == AVX2 == NEON == Wasm128` — verified in real execution across Linux, macOS, Windows, and `wasm32-wasip1` (`node:wasi`, portable `Scalar4` and `+simd128` `Wasm128`) against BLAKE3 golden hash `1010187e21f547d1031e34286b44797b575619a9af9564ca1ea5ef961b49964f`.
- **Cache-Friendly `AoSoA<8>` Blending & Zero-Alloc Runtime**: Split `TrBlock8` (224 B) + optional `ScaleBlock8` (96 B) completely skips scale memory for rigid rigs; streaming & batch `PoseBlender` supports per-joint masks, `ClipBinding` coverage masks, threshold rest-pose completion, local & mesh-space additive/subtractive layers, and `DirectionAndLength` root motion blending — verified at **0 heap allocations** on every runtime hot path.
- **Offline V2 Bit-Rate Optimizer & Base-Pose-Aware Additive Cooking (`prepose-cook`)**: Layered bone precision presets (`PrecisionContact` ≤ 0.01 mm for feet/pelvis, `StandardLimb` ≤ 0.1 mm, `SocketAttachment` enlarged weapon/camera shell, `Cosmetic`), continuous-sphere spectral error bounds, Per-Segment Drop-Largest + 4-component physical XYZW clip ranges, `RawAdditiveBase` / `compute_additive_clip` composed-pose optimization (`6.3×–6.7×` tighter composed additive error), real runtime `f32` `local_to_model` certification, and byte-identical serial vs. `rayon` output.
- **Cold/Hot Tiered Streaming Database (`PDB0` / `PBCK`)**: Split large animation banks into a compact hot header (`DatabaseView`, saving ~58% resident RAM) and streamable cold segment chunks (`ChunkView`) with `#![no_std]` zero-alloc sampling and graceful hot-tier degradation (`HotFallback`) when cold chunks are not yet paged in.
- **Normative WebGPU WGSL Compute Shaders (`prepose::shaders`)**: Embedded `pclip_decode.wgsl` (direct Mega-SSBO decompression) and `pclip_fk_bfsl.wgsl` (`BFSL` depth-bucketed GPU FK + skinning matrices), verified against the Rust CPU reference on Apple Silicon Metal (`wgpu 31` + `naga 31`) across 762 poses (`max err 5.96e-8` trans / `1.19e-7` rot / `1.91e-6` skin; 1,000 instances decoded in `1.07 ms`).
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
| `sample_joint` (single joint, $O(1)$) | **12.6 ns** | Animated single-joint (`28.7 ns`) beats C++ ACL 2.2 (`29.9 ns`) |
| `local_to_model_lod` (16 active joints) | **165.5 ns** | Precompiled ancestor closure |
| `PoseBlender::blend_layers` (4 layers, NEON `Auto`) | **388.9 ns** | **8.5×** faster than `Scalar4` (0-bit deviation) |
| `sample_pose` (random Motion Matching scrub) | **528.2 ns** | Safe 4/8-wide SIMD decode; sequential `541.8 ns` |
| `sample_pose_writer` (direct AoS `[Transform]`) | **528.3 ns** | Zero intermediate `AoSoA<8>` copy |
| `sample_with_velocity` (pose + analytic $\dot{t}, \omega$) | **618.8 ns** | Exact `f64`-diff linear & NLERP angular velocity |
| `local_to_skinning_matrices` (full 65 joints) | **950.5 ns** | Full `Affine3A` FK + GPU `Mat4` palette |
| `local_to_dual_quats` (65 rigid joints) | **2.98 µs** | Signed quaternion continuity + rigidity check |

Cold-cache single-core crowd scaling (2.08 MB 16-clip full-TRS stress bank animating all 65 translations + all 65 non-uniform scales at `0.01 mm`) and offline `prepose-cook` throughput:

| Workload | Median | Notes |
|---|---:|---|
| 1,000 characters, full pipeline (`2× sample` + blend + 65j skinning) | **6.08 ms/frame** | **164.6 K chars/s** on 1 core (full-TRS stress bank) |
| 2,000 characters, full pipeline (`2× sample` + blend + 65j skinning) | **12.29 ms/frame** | Full 2,000-char crowd under 60 FPS on 1 core |
| 2,000 characters, far-LOD fast lane (`1× sample` + 16j LOD FK) | **4.81 ms/frame** | **416.0 K chars/s** on 1 core |
| 256 joints × 1,000 frames deep chain (`sample_pose` / skinning) | **2.55 µs / 3.93 µs** | Random-access scrub / full `Mat4` palette |
| `prepose-cook` 65j × 120f (serial → Rayon parallel) | **34.0 ms → 7.11 ms** | **4.78×** speedup, 100% byte-identical |

Paired C++ shootout against **ACL 2.2.99** & **ozz-animation 0.17.0** across **36 real-world open-license mocap/glTF clips** (15 CMU BVH + 5 Khronos + CC0 `RobotExpressive`, 6.45 MB raw, 321,160 independent `f64` FK oracle samples):

| Engine (36 real clips, 0.1 mm uniform target) | Total Bytes | Ratio | Random Median | Random P95 | Worst Max Error | ≤ 0.1 mm Pass |
|---|---:|---:|---:|---:|---:|---:|
| **`prepose` uniform (safe Rust, deterministic)** | 573,760 | **11.24×** | **345.8 ns** | **381.6 ns** | **0.0899 mm** | **36/36 (100%)** |
| **ACL 2.2** (C++ `-O3`, NEON) | **523,829** | **12.31×** | **157.5 ns** | **204.7 ns** | 0.2391 mm | 33/36 (91.7%) |
| **ozz-animation** (C++ Release, scalar on ARM64) | 1,130,781 | 5.70× | 813.9 ns | 7,566.5 ns | 3.5161 mm | 0/36 (0%) |

On the 65-joint humanoid stress clip (`humanoid_65j_120f`), safe Rust `prepose` decodes sequentially in **474.0 ns** (`1.27×` of C++ unsafe-NEON ACL `371.9 ns`, `2.0×` faster than ozz `942.3 ns`) and beats ACL 2.2 on animated single-joint queries (**`28.7–28.9 ns`** vs **`29.9 ns`**).

See the full [C++ Shootout](https://latias94.github.io/prepose/benchmarks/cpp-shootout/) and [`shootout/`](shootout/README.md) for all 36 real + 4 stress clips, methodology, and reproduction commands, plus [`fuzz/`](fuzz/README.md) for standalone `cargo-fuzz` targets and [`gpu-verify/`](gpu-verify/) for real WebGPU/Metal shader verification.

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
