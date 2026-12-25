# prepose

**Engine-agnostic, `#![no_std]`, `#![forbid(unsafe_code)]`, cross-ISA bit-exact deterministic skeletal animation frontend in pure Rust.**

`prepose` covers the full upstream animation pipeline from offline compression (`prepose-cook`) to zero-copy `O(1)` random-access decompression, wide-SIMD `AoSoA<8>` pose blending, tiered cold/hot streaming databases (`PDB0`/`PBCK`), cycle-aware SE(3) root motion, synchronized scalar/morph curves, WebGPU WGSL compute shaders, and fast-path LOD forward kinematics.

[![CI](https://github.com/Latias94/prepose/actions/workflows/ci.yml/badge.svg)](https://github.com/Latias94/prepose/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/prepose.svg)](https://crates.io/crates/prepose)
[![docs.rs](https://docs.rs/prepose/badge.svg)](https://docs.rs/prepose)
[![Docs & Live Sandbox](https://img.shields.io/badge/docs%20%26%20sandbox-frankorz.com-0891b2.svg)](https://frankorz.com/prepose/)
[![MSRV: 1.85](https://img.shields.io/badge/MSRV-1.85-orange.svg)](https://frankorz.com/prepose/reference/crates-and-msrv/)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](https://github.com/Latias94/prepose/blob/main/README.md#license)

[Live WASM Sandbox](https://frankorz.com/prepose/sandbox/) · [Quick Start](https://github.com/Latias94/prepose#quick-start) · [Examples](https://github.com/Latias94/prepose#runnable-examples) · [36-Clip C++ Shootout](https://frankorz.com/prepose/benchmarks/cpp-shootout/) · [Documentation](https://frankorz.com/prepose/)

Built as the upstream companion to [`afterpose`](https://github.com/Latias94/afterpose) ([crates.io](https://crates.io/crates/afterpose) · [docs](https://frankorz.com/afterpose/) — IK, inertialization, warping, foot-planting, hit reaction & ragdoll recovery, spring bone, motion matching, and humanoid retargeting), sharing an ABI-identical 48-byte `Transform` and zero-staging-buffer `PoseWriter` handoff.

---

## Core Design Pillars

- **`pclip` v0.1 Wire Format & `PDB0`/`PBCK` Streaming**: 16-byte-aligned little-endian `u32` word containers (WebGPU Mega-SSBO ready), arbitrary 1-byte-aligned zero-copy `ClipView::parse_with_limits` with strict untrusted-input bounds, CRC32C integrity, `BNDS` per-segment bounding spheres, `BFSL` depth-bucketed GPU FK schedules, and cold/hot tiered streaming banks (`DatabaseView` / `BulkChunkView`, saving ~58% resident RAM with zero-alloc `HotFallback`).
- **Stateless `O(1)` Random-Access Decompression**: Zero per-instance playback cursors — instant random scrubbing for Motion Matching and rollback netcode, `O(1)` single-joint queries (`sample_joint`), direct `AoSoA<8>` linear-cursor decoding (`sample_pose`), zero-staging-buffer `PoseWriter` sinks, and exact analytic & smoothed parent-frame velocities.
- **5-Backend Cross-ISA Bit-Exact Determinism**: Zero transcendentals, zero FMA, exact IEEE-754 `div`/`sqrt`, and fixed reduction trees via [`verim`](https://crates.io/crates/verim) 0.3 guarantee **0-bit deviation** across `Scalar4 == SSE2 == AVX2 == NEON == Wasm128` — verified in real execution across Linux, macOS, Windows, and `wasm32-wasip1` (`node:wasi`, portable `Scalar4` and `+simd128` `Wasm128`) against BLAKE3 golden digest `1010187e21f547d1031e34286b44797b575619a9af9564ca1ea5ef961b49964f`.
- **Cache-Friendly `AoSoA<8>` Blending & Zero-Alloc Runtime**: Split `TrBlock8` (224 B) + optional `ScaleBlock8` (96 B) completely skips scale memory for rigid rigs; streaming & batch `PoseBlender` supports per-joint masks, `ClipBinding` coverage masks, threshold rest-pose completion, local & mesh-space additive/subtractive layers, and `DirectionAndLength` root motion blending — verified at **0 heap allocations** on every runtime hot path.
- **Offline V2 Bit-Rate Optimizer & Additive Base Cooking (`prepose-cook`)**: Layered bone precision presets (`PrecisionContact` ≤ 0.01 mm for feet/pelvis, `StandardLimb` ≤ 0.1 mm, `SocketAttachment` enlarged weapon/camera shell, `Cosmetic` ≤ 1.0 mm), continuous-sphere spectral error bounds, `RawAdditiveBase` / `compute_additive_clip` composed-pose optimization (`6.3×–6.7×` tighter composed additive error), real runtime `f32` `local_to_model` certification, and 100% byte-identical serial vs. `rayon` output.
- **Fast-Path LOD FK, DQS & WebGPU Compute on Metal and Vulkan**: `FullAffine` and Maya `segmentScaleCompensate` (`IgnoreParentScale`), `CompiledLodMask` ancestor closures, mapped GPU `Mat4`/`Affine3A` palettes, rigid `DualQuat` export, and embedded `#![no_std]` WGSL compute shaders (`prepose::shaders`, verified on Apple Metal and NVIDIA Vulkan via `wgpu 31` + `naga 31`).

---

## Pipeline Architecture

```text
  DCC / glTF / FBX / BVH (host importer — zero parser lock-in)
              │  RawSkeleton + RawClip (pure in-memory slices)
              ▼
        prepose-cook  (std, optional rayon, byte-identical serial/parallel)
              │  pclip v0.1  or  PDB0 + PBCK streaming bank (16 B aligned, CRC32C)
              ▼
          prepose     (#![no_std], zero-alloc hot path, #![forbid(unsafe_code)])
              ├── Near-field hero rigs ──▶ PoseWriter / Transform ──▶ afterpose (IK / Foot / Spring)
              ├── Far-LOD CPU crowds   ──▶ local_to_model_lod / skinning / dual quats
              └── GPU crowd compute    ──▶ prepose::shaders (WGSL Mega-SSBO + BFSL FK)
```

---

## Workspace Crates & MSRV

The minimum supported Rust version (MSRV) is **1.85** (`edition = "2024"`) for `prepose` and `prepose-cook`, and **1.89** for the unpublished development crates `prepose-bench` and `prepose-sandbox`.

| Crate / Tool | Description | `no_std` | `forbid(unsafe)` | MSRV |
|---|---|:---:|:---:|:---:|
| [`prepose`](https://github.com/Latias94/prepose/tree/main/crates/prepose) | Runtime validator (`ClipView`), `PDB0`/`PBCK` streaming database (`DatabaseView`), stateless `O(1)` decompressor, 5-backend `AoSoA<8>` `PoseBlender`, SE(3) root motion, scalar curves, LOD FK/DQS, and embedded WGSL shaders (`prepose::shaders`). | Yes (`no_alloc` hot path) | Yes | `1.85` |
| [`prepose-cook`](https://github.com/Latias94/prepose/tree/main/crates/prepose-cook) | Asset inspection (`diagnose_clip`), layered V2 bit-rate optimization, additive cooking (`compute_additive_clip`), `PDB0`/`PBCK` budget planning and packing (`plan_database_budget`, `build_database`), `BNDS`/`BFSL` emitter, and real-decode certifier. | `std` (optional `rayon`) | Yes | `1.85` |
| [`prepose-baozi`](https://github.com/Latias94/prepose/tree/main/crates/prepose-baozi) | Standalone thin bridge for [`baozi`](https://crates.io/crates/baozi) `0.3` scenes (`Scene -> (RawSkeleton, Vec<RawClip>)`), animation-only conditioning (`NormalizeVrm`, `SanitizeAnimations`, `BakeEulerRotations`), meter-unit normalization, morph/marker preservation, and `prepose`-side root motion extraction (excluded from root workspace so core crates stay MSRV `1.85` and zero-parser). | `std` | Yes | `1.97` |
| [`prepose-bench`](https://github.com/Latias94/prepose/tree/main/crates/prepose-bench) | Integration tests, counting-allocator zero-alloc gates, 5-backend WASI parity binary (`wasi_parity`), Khronos glTF compression baselines, and Criterion micro/crowd benchmarks. | `std` | Tests | `1.89` |
| [`prepose-sandbox`](https://github.com/Latias94/prepose/tree/main/crates/prepose-sandbox) | WebAssembly (`wasm-bindgen`) interactive playground powering the live browser sandbox on GitHub Pages. | `std` | Yes | `1.89` |
| [`gpu-verify/`](https://github.com/Latias94/prepose/tree/main/gpu-verify) | Standalone `wgpu 31` + `naga 31` compute verification suite validating WGSL `pclip_decode` + `pclip_fk_bfsl` within tolerance (`< 1e-5` local, `< 1e-4` matrix) against CPU reference output on native GPUs. | `std` | Yes | `1.95` (locked graph) |
| [`shootout/`](https://github.com/Latias94/prepose/blob/main/shootout/README.md) | Isolated 4-way C++ shootout harness (`prepose` vs. ACL 2.2 vs. ozz-animation vs. Raw TRS across 36 real + 4 stress clips). | `std` | Yes | `1.89` |
| [`fuzz/`](https://github.com/Latias94/prepose/blob/main/fuzz/README.md) | Three `cargo-fuzz` targets cover clip decoding (`parse_and_sample`), streaming (`parse_database_and_chunks`) and the cooker (`cook_arbitrary_clip`). | `std` | Yes | `nightly` |

---

## Feature Flags

| Crate | Feature | Default | Description |
|---|---|:---:|---|
| `prepose` | `std` | Yes | Enables `alloc`, `glam/std`, and `verim/std`. |
| `prepose` | `alloc` | via `std` | Enables owning heap buffers (`LocalPose`, `AdditivePose`, `PoseAccumulator`, `ClipBinding::Mapped`, `CompiledLodMask::compile`). |
| `prepose` | `bytemuck` | No | Derives `Pod`/`Zeroable` on `Transform`, `TrBlock8`, `ScaleBlock8`, `BoundingSphere`, and `DualQuat`. |
| `prepose` | `serde` | No | Derives `Serialize`/`Deserialize` on value and config types (`ClipView` and `DatabaseView` always borrow bytes zero-copy). |
| `prepose-cook` | `rayon` | Yes | Parallelizes segment optimization and database cooking with 100% byte-identical output to single-threaded builds (`--no-default-features`). |

For bare `#![no_std]` targets with zero heap allocations:

```toml
[dependencies]
prepose = { version = "0.3", default-features = false }
```

The workspace configures `glam` `0.34` with `default-features = false, features = ["nostd-libm"]` — keeping `#![no_std]` builds clean without forcing `glam/libm` or `glam/scalar-math` onto host renderers.

---

## Preparing assets for v0.2.0

1. [Inspect the source](https://frankorz.com/prepose/guides/cooking-and-precision/) with `diagnose_clip(&skeleton, &clip)` before cooking. Each `AssetDiagnostic` in `AssetReport::diagnostics` locates an issue in the authored data. Check for hemisphere flips, negative scale axes, degenerate bones, static tails, non-unit quaternions and root velocity spikes.
2. [Plan a streaming bank](https://frankorz.com/prepose/guides/streaming-database/) with `plan_database_budget(&entries, &DatabaseBudget { max_resident_bytes })`. The cap covers the `PDB0` directory and playable hot clips. Save the returned `DatabaseBudgetPlan` as `plan`, then call `build_database(&entries, &plan.config)` to pack and certify the bank. Budget separately for cached `PBCK` pages.

---

## Measured Performance & Compression

### v0.2 decode and integration

Paired Criterion measurements on the same 65-joint humanoid (120 frames at 30 Hz) show the change in decode time. The single-joint test queries constant joint 37.

| Benchmark | Before | v0.2 | Change |
|---|---:|---:|---:|
| `sample_pose_random_scrub` | 520.4 ns | **463.6 ns** | -10.9% |
| `sample_pose_sequential` | 515.3 ns | **475.8 ns** | -7.7% |
| `sample_joint_o1` | 11.92 ns | **10.88 ns** | -8.7% |

The [combined `prepose` + `afterpose` run](https://frankorz.com/prepose/guides/afterpose-integration/) exercised **1,144 characters**. A 600-tick replay produced **0-bit deviation** across `aarch64 NEON`, `x86_64 AVX2`, `wasm32 Scalar4` and `wasm32 Wasm128`.

### Streaming and GPU stress tests

[`large_db`](https://github.com/Latias94/prepose/blob/main/crates/prepose-bench/benches/large_db.rs) cooked, packed and certified **100,000 frames** (250 clips, 24 joints) in **1.693 s** (**59,060 frames/s**) with the default configuration. Dense clips occupied **15.53 MB**. The streaming bank used **7.43 MB** resident plus **181 cold pages**. Random pose sampling took **306.9 ns** at 0% simulated misses, **308.5 ns** at 25% and **321.4 ns** at 50%, excluding I/O.

[`gpu_stress`](https://github.com/Latias94/prepose/blob/main/gpu-verify/examples/gpu_stress.rs) measures median submit + wait time over nine runs. The combined columns include decode and BFSL FK in one submission. The last two columns time each stage separately.

| GPU and API | 1k combined | 10k combined | 50k combined | 50k decode | 50k BFSL FK |
|---|---:|---:|---:|---:|---:|
| Apple M4 Pro (Metal) | 0.756 ms | 0.845 ms | **3.484 ms** | 1.587 ms | 2.085 ms |
| NVIDIA GeForce RTX 4090 (Vulkan) | 0.166 ms | 0.261 ms | **0.843 ms** | 0.339 ms | 0.647 ms |

At **50,000 instances** with 24 joints each, the workload covers **1.2 million joints** and **231.6 MB** of SSBO storage. CPU comparisons at 12 sampled poses per crowd size, including segment boundaries and the loop seam, found maximum absolute skinning matrix error `< 1.3e-6`.

### Other Apple Silicon measurements (v0.1)

| Operation (65 joints) | Criterion Estimate | Notes |
|---|---:|---|
| `local_to_model_lod` (17 active joints, `0..=16`) | **165.5 ns** | Precompiled ancestor closure |
| `PoseBlender::blend_layers` (4 layers, NEON `Auto`) | **388.9 ns** | **8.5×** faster than `Scalar4` (0-bit deviation) |
| `sample_pose_writer` (direct AoS `[Transform]`) | **528.3 ns** | Zero intermediate `AoSoA<8>` copy |
| `sample_with_velocity` (pose + analytic velocities) | **618.8 ns** | Exact `f64`-diff linear & spatial angular velocity |
| `local_to_skinning_matrices` (full 65 joints) | **950.5 ns** | Full `Affine3A` FK + GPU `Mat4` palette |
| `local_to_dual_quats` (65 rigid joints) | **2.98 µs** | Signed quaternion continuity + rigidity check |

Cold-cache single-core crowd scaling (2.08 MB 16-clip full-TRS stress bank animating all 65 translations + all 64 non-root non-uniform scales at `0.01 mm`), WebGPU Metal compute, and offline `prepose-cook` throughput:

| Workload | Estimate | Notes |
|---|---:|---|
| 1,000 characters, full pipeline (`2× sample` + blend + 65j skinning) | **6.08 ms/frame** | **164.6 K chars/s** on 1 CPU core (full-TRS stress bank) |
| 2,000 characters, full pipeline (`2× sample` + blend + 65j skinning) | **12.29 ms/frame** | Full 2,000-char crowd under 60 FPS on 1 CPU core |
| 2,000 characters, far-LOD fast lane (`1× sample` + 17j LOD FK) | **4.81 ms/frame** | **416.0 K chars/s** on 1 CPU core |
| 1,000 instances (33,132 joints), WebGPU WGSL `pclip_decode` | **1.07 ms** | Apple M4 Pro Metal (`max err 5.96e-8` trans / `1.19e-7` rot) |
| 256 joints × 1,000 frames deep chain (`sample_pose` / skinning) | **2.55 µs / 3.93 µs** | Random-access scrub / full `Mat4` palette |
| `prepose-cook` 65j × 120f (serial → Rayon parallel) | **34.0 ms → 7.11 ms** | **4.78×** speedup, 100% byte-identical |

### 36-Clip Real-World Open-License C++ Shootout

Paired comparison against **ACL 2.2.99** & **ozz-animation 0.17.0** across **36 real-world mocap/glTF clips** (15 CMU BVH + 5 Khronos + CC0 `RobotExpressive`, 6.45 MB raw, 321,160 independent `f64` FK shell-error oracle samples):

| Engine (36 real clips, `0.1 mm` uniform target) | Total Bytes | Ratio | Random Median | Random P95 | Worst Max Error | `≤ 0.1 mm` Pass |
|---|---:|---:|---:|---:|---:|---:|
| **`prepose` uniform (safe Rust, deterministic)** | 573,760 | **11.24×** | **345.8 ns** | **381.6 ns** | **0.0899 mm** | **36/36 (100%)** |
| **ACL 2.2** (C++ `-O3`, NEON) | **523,829** | **12.31×** | **157.5 ns** | **204.7 ns** | 0.2391 mm | 33/36 (91.7%) |
| **ozz-animation** (C++ Release, scalar on ARM64) | 1,130,781 | 5.70× | 813.9 ns | 7,566.5 ns | 3.5161 mm | 0/36 (0%) |

On the 65-joint humanoid stress clip (`humanoid_65j_120f`), safe Rust `prepose` decodes sequentially in **474.0 ns** (`1.27×` of C++ unsafe-NEON ACL `371.9 ns`, `2.0×` faster than ozz `942.3 ns`) and beats ACL 2.2 on animated single-joint queries (**`28.7–28.9 ns`** vs. **`29.9 ns`**). See the full [C++ Shootout](https://frankorz.com/prepose/benchmarks/cpp-shootout/) and [`shootout/`](https://github.com/Latias94/prepose/blob/main/shootout/README.md) for per-clip breakdowns and reproduction scripts.

---

## Quick Start

Add `prepose`, `prepose-cook` (for offline tools), and `glam` `0.34`:

```rust
use glam::{Affine3A, Mat4, Quat, Vec3};
use prepose::{
    ClipBinding, ClipView, DefaultPoseSource, LocalPose, ScaleInheritance, SkeletonView, Transform,
    local_to_skinning_matrices, sample_time_from_seconds_f64,
};
use prepose_cook::{
    BonePrecisionPreset, CookConfig, PrecisionOutcome, RawClip, RawJointTrack,
    RawKeyframeTrack, RawSkeleton, compute_skeleton_hash, cook,
};

fn main() -> Result<(), Box<dyn core::error::Error>> {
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
        default_pose_source: DefaultPoseSource::SkeletonBindPose,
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
        skeleton_hash: compute_skeleton_hash(&skeleton),
    };
    let binding = ClipBinding::try_identity(&view, &sk)?;

    let t = sample_time_from_seconds_f64(view.header(), 0.42)?;
    let mut local = LocalPose::identity(3, false);
    view.sample_pose(t, binding.as_ref(), Some(rest_pose.as_ref()), &mut local.as_mut())?;
    assert_eq!(local.as_ref().translation(1), Vec3::Y * 0.5);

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
    Ok(())
}
```

---

## Runnable Examples

Four self-contained examples live in [`crates/prepose-cook/examples/`](https://github.com/Latias94/prepose/tree/main/crates/prepose-cook/examples):

```sh
# 1. Layered-precision cooking, certification, O(1) single-joint query & GPU skinning
cargo run -p prepose-cook --example basic_cook_and_skin

# 2. Multi-layer AoSoA<8> blending, base-pose additive cooking, SE(3) root motion & scalar curves
cargo run -p prepose-cook --example blend_and_root_motion

# 3. Cold/hot PDB0/PBCK streaming database with HotFallback -> FullResident promotion
cargo run -p prepose-cook --example streaming_database

# 4. Zero-staging-buffer PoseWriter handoff to afterpose, velocities & far-LOD partial FK
cargo run -p prepose-cook --example afterpose_handoff
```

---

## Verification & Quality Gates

```sh
# 1. Determinism hygiene, formatting, strict Clippy, and Rustdoc warnings
python3 -B scripts/check_determinism_hygiene.py
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --locked --workspace --no-deps --all-features

# 2. Full unit, doctest, zero-alloc, and 5-backend BLAKE3 parity test suite
cargo nextest run --locked --workspace --all-features
cargo test --locked --doc --workspace --all-features
cargo test --locked -p prepose --no-default-features

# 3. Bare embedded & WebAssembly (portable Scalar4 and +simd128 Wasm128) execution parity
cargo check --locked -p prepose --target thumbv7em-none-eabi --no-default-features
cargo build --locked -p prepose-bench --no-default-features --bin wasi_parity --target wasm32-wasip1 --release
node scripts/run_wasi_parity.mjs target/wasm32-wasip1/release/wasi_parity.wasm --expect-wide4 Scalar4
RUSTFLAGS="-C target-feature=+simd128" cargo build --locked -p prepose-bench --no-default-features --bin wasi_parity --target wasm32-wasip1 --release
node scripts/run_wasi_parity.mjs target/wasm32-wasip1/release/wasi_parity.wasm --expect-wide4 Wasm128

# 4. Criterion microbenchmarks, CPU crowds, streaming and GPU stress
cargo bench -p prepose-bench --bench pipeline
cargo bench -p prepose-bench --bench crowd
cargo bench -p prepose-bench --bench large_db
cargo run --release --manifest-path gpu-verify/Cargo.toml --example gpu_stress
```

See [`SCOPE.md`](https://github.com/Latias94/prepose/blob/main/SCOPE.md) for explicit non-goals, [`CONTRIBUTING.md`](https://github.com/Latias94/prepose/blob/main/CONTRIBUTING.md) for contributor & release checklists, and the [documentation site](https://frankorz.com/prepose/) for wire-format details and the live WebAssembly sandbox.

---

## Architecture & Acknowledgments

`prepose` is a clean-room pure-Rust design inspired by public formats, papers, and algorithmic insights from the open-source animation community, including:
- [**ACL v2**](https://github.com/nfrechette/acl) (MIT) — uniformly sampled segmented bitstreams, two-level range reduction, hierarchical virtual-shell FK error measurement, `OutputWriter` monomorphization, and tiered streaming databases
- [**ozz-animation**](https://github.com/guillaumeblanc/ozz-animation) (MIT) — wide SoA pose blending, per-joint masks, rest-pose weight completion, and `DirectionAndLength` root motion blending
- [**RTM**](https://github.com/nfrechette/rtm) (MIT) — SIMD quaternion bit-unpacking and cross-backend scalar/SIMD parity testing
- [**verim**](https://crates.io/crates/verim) — cross-ISA deterministic SIMD math backend powering `prepose`'s 5-backend bit-exact parity (`Scalar4 == SSE2 == AVX2 == NEON == Wasm128`)

---

## License

Dual-licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](https://github.com/Latias94/prepose/blob/main/LICENSE-APACHE) or <https://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](https://github.com/Latias94/prepose/blob/main/LICENSE-MIT) or <https://opensource.org/licenses/MIT>)

at your option.
