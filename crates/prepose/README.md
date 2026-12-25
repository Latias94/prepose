# prepose

Pure-Rust, `#![no_std]`, `#![forbid(unsafe_code)]`, cross-ISA bit-exact deterministic skeletal animation runtime: zero-copy `pclip` v0.1 validation, `PDB0`/`PBCK` cold/hot streaming databases, stateless `O(1)` decompression, wide-SIMD `AoSoA<8>` pose blending, cycle-aware SE(3) root motion, synchronized scalar/morph curves, embedded WebGPU WGSL compute shaders, and fast-path LOD forward kinematics / skinning / DQS.

[![CI](https://github.com/Latias94/prepose/actions/workflows/ci.yml/badge.svg)](https://github.com/Latias94/prepose/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/prepose.svg)](https://crates.io/crates/prepose)
[![docs.rs](https://docs.rs/prepose/badge.svg)](https://docs.rs/prepose)
[![Docs & Live Sandbox](https://img.shields.io/badge/docs%20%26%20sandbox-frankorz.com-0891b2.svg)](https://frankorz.com/prepose/)
[![MSRV: 1.85](https://img.shields.io/badge/MSRV-1.85-orange.svg)](https://frankorz.com/prepose/reference/crates-and-msrv/)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](https://github.com/Latias94/prepose/blob/main/LICENSE-MIT)

- **Zero hot-path allocations**: Every runtime operation (`ClipView::parse`, `DatabaseView`, `sample_*`, `PoseBlender`, `validate_binding_ref`, `local_to_*`) runs on caller-owned stack or arena slices (`#![no_std]` without `alloc`).
- **5-backend bit-exact determinism**: `Scalar4 == SSE2 == AVX2 == NEON == Wasm128` via [`verim`](https://crates.io/crates/verim) (zero FMA, zero transcendentals, exact IEEE-754 `div`/`sqrt`).
- **Cold/hot streaming (`PDB0`/`PBCK`)**: Page bulk transform segments on demand with automatic zero-alloc `HotFallback` when cold chunks are unmounted.
- **Normative WebGPU WGSL compute (`prepose::shaders`)**: Embedded `pclip_decode.wgsl` and `pclip_fk_bfsl.wgsl` verified against CPU output on native Metal and Vulkan GPUs (up to 50,000 instances / 1.2M joints).
- **Engine-agnostic & downstream-ready**: 48-byte `Transform` + `PoseWriter` sink for zero-staging-buffer handoff to downstream solvers such as [`afterpose`](https://github.com/Latias94/afterpose).

## Feature Flags

| Feature | Default | Description |
|---|:---:|---|
| `std` | Yes | Enables `alloc`, `glam/std`, and `verim/std`. |
| `alloc` | via `std` | Enables owning heap types (`LocalPose`, `AdditivePose`, `PoseAccumulator`, `ClipBinding::Mapped`, `CompiledLodMask::compile`). |
| `bytemuck` | No | Derives `Pod`/`Zeroable` on `Transform`, `TrBlock8`, `ScaleBlock8`, `BoundingSphere`, and `DualQuat`. |
| `serde` | No | Derives `Serialize`/`Deserialize` on value/config types (`Transform`, `SampleTime`, `RootTime`, `ValidationLimits`, `BoundingSphere`, `DualQuat`). |

See the [repository README](https://github.com/Latias94/prepose), runnable examples, and [documentation site](https://frankorz.com/prepose/) for guides and benchmarks.
