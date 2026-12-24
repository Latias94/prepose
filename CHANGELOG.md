# Changelog

All notable changes to `prepose` and `prepose-cook` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-24

### Added

- **`pclip` v0.1 wire format & zero-copy validator (`prepose`)**:
  - 16-byte-aligned little-endian `u32` word container (`VERSION_MAJOR = 0, VERSION_MINOR = 1`) with arbitrary 1-byte-aligned `ClipView::parse` / `parse_with_limits`, CRC32C checksum verification, strict untrusted-input bounds, subnormal/NaN rejection, and optional Section `[7]` TLV metadata (`BNDS` per-segment bounding spheres, `BFSL` BFS GPU FK schedules).
- **Stateless $O(1)$ decompression, velocities, root motion & scalar curves (`prepose`)**:
  - Exact rational `SampleTime` / `RootTime` clock conversions (`sample_time_from_ticks`, `sample_time_from_seconds_f64`, `root_time_from_ticks`, `root_time_from_seconds_f64`) and sparse `resident_mask` lookup.
  - Linear-cursor `sample_pose`, compile-time monomorphized `PoseWriter` (`sample_pose_writer`), $O(1)$ single-joint `sample_joint`, and exact analytic / smoothed parent-frame velocities (`sample_with_velocity`, `sample_smoothed_velocity`).
  - Cycle-aware `f64`-precision SE(3) root motion (`sample_root`, `sample_root_delta`) supporting single-frame loops, backward deltas, and large multi-cycle spans without drift or cancellation.
  - Self-contained Section `[6]` scalar / morph / IK curves (`Linear`, `Step`, `Mixed`).
- **5-backend bit-exact `AoSoA<8>` pose blending & fast-path FK (`prepose`)**:
  - Split `TrBlock8` (224 B) + optional `ScaleBlock8` (96 B) storage with `ScaleFlag` tracking and zero-allocation borrowed views (`LocalPoseRef`, `LocalPoseMut`, `PoseAccumulatorMut`).
  - Validated `ClipBinding` (`Identity` / `Mapped` with `MissingJointPolicy` coverage masks and zero-alloc `validate_binding_ref`).
  - Bit-exact `Scalar4 == SSE2 == AVX2 == NEON == Wasm128` `PoseBlender` (streaming & batch, lazy scale/partial backfill, threshold rest completion, local/subtractive/mesh-space additive layers, and overflow-safe `blend_root_motion`).
  - Fast-path `local_to_model`, `CompiledLodMask` + `local_to_model_lod`, mapped `Mat4`/`Affine3A` skinning palettes (`FullAffine` & `IgnoreParentScale`), and rigid `DualQuat` export (`local_to_dual_quats`).
- **Offline compressor & normalized V2 bit-rate optimizer (`prepose-cook`)**:
  - `RawSkeleton` / `RawClip` canonicalization (`Uniform` & `Sparse` `Linear`/`Step`/`CubicSpline` with authored quaternion sign preservation), sign-preserving `scale_floor`, layered precision presets (`StandardLimb`, `PrecisionContact`, `SocketAttachment`, `Cosmetic`), continuous-sphere spectral error bounds, Per-Segment Drop-Largest + 4-component physical XYZW clip ranges, runtime-verified outward `UNORM8` containment, leaves-to-root V2 bit-rate search with plateau lookahead and backward bit reclamation, optional frame stripping, resource budgets (`max_working_bytes`, `max_output_bytes`), deterministic `rayon` parallelism, conservative `BNDS` & `BFSL` TLV generation, and real runtime `ClipView` + `local_to_model` certification.
- **Verification, documentation & browser playground**:
  - Counting global-allocator zero-alloc gate, cross-OS 5-backend BLAKE3 golden hash parity test, `proptest` untrusted-input & mutation fuzzing, Criterion benchmarks, GitHub Actions CI + OIDC release pipeline, and Astro Starlight docs with an interactive WebAssembly sandbox.
