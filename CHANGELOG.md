# Changelog

All notable changes to `prepose` and `prepose-cook` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- Updated `verim` to `0.4.4` across `prepose`, `prepose-baozi`, `gpu-verify`, and `shootout/rust-runner` lockfiles (preserving MSRV `1.85` and the 0-bit five-backend cross-ISA BLAKE3 parity digest), along with transitive lockfiles (`wasm-bindgen` `0.2.132`, `serde_json` `1.0.158`) and docs site `astro` `7.5.8`.

## [0.4.1] - 2026-12-30

### Changed

- Verified compatibility with `verim` `0.4.2` across `prepose`, `prepose-baozi`, `gpu-verify`, and `shootout/rust-runner` (preserving MSRV `1.85` and the 0-bit five-backend cross-ISA BLAKE3 parity digest).
- Normalized external dependency specifiers (`baozi = "0.4"` in `prepose-baozi`, `gltf = "1.4"`, `wasm-bindgen = "0.2"`) and refreshed workspace, companion tool, and docs site (`astro` `7.5.4`) lockfiles.

## [0.4.0] - 2026-12-27

### Changed

- Upgraded `verim` to `0.4.1` across `prepose` (maintaining 0-bit five-backend cross-ISA parity and MSRV `1.85`) and upgraded `prepose-baozi` to `baozi` `0.4` (breaking public dependency bump; keeps MSRV `1.97` and `glam` `0.34`).
- Documented the whole-scene `baozi::Scene::nodes_preorder()` DFS joint-indexing contract shared by `prepose-baozi` and `afterpose-baozi` in crate docs and the integration guide so hosts remap per-skin render palettes instead of building skin-local subset skeletons.

## [0.3.0] - 2026-12-25

### Changed

- Upgraded `verim` to `0.3.0` for cross-ISA deterministic SIMD math (`prepose::math` re-exports `SimdLevel`, `SimdMode`, and `DeterministicFpGuard`).
- Unified crates.io package pages for `prepose` and `prepose-cook` to render the repository root `README.md` with absolute links.

### Added

- Added standalone `prepose-baozi` crate (`crates/prepose-baozi`, MSRV `1.97`, excluded from the root workspace so `prepose` and `prepose-cook` remain `#![no_std]` and MSRV `1.85`) bridging `baozi` `0.3.1` scenes to `(RawSkeleton, Vec<RawClip>)` with animation-only conditioning (`NormalizeVrm`, `SanitizeAnimations::for_character`, `BakeEulerRotations::with_approximate_extrapolation`), meter-unit normalization, strict/lossy matrix TRS extraction, quaternion and clock hygiene, morph/marker preservation, and `prepose`-side root-motion extraction.

## [0.2.0] - 2026-12-25

### Added

- Added `prepose_cook::diagnose_clip` and `diagnose_clip_with_velocity_threshold` to report hemisphere flips, negative scale axes, degenerate bones, static tails, non-unit quaternions and root velocity spikes through `AssetReport`, `AssetDiagnostic` and `AssetDiagnosticKind`.
- Added `prepose_cook::plan_database_budget` to select a `PDB0` anchor stride and `PBCK` page size under a `DatabaseBudget` and return predicted sizes in `DatabaseBudgetPlan`.
- Added the `large_db` benchmark for 100,000 frames across 250 clips, including cook, pack and certification time and random sampling at 0%, 25% and 50% simulated misses.
- Added the `gpu_stress` example to measure decode and BFSL FK for up to 50,000 instances on Metal and Vulkan and compare sampled results against CPU output.
- Extended five-backend parity coverage with explicit `DatabaseView::with_simd_mode` checks for pose and velocity bits in `FullResident` and `HotFallback` modes.
- Added zero-allocation tests for `PDB0` and `PBCK` parsing, streaming sampling, page eviction and remounting across segment boundaries.
- Added `parse_database_and_chunks` and `cook_arbitrary_clip` alongside `parse_and_sample` in `fuzz/`.

### Changed

- Optimized bit extraction, SIMD rotation batches and pose-only scratch storage, reducing random pose decode time by 10.9%, sequential decode time by 7.7% and constant joint query time by 8.7% on the 65-joint benchmark.
- Upgraded `verim` to `0.2.0` for deterministic SIMD math.

## [0.1.0] - 2026-12-25

### Added

- `prepose`: Added zero-copy `pclip` v0.1 validation (`ClipView::parse`, `ClipView::parse_with_limits`) over arbitrary 1-byte-aligned buffers with 16-byte-aligned `u32` word layout, CRC32C verification, strict untrusted-input bounds, subnormal/NaN rejection, and optional `BNDS` bounding-sphere and `BFSL` GPU FK metadata views.
- `prepose`: Added stateless `O(1)` random-access decompression (`sample_pose`, monomorphized `PoseWriter` sink `sample_pose_writer`, single-joint `sample_joint`, and analytic/smoothed parent-frame velocities `sample_with_velocity` / `sample_smoothed_velocity`) with exact rational `SampleTime` / `RootTime` clock conversions and sparse `resident_mask` lookup.
- `prepose`: Added 5-backend cross-ISA bit-exact `AoSoA<8>` pose blending (`PoseBlender` streaming and batch APIs, split `TrBlock8` + optional `ScaleBlock8` storage, `ClipBinding` `Identity`/`Mapped` coverage masks, threshold rest completion, local/subtractive/mesh-space additive layers, and `blend_root_motion`) with 0-bit parity across `Scalar4`, `SSE2`, `AVX2`, `NEON`, and `Wasm128` (`DeterministicFpGuard`, zero heap allocations on all hot paths, `#![no_std]` and `#![forbid(unsafe_code)]`, MSRV 1.85).
- `prepose`: Added cycle-aware `f64`-precision SE(3) root motion (`sample_root`, `sample_root_delta`), synchronized Section `[6]` scalar/morph/IK curves (`sample_scalars`, `sample_scalar`), fast-path full/LOD forward kinematics (`local_to_model`, `CompiledLodMask`, `local_to_model_lod`), mapped GPU `Mat4`/`Affine3A` skinning palettes (`FullAffine` and `IgnoreParentScale`), and rigid `DualQuat` export (`local_to_dual_quats`).
- `prepose`: Added `#![no_std]` zero-alloc cold/hot tiered streaming database support (`DatabaseView`, `BulkChunkView`, `ChunkProvider`, `SampleTier`, `BulkTier`, `DatabaseLimits`) for `PDB0` directories and independently loadable `PBCK` bulk transform pages with automatic `HotFallback` degradation when cold pages are not resident.
- `prepose`: Added embedded normative WebGPU WGSL compute kernels (`prepose::shaders`, `pclip_decode.wgsl` and `pclip_fk_bfsl.wgsl`) for direct Mega-SSBO decompression and `BFSL` depth-bucketed GPU forward kinematics, accompanied by the standalone `gpu-verify` native GPU validation suite.
- `prepose-cook`: Added deterministic offline animation compression (`cook`, `cook_clip`), pure in-memory `RawSkeleton`/`RawClip` canonicalization (`Uniform` and `Sparse` `Linear`/`Step`/`CubicSpline`), layered physical bone precision presets (`PrecisionContact`, `StandardLimb`, `SocketAttachment`, `Cosmetic`), continuous-sphere spectral error bounds, normalized V2 bit-rate optimization with surgical subtree tightening, optional frame stripping, resource budgets, real runtime `ClipView` + `local_to_model` certification, and byte-identical serial vs. `rayon` execution.
- `prepose-cook`: Added base-pose-aware additive cooking (`compute_additive_clip`, `RawAdditiveBase::Pose`, `RawAdditiveBase::Tracks`, `RawClip::additive_base`) optimizing composed `base + additive` model-space error and certifying real runtime blending at weights `1.0` and `0.5`.
- `prepose-cook`: Added deterministic `PDB0`/`PBCK` streaming bank compilation (`build_database`, `DatabaseConfig`, `DatabaseReport`, `BulkChunkBlob`) with full-resident certification and measured hot-fallback error reporting, plus four runnable examples (`basic_cook_and_skin`, `blend_and_root_motion`, `streaming_database`, `afterpose_handoff`).
- Tooling & Docs: Added counting-allocator zero-alloc gates, `wasm32-wasip1` portable/`+simd128` 5-backend BLAKE3 parity verification, standalone `cargo-fuzz` targets, 36-clip real-world open-license C++ shootout (`prepose` vs. ACL 2.2 vs. ozz-animation vs. Raw TRS), Criterion single-character and cold-cache crowd benchmarks, and an Astro Starlight documentation site with a live WebAssembly sandbox.
