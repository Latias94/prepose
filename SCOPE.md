# `prepose` Scope & Architectural Constitution

`prepose` is a focused, stateless, deterministic **upstream skeletal animation data & kernel library**. Keeping its scope sharp guarantees minimal dependency trees, `#![no_std]` / `no_alloc` portability, WebGPU Mega-SSBO alignment, and zero engine lock-in.

## In Scope

1. **Zero-Copy `pclip` Wire Format & Untrusted Validator (`prepose`)**
   - 16-byte-aligned little-endian `u32` word layout with arbitrary 1-byte-aligned `&[u8]` parsing.
   - Strict `ValidationLimits` (byte size, joint/scalar/frame/segment caps, CRC32C, subnormal & NaN rejection).
   - Optional Section `[7]` TLV metadata (`BNDS` per-segment object-space bounding spheres, `BFSL` BFS depth-bucketed GPU FK schedule, plus forward-compatible unknown tag skipping).
2. **Stateless Random-Access Decompression (`prepose`)**
   - Exact rational `SampleTime` / `RootTime` clock conversions and `O(1)` sparse `resident_mask` time seeking.
   - Linear-cursor `O(joints)` `AoSoA<8>` (`TrBlock8` + optional `ScaleBlock8`) pose decoding, compile-time monomorphized `PoseWriter` sinks, `O(1)` single-joint `ClipView::sample_joint`, exact analytic parent-frame velocities (`sample_with_velocity`), and central finite-difference smoothed velocities (`sample_smoothed_velocity`).
   - Cycle-aware high-precision `f64` SE(3) Root Motion and self-contained Scalar / Morph / IK curves (`Linear`, `Step`, `Mixed`).
3. **5-Backend Cross-ISA Bit-Exact Wide-SIMD Blending (`prepose`)**
   - `Scalar4 == SSE2 == AVX2 == NEON == Wasm128` bit-identical `PoseBlender` (streaming & batch), `ClipBinding` partial/reordered track mapping + coverage masks, threshold rest-pose completion, local & mesh-space additive/subtractive layers, and `blend_root_motion`.
4. **Fast-Path LOD Forward Kinematics & Skinning Export (`prepose`)**
   - `FullAffine` and Maya `segmentScaleCompensate` (`IgnoreParentScale`), `CompiledLodMask` ancestor closures, mapped GPU `Mat4` / `Affine3A` palettes, and rigid `DualQuat` skinning export.
5. **Offline Compression & Real-Decode Certification (`prepose-cook`)**
   - In-memory `RawSkeleton` / `RawClip` canonicalization (`LINEAR`, `STEP`, `CUBICSPLINE` Hermite with authored quaternion sign preservation), sign-preserving `scale_floor`, layered precision presets, Per-Segment Drop-Largest + 4-component physical XYZW clip ranges, leaves-to-root normalized V2 bit-rate optimization, optional `rayon` deterministic parallelism, and real runtime `ClipView` + `local_to_model` certification.

## Explicit Non-Goals (Out of Scope)

- **No DCC / Asset File Parsers**: Core `prepose` and `prepose-cook` will never depend on `gltf`, `ufbx`, FBX, VRM, or Collada parsers. Asset importers live in host toolchains and feed pure Rust slices into `prepose-cook`.
- **No Stateful Animation Players, State Machines, or Blend Graphs**: `prepose` holds zero playback cursors, transition timers, timeline event dispatchers, or ECS components. Playback orchestration belongs to the host engine.
- **No Runtime Spline Evaluation**: All Hermite/Bezier/cubic spline curves are evaluated offline during uniform resampling in `prepose-cook`.
- **No Downstream Spatial Solvers**: Two-bone/FABRIK/CCD IK, inertialization, foot-planting, look-at, spring bone physics, and motion matching search belong downstream in [`afterpose`](https://github.com/Latias94/afterpose).
- **No Runtime Serialization Frameworks in `ClipView`**: Mounting a `.pclip` clip never depends on `serde`, `rkyv`, or heap allocation (`serde` is strictly an opt-in convenience feature for small config/value structs like `SampleTime` and `Transform`).
- **No `unsafe` Code in `prepose` or `prepose-cook`**: `#![forbid(unsafe_code)]` is enforced across both published crates. Hardware SIMD intrinsics are isolated inside the deterministic SIMD leaf crate (`verim`).
