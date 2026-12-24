# prepose

Pure-Rust, `#![no_std]`, `#![forbid(unsafe_code)]`, cross-ISA bit-exact deterministic skeletal animation runtime: zero-copy `pclip` v0.1 validation, stateless $O(1)$ decompression, wide-SIMD `AoSoA<8>` pose blending, cycle-aware SE(3) root motion, synchronized scalar/morph curves, and fast-path LOD forward kinematics / skinning / DQS.

- **Zero hot-path allocations**: Every runtime operation (`ClipView::parse`, `sample_*`, `PoseBlender`, `validate_binding_ref`, `local_to_*`) runs on caller-owned stack or arena slices (`#![no_std]` without `alloc`).
- **5-backend bit-exact determinism**: `Scalar4 == SSE2 == AVX2 == NEON == Wasm128` (zero FMA, zero transcendentals, exact IEEE-754 `div`/`sqrt`).
- **Engine-agnostic & downstream-ready**: 48-byte `Transform` + `PoseWriter` sink for zero-staging-buffer handoff to downstream solvers such as [`afterpose`](https://github.com/Latias94/afterpose).

## Feature Flags

| Feature | Default | Description |
|---|---:|---|
| `std` | Yes | Enables `alloc`, `glam/std`, and `verim/std`. |
| `alloc` | via `std` | Enables owning heap types (`LocalPose`, `AdditivePose`, `PoseAccumulator`, `ClipBinding::Mapped`, `CompiledLodMask::compile`). |
| `bytemuck` | No | Derives `Pod`/`Zeroable` on `Transform`, `TrBlock8`, `ScaleBlock8`, `BoundingSphere`, and `DualQuat`. |
| `serde` | No | Derives `Serialize`/`Deserialize` on value/config types (`Transform`, `SampleTime`, `RootTime`, `ValidationLimits`, `BoundingSphere`, `DualQuat`). |

See the [repository README](https://github.com/Latias94/prepose) and [documentation](https://latias94.github.io/prepose/) for examples and benchmarks.
