# `prepose` Repository Contract

## Mission & Architecture
`prepose` is a pure-Rust, `#![no_std]`, `#![forbid(unsafe_code)]`, engine-agnostic skeletal animation frontend (`pclip` v0.1 wire format, stateless O(1) random-access decompressor, wide-SIMD `AoSoA<8>` pose blending, root motion, synchronized scalar curves, and fast-path FK/skinning) paired with the offline compiler `prepose-cook`.

### Workspace Map
- `crates/prepose` (`#![no_std]`, alloc-free hot path via borrowed views, MSRV `1.85`): wire format constants (`format.rs`), deterministic arithmetic & `verim` SIMD wrappers (`math.rs`), `AoSoA<8>` (`TrBlock8` + optional `ScaleBlock8`) pose types (`types.rs`, `pose.rs`), time & sparse mask lookup (`time.rs`), validator (`wire.rs`), decompressor (`decode.rs`), root motion (`root_motion.rs`), scalar curves (`scalar_curves.rs`), binding (`binding.rs`), blender (`blend.rs`), and fast-path FK/skinning/DQS (`fk.rs`).
- `crates/prepose-cook` (`std`, optional `rayon`, MSRV `1.85`): offline source canonicalization, uniform resampling, root motion extraction, layered precision presets, `scale_floor` propagation, Per-Segment Drop-Largest + 4-component physical XYZW clip range, normalized V2 bit-rate optimizer, real-decode certification, optional `BNDS`/`BFSL` TLV emission, and `pclip` v0.1 packer.
- `crates/prepose-bench` (`publish = false`): integration tests, counting zero-alloc tests, 5-backend BLAKE3 parity tests, malformed-input fuzzing, and Criterion benchmarks.
- `crates/verim` (`exclude`d temporary vendored mirror of `verim 0.1.0`): **never edit `crates/verim/src/*`**; swap to crates.io `verim = "0.1"` before publishing `prepose`.

## Mandatory Invariants
1. **Zero `unsafe` in `prepose` and `prepose-cook`**: `#![forbid(unsafe_code)]` is workspace-enforced. All hardware SIMD intrinsics live solely inside `verim`.
2. **Bit-Exact 5-Backend Determinism (`Scalar4 == Sse2 == Avx2 == Neon == Wasm128`)**:
   - Route all `sqrt`, dot products, Hamilton products, LERP/NLERP, and affine math through `prepose::math` (`clippy.toml` enforces `disallowed_methods = "deny"`).
   - Zero FMA, zero approximate `rsqrt`, zero transcendentals in `prepose` runtime.
   - Never flush normal floats at `1e-20` inside blend accumulators; reject/canonicalize subnormals (`|x| < 2^-120`) and non-finite inputs at `ClipView::parse` time.
   - Never call `DeterministicFpGuard` inside hot loops; hosts scope it once per simulation tick / worker thread.
3. **No `glam` Feature Pollution**: `glam` uses `default-features = false, features = ["nostd-libm"]` so `std` hosts keep native SIMD without `libm` pollution and `no_std` builds compile cleanly.
4. **Wire Format Discipline (`pclip` v0.1, `VERSION_MAJOR = 0, VERSION_MINOR = 1`)**:
   - 100% little-endian `u32` word addressing (`total_words % 4 == 0`), LSB-first dual-`u32` bit extraction, arbitrary 1-byte-aligned `&[u8]` support.
   - Single-segment clips omit segment ranges (`range_words_offset == 0`); multi-segment clips use fixed-stride `2k` byte slots (`k=3` for R/T/3D-S, `k=1` for uniform S) with canonical zero slots for `width = 30/31`.
   - Animated rotation clip ranges are 8 `f32` (`min[4], extent[4]`) indexed by physical XYZW axes.
   - Drop-Largest ALWAYS flips `q -> -q` when `q[dropped] < 0` before range calculation and packing.
5. **Untrusted Input Safety**: `ClipView::parse` / `parse_with_limits` validates all counts, offsets, rank checkpoints, exact prefix sums, `resident_mask` endpoints (`bit 0` & `bit (frame_count - 1)`), reserved bits, finite ranges/constants, and subnormal bounds using checked `u64`/`usize` arithmetic. Subsequent `sample_*` calls must never panic and never return `NaN`.
6. **Public Repo Hygiene**: All code, docs, comments, and commits are English. Keep working research notes outside the repository. Only MIT/Apache/CC0/CMU-compatible fixtures may live in the repo.

## Verification Commands
```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo nextest run --workspace --all-features
cargo check -p prepose --no-default-features
cargo check -p prepose --no-default-features --features alloc
cargo check -p prepose --target wasm32-unknown-unknown --no-default-features
RUSTFLAGS="-C target-feature=+simd128" cargo check -p prepose --target wasm32-unknown-unknown --no-default-features
```
