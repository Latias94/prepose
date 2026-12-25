# prepose-cook

Deterministic offline skeletal animation compressor, normalized V2 bit-rate optimizer, base-pose-aware additive cooker, `PDB0`/`PBCK` streaming database packer, and real-decode certifier targeting the [`prepose`](https://crates.io/crates/prepose) `pclip` v0.1 format.

[![CI](https://github.com/Latias94/prepose/actions/workflows/ci.yml/badge.svg)](https://github.com/Latias94/prepose/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/prepose-cook.svg)](https://crates.io/crates/prepose-cook)
[![docs.rs](https://docs.rs/prepose-cook/badge.svg)](https://docs.rs/prepose-cook)
[![Docs & Live Sandbox](https://img.shields.io/badge/docs%20%26%20sandbox-frankorz.com-0891b2.svg)](https://frankorz.com/prepose/)
[![MSRV: 1.85](https://img.shields.io/badge/MSRV-1.85-orange.svg)](https://frankorz.com/prepose/reference/crates-and-msrv/)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](https://github.com/Latias94/prepose/blob/main/LICENSE-MIT)

- **Pure in-memory input**: Zero DCC parser dependencies (`RawSkeleton` + `RawClip` accept uniform or sparse `Linear` / `Step` / `CubicSpline` tracks).
- [**Inspect the source**](https://frankorz.com/prepose/guides/cooking-and-precision/) with `diagnose_clip(&skeleton, &clip)`. The returned `AssetReport` lists `AssetDiagnostic` findings for hemisphere flips, negative scale axes, degenerate bones, static tails, non-unit quaternions and root velocity spikes before normalization.
- **Layered precision budgets**: `StandardLimb` (0.1 mm), `PrecisionContact` (0.01 mm for feet/pelvis), `SocketAttachment` (enlarged weapon/eye/camera shell), and `Cosmetic` (1.0 mm) evaluated under a continuous-sphere spectral error bound.
- **Base-pose-aware additive cooking**: `compute_additive_clip` and `RawClip::additive_base` (`RawAdditiveBase::Pose` / `Tracks`) optimize error on the composed `base ⊕ additive` model-space pose and certify real blending at weights `1.0` and `0.5`.
- [**Plan resident memory**](https://frankorz.com/prepose/guides/streaming-database/) with `plan_database_budget(&entries, &DatabaseBudget { max_resident_bytes })`. The `DatabaseBudgetPlan` predicts directory, resident and cold bytes plus page count. Use `build_database(&entries, &plan.config)` with the same inputs to pack the bank.
- **Cold/hot streaming banks**: `build_database` packs clip collections into a compact `PDB0` hot directory + streamable `PBCK` bulk pages with certified full-resident quality, per-clip diagnostics, and measured hot-fallback error reporting.
- **Real runtime certification**: Final bytes are validated and decoded through `prepose::ClipView::parse` and `prepose::local_to_model` before returning `PrecisionOutcome::Certified`.
- **Deterministic parallelism**: `rayon` (enabled by default) produces 100% byte-identical output to single-threaded builds (`--no-default-features`).

## v0.2.0 verification

The runtime uses [`verim`](https://crates.io/crates/verim) 0.2 for deterministic SIMD. Three [fuzz targets](https://github.com/Latias94/prepose/tree/main/fuzz/fuzz_targets) cover clip sampling (`parse_and_sample`), streaming (`parse_database_and_chunks`) and cooking (`cook_arbitrary_clip`).

| [Benchmark](https://frankorz.com/prepose/benchmarks/benchmarks/) | Measured result |
| --- | --- |
| Decode, 65 joints | Random sampling took **463.6 ns** (-10.9% from 520.4 ns), sequential sampling **475.8 ns** (-7.7% from 515.3 ns) and a constant joint query **10.88 ns** (-8.7% from 11.92 ns). |
| `large_db`, 100,000 frames (250 clips, 24 joints) | Cooking, packing and certification took **1.693 s** (**59,060 frames/s**). The default layout took **7.43 MB** resident plus **181 cold pages** for **15.53 MB** of dense clips. Random sampling took **306.9 ns** at 0% simulated misses, **308.5 ns** at 25% and **321.4 ns** at 50%. |
| [`gpu_stress`](https://frankorz.com/prepose/guides/webgpu-compute/), 50,000 instances (1.2 million joints) | Combined decode and BFSL FK took **3.484 ms** on Apple M4 Pro (Metal) and **0.843 ms** on NVIDIA GeForce RTX 4090 (Vulkan), measuring submit + wait. Maximum sampled skinning matrix error against CPU was `< 1.3e-6`. |

See the [repository README](https://github.com/Latias94/prepose), [`examples/`](https://github.com/Latias94/prepose/tree/main/crates/prepose-cook/examples), and [documentation site](https://frankorz.com/prepose/) for usage and tuning guides.
