# prepose-cook

Deterministic offline skeletal animation compressor, normalized V2 bit-rate optimizer, base-pose-aware additive cooker, `PDB0`/`PBCK` streaming database packer, and real-decode certifier targeting the [`prepose`](https://crates.io/crates/prepose) `pclip` v0.1 format.

[![CI](https://github.com/Latias94/prepose/actions/workflows/ci.yml/badge.svg)](https://github.com/Latias94/prepose/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/prepose-cook.svg)](https://crates.io/crates/prepose-cook)
[![docs.rs](https://docs.rs/prepose-cook/badge.svg)](https://docs.rs/prepose-cook)
[![Docs & Live Sandbox](https://img.shields.io/badge/docs%20%26%20sandbox-frankorz.com-0891b2.svg)](https://frankorz.com/prepose/)
[![MSRV: 1.85](https://img.shields.io/badge/MSRV-1.85-orange.svg)](https://frankorz.com/prepose/reference/crates-and-msrv/)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](https://github.com/Latias94/prepose/blob/main/LICENSE-MIT)

- **Pure in-memory input**: Zero DCC parser dependencies (`RawSkeleton` + `RawClip` accept uniform or sparse `Linear` / `Step` / `CubicSpline` tracks).
- **Layered precision budgets**: `StandardLimb` (0.1 mm), `PrecisionContact` (0.01 mm for feet/pelvis), `SocketAttachment` (enlarged weapon/eye/camera shell), and `Cosmetic` (1.0 mm) evaluated under a continuous-sphere spectral error bound.
- **Base-pose-aware additive cooking**: `compute_additive_clip` and `RawClip::additive_base` (`RawAdditiveBase::Pose` / `Tracks`) optimize error on the composed `base ⊕ additive` model-space pose and certify real blending at weights `1.0` and `0.5`.
- **Cold/hot streaming banks**: `build_database` packs clip collections into a compact `PDB0` hot directory + streamable `PBCK` bulk pages with certified full-resident quality, per-clip diagnostics, and measured hot-fallback error reporting.
- **Real runtime certification**: Final bytes are validated and decoded through `prepose::ClipView::parse` and `prepose::local_to_model` before returning `PrecisionOutcome::Certified`.
- **Deterministic parallelism**: `rayon` (enabled by default) produces 100% byte-identical output to single-threaded builds (`--no-default-features`).

See the [repository README](https://github.com/Latias94/prepose), [`examples/`](https://github.com/Latias94/prepose/tree/main/crates/prepose-cook/examples), and [documentation site](https://frankorz.com/prepose/) for usage and tuning guides.
