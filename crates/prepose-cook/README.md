# prepose-cook

Deterministic offline skeletal animation compressor, normalized V2 bit-rate optimizer, and real-decode certifier targeting the [`prepose`](https://crates.io/crates/prepose) `pclip` v0.1 binary container format.

- **Pure in-memory input**: Zero DCC parser dependencies (`RawSkeleton` + `RawClip` accept uniform or sparse `Linear` / `Step` / `CubicSpline` tracks).
- **Layered precision budgets**: `StandardLimb` (0.1 mm), `PrecisionContact` (0.01 mm for feet/pelvis), `SocketAttachment` (enlarged weapon/eye/camera shell), and `Cosmetic` (1.0 mm) evaluated under a continuous-sphere spectral error bound.
- **Real runtime certification**: Final output bytes are validated and decoded through `prepose::ClipView::parse` and `prepose::local_to_model` before returning `PrecisionOutcome::Certified`.
- **Deterministic parallelism**: `rayon` (enabled by default) produces byte-for-byte identical output to single-threaded builds (`--no-default-features`).

See the [repository README](https://github.com/Latias94/prepose) and [documentation](https://latias94.github.io/prepose/) for usage and tuning guides.
