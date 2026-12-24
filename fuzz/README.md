# `prepose` Fuzzing (`cargo-fuzz` / `libFuzzer`)

This standalone crate fuzzes `prepose::ClipView::parse_with_limits` and every runtime decode path (`sample_pose`, `sample_joint`, `sample_with_velocity`, `sample_smoothed_velocity`, `sample_root_delta`, `sample_scalars`, `bounding_spheres`, `bfs_schedule`) against arbitrary untrusted byte streams.

## Invariants Verified
1. **Zero panics / zero out-of-bounds** on any input byte slice (`#![forbid(unsafe_code)]`).
2. **Zero `NaN` / `Inf` outputs** from any container that passes `ClipView::parse_with_limits`.
3. **Subnormal & limit defense**: `ValidationLimits` bounds memory and work deterministically before decoding.

## Running Locally

Requires `nightly` Rust and `cargo-fuzz` (`cargo install cargo-fuzz`):

```sh
# 1. Optional: generate valid `.pclip` seed files into a corpus directory
python3 scripts/generate_fuzz_seeds.py --out-dir fuzz/corpus/parse_and_sample

# 2. Run libFuzzer for 60 seconds
cargo +nightly fuzz run parse_and_sample -- -max_total_time=60
```

Because `fuzz/` defines its own `[workspace]`, it never adds `libfuzzer-sys` to the main `prepose` workspace or `Cargo.lock`.
