# Contributing to prepose

## Clean-room development

Write original implementations from public specifications, papers, and observable
behavior. Cite the source of algorithms and test data in your pull request.
Keep proprietary engine code, reverse-engineered source, restricted assets, and
confidential material out of the repository. Use small synthetic fixtures or
permissively licensed (MIT, Apache-2.0, CC0, or compatible CMU mocap) corpora
downloaded outside Git. Submit only work you can license under MIT or Apache-2.0.

## Determinism, zero-alloc, and portability

- Keep runtime and cooker code `#![forbid(unsafe_code)]`, free of `HashMap`/`HashSet`,
  and free of heap allocations on every `prepose` runtime hot path (`ClipView::parse`,
  `DatabaseView`, `sample_*`, `PoseBlender`, `validate_binding_ref`, `local_to_*`).
- Route sensitive floating-point and SIMD operations through `prepose::math` and
  `verim`. Never introduce transcendentals, FMA (`mul_add`), `recip`, or hardware
  approximate `rsqrt` into deterministic runtime paths.
- Keep `glam/scalar-math`, `glam/core-simd`, and `glam/libm` disabled in the core
  crates; the workspace uses `glam/nostd-libm` to keep `#![no_std]` builds clean
  without polluting host renderer SIMD alignment.
- Preserve MSRV **1.85** for `prepose` and `prepose-cook` (`#![no_std]` without
  `alloc` for `prepose` core), and MSRV **1.89** for `prepose-bench` and
  `prepose-sandbox`.
- Investigate any change to the 5-backend BLAKE3 golden digest
  (`1010187e21f547d1031e34286b44797b575619a9af9564ca1ea5ef961b49964f`) before
  updating `crates/prepose-bench/src/parity.rs`. Intentional changes must be
  verified bit-identical across Linux x86_64, Windows x86_64, Apple Silicon ARM64,
  and `wasm32-wasip1` (both portable `Scalar4` and `+simd128` `Wasm128`).

## Local verification

Use the stable Rust pin in `.github/actions/install-rust/action.yml` with
`rustfmt`, `clippy`, and the `wasm32-unknown-unknown`, `wasm32-wasip1`, and
`thumbv7em-none-eabi` targets. Install `cargo-nextest`, `cargo-deny`, `node`,
and `actionlint`. Run these checks from the repository root:

```sh
cargo fmt --all -- --check
python3 -B scripts/build_wasm_sandbox.py --self-test
python3 -B scripts/check_determinism_hygiene.py
python3 -B scripts/check_determinism_hygiene.py --self-test
python3 -B scripts/check_release_version.py check
python3 -B scripts/check_release_version.py --self-test
python3 -B scripts/fetch_corpora.py --self-test
python3 -B scripts/generate_fuzz_seeds.py --self-test
python3 -B shootout/run_shootout.py --self-test
node scripts/run_wasi_parity.mjs --self-test
cargo deny check
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo clippy --locked -p prepose --all-targets --no-default-features -- -D warnings
cargo clippy --locked -p prepose-cook --all-targets --no-default-features -- -D warnings
cargo nextest run --locked --profile ci --workspace --all-features
cargo test --locked -p prepose --no-default-features
cargo test --locked -p prepose-cook --no-default-features
cargo test --locked --doc --workspace --all-features
RUSTDOCFLAGS="-D warnings" cargo doc --locked --workspace --no-deps --all-features
RUSTDOCFLAGS="-D warnings" cargo doc --locked -p prepose --no-default-features --features alloc --no-deps
cargo check --locked -p prepose --target thumbv7em-none-eabi --no-default-features
cargo check --locked -p prepose --target wasm32-unknown-unknown --no-default-features --features alloc,bytemuck,serde
RUSTFLAGS="-C target-feature=+simd128" cargo check --locked -p prepose --target wasm32-unknown-unknown --no-default-features
cargo check --locked -p prepose-sandbox --lib --target wasm32-unknown-unknown
actionlint
```

To run the runnable examples:

```sh
cargo run -p prepose-cook --example basic_cook_and_skin
cargo run -p prepose-cook --example blend_and_root_motion
cargo run -p prepose-cook --example streaming_database
cargo run -p prepose-cook --example afterpose_handoff
```

Keep generated `.wasm` binaries, Astro `website/dist/` output, and downloaded
external mocap corpora out of Git.

## Release checklist

1. Ensure `verim` is pointed at its published crates.io version in root
   `Cargo.toml`, update `[workspace.package].version`, `[workspace.dependencies].prepose`,
   and `[workspace.dependencies].prepose-cook` together, refresh `Cargo.lock` (plus
   standalone `gpu-verify/Cargo.lock` and `shootout/rust-runner/Cargo.lock`), move release
   notes from `[Unreleased]` into `## [X.Y.Z]` in `CHANGELOG.md`, and run
   `python3 -B scripts/check_release_version.py check --tag vX.Y.Z` (tagged mode rejects
   local path overrides for external dependencies such as `verim`).
2. Run **Release crates** manually with `dry_run` enabled on the release commit.
   An empty tag rehearses `HEAD`; the read-only `verify` job packages both
   `prepose` and `prepose-cook` without entering the `crates-io` environment or
   requesting an OIDC token.
3. Protect the `crates-io` environment and release tags. For each publishable
   crate, configure a crates.io Trusted Publisher for `Latias94/prepose`,
   workflow `release-crates.yml`, environment `crates-io`. Only `publish-crates`
   grants `id-token: write`; never store long-lived crates.io tokens in CI.
4. For first-time publication of a new crate name, bootstrap it once from a
   clean checkout of the exact release commit (`prepose` first, wait for sparse
   index visibility, then `prepose-cook`), bind Trusted Publishing for each crate,
   and push the tag.
5. Push the `vX.Y.Z` tag at the verified commit and approve the `crates-io`
   environment. The workflow checks existing archive checksums and clean commit
   provenance (`.cargo_vcs_info.json`), publishes missing crates in order, and
   creates or publishes the GitHub release from `CHANGELOG.md`.
6. Verify crates.io versions, docs.rs builds, GitHub Pages deployment, and GitHub
   release notes. Never force-move a published tag.
