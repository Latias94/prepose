# WebGPU verification for pclip v0.1

This standalone workspace compiles the runtime's `shaders.rs` directly. It uses
`wgpu` and Naga 31 for verification only. Run from the repository root with a
Rust toolchain supported by the locked dependency graph (Rust 1.95 or newer;
`wgpu` itself targets 1.87+).

```sh
cargo fmt --manifest-path gpu-verify/Cargo.toml -- --check
cargo clippy --manifest-path gpu-verify/Cargo.toml --all-targets -- -D warnings
cargo test --manifest-path gpu-verify/Cargo.toml -- --nocapture
```

The Naga test always parses and validates both entry points and compares the
WGSL struct spans and member offsets against the Rust types. The compute test
prints a skip reason if no adapter is available. To require execution on a GPU
worker, run the following command. On macOS the test also checks for Metal.

```sh
PREPOSE_REQUIRE_GPU=1 cargo test --manifest-path gpu-verify/Cargo.toml -- --nocapture
```

## Buffer contract

Both kernels use group 0, entry point `main` and 64 threads along X. Validate
clips with `ClipView::parse`, check skeleton compatibility and concatenate the
original bytes at 16-byte boundaries. The pool uses little-endian words. The
kernels assume valid host parameters, adequate buffer sizes and disjoint writes.

| Binding | Decode | BFSL forward kinematics |
| --- | --- | --- |
| 0 | Clip pool | Same clip pool |
| 1 | `GpuDecodeInstance[]` | Decoded local transforms |
| 2 | Rest transforms | `u32` parents with root sentinel `65535` |
| 3 | Writable local transforms | Inverse bind matrices |
| 4 | | Writable model matrices |
| 5 | | Writable skin matrices |
| 6 | | Writable `vec4f` rotation scratch |
| 7 | | `GpuFkLevelParams` uniform |

1. Dispatch decode with `(ceil(max_joint_count / 64), instance_count, 1)`.
   Each row can reference a different clip. `clip_word_offset` points to the
   header in words, and both pose offsets count 48-byte `Transform` elements.
   Use nonempty clips and their exact joint counts. Identity clips can share a
   dummy rest transform. Bind-pose clips need a complete rest pose.
2. Group contiguous output poses by skeleton and schedule. Check that each
   non-root parent occurs in the preceding BFSL level. `ClipView` validates
   the permutation independently of the external parent array. Set
   `bfsl_word_offset` to `clip_word_offset + schedule.raw_location().1` in
   words. Use a distinct uniform per level and dispatch in order from zero
   through `max_depth` with `(ceil(level_count / 64), pose_count, 1)`.
3. Local, model, skin and scratch indices start at `pose_offset` and advance by
   the BFSL joint count per row. Parent IDs and inverse binds are shared by
   all rows. Matrices use column-major `mat4x4f`. With identity character root
   and palette space, each skin matrix is `model * inverse_bind`. Mode 0 uses
   full affine inheritance. Mode 1 preserves parent rotation independently of
   signed or collapsed scale axes and applies parent scale to child offsets.

## Coverage and tolerances

The tests cook five clips on three rigs. A looping 24-joint body exercises
segment constants. A 65-joint body crosses two rank boundaries and includes
nonuniform, zero and negative scales. A nine-joint rig supplies stripped
frames with STEP interpolation, raw float escapes at a half turn, and wide
quantized tracks. The tests inspect the encoded formats and schedule before
uploading the clip bytes unchanged.

Each clip is sampled at every frame with fractions `0`, `1`, `32768` and
`65535`, plus out-of-range times. Both inheritance modes are checked against
`ClipView::sample_pose` and `local_to_skinning_matrices`. Local components must
have absolute error below `1e-5` including quaternion signs. Every model and
skin matrix element must have error below `1e-4`. GPU arithmetic can round
differently from the CPU implementations.

The final 1,000-instance decode dispatch reports wall time from command buffer
completion and submission through the device wait. It excludes readback and
checks the resulting poses against the earlier dispatch. This is a smoke
measurement and includes host overhead.
