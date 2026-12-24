# Animation codec shootout

Compare prepose, ACL 2.2, ozz-animation and dense float TRS on the same source bytes. Each clip has five rows because prepose also runs with layered precision. Compare size, cook time, runtime and measured distortion together. The three uniform configurations request 0.1 mm, but each library interprets its budget differently.

## Reproduce

Use Python 3.9+, Cargo with a stable Rust 2024 toolchain, CMake 3.30+ and a C++17 compiler. Supply three existing source checkouts. The tested revisions are listed below. ACL and RTM use the `vqvf` APIs in these development snapshots. Older release tags may have different interfaces.

| Dependency | Version | Tested Git revision |
|---|---|---|
| ACL | 2.2.99 | `a029bc34fb41cf47ec155b2007a07c58b361e1b4` |
| RTM | 2.4.99 | `f3554f25419ff61c89ac7586263d1cce2de302d7` |
| ozz-animation | 0.17.0 | `744eb9d99f606eda849acb0b1204f7a3dc20bca1` |

From the repository root, set `ACL_DIR`, `RTM_DIR`, `OZZ_DIR` and `BUILD_DIR` to the three checkout roots and a separate writable build directory. Run the following commands.

```sh
python3 -B shootout/run_shootout.py --self-test
python3 -B shootout/run_shootout.py \
  --acl-dir "$ACL_DIR" --rtm-dir "$RTM_DIR" --ozz-dir "$OZZ_DIR" \
  --build-dir "$BUILD_DIR" \
  --out-json "$BUILD_DIR/shootout.json" --out-md "$BUILD_DIR/shootout.md"
```

The first command needs only Python. Directory flags override the three dependency environment variables. Omitting `--build-dir` creates a fresh directory in the system temporary directory. Both reports default to the filenames above under the build directory. The script prints their locations and keeps the intermediate files for inspection. Use a dedicated directory per checkout and toolchain. Remove that directory after retaining the reports you need.

The driver builds the standalone Rust package with `--release --locked` in `rust-target` and the native executable with CMake Release in `cpp-build`. CMake reads ACL and RTM headers directly and builds the three ozz libraries under `cpp-build/ozz_build`. GCC and Clang use `-O3 -fno-fast-math -ffp-contract=off`. MSVC uses `/O2 /fp:precise`. The driver preserves the host Rust compiler wrapper. No dependency checkout needs write access.

For a quick smoke test, append `--trials 3 --cook-trials 1`. For a comparison, keep the defaults or increase both odd counts. Run on an idle host with stable power settings. Record the CPU model, power policy and any custom toolchain flags alongside results. The JSON records the host OS and architecture, toolchains, Git revisions when available, SHA-256 of each exported clip, ozz SIMD implementation, Rayon worker count and trial counts. Check the SIMD field before comparing machines. The tested ozz revision uses its scalar reference backend on Apple Silicon. The harness measures the host's normal release build of prepose and does not run cross-ISA determinism tests.

## Source motion

All motion is procedural and sampled at 30 Hz. The Rust exporter writes each clip once. Both runners read that file, including the rest translations, shell radii and every local key. Platform math functions used during generation can vary slightly across hosts. Compare clip digests or reuse exported bytes with the individual commands below to hold inputs fixed.

| Clip | Motion |
|---|---|
| `locomotion_24j_90f` | Three walking strides with two-link leg IK, planted feet during stance, a short swing recovery, opposing arms and six distal joints at rest. |
| `humanoid_65j_120f` | The `prepose-bench` parent topology with pelvis, four spine/head joints, four-joint limbs and distal chains. A glance and a reach overlay the walking cycle. |
| `crowd_128j_64f` | A slower gait, dense cloth and face chains, facial pulses with nonuniform scale and 51 constant or default joints. |
| `mocap_agile_65j_180f` | Synthetic combat motion with half-turns at the hips and shoulders, directional changes, short impact spikes and seeded per-frame angular and positional jitter. |

### Binary exchange

All fields are little-endian, with no padding or trailing data. Floats are IEEE 754 binary32. A TRS record is exactly 40 bytes in `tx ty tz qx qy qz qw sx sy sz` order. Translation is in meters, rotation is a unit quaternion in XYZW order and scale is dimensionless. Arrays are stored in the listed order, with the last index varying fastest.

| `.sclip` field | Type |
|---|---|
| magic | ASCII `SCLP` |
| version | `u32` equal to 1 |
| joint count J, frame count F | two `u32` |
| sample rate | `f32` |
| looping | `u32`, 0 for clamp, 1 for wrap. This suite accepts only 0. |
| parents | `i32[J]`, root 0 has parent −1, each other parent precedes its child |
| shell radii | `f32[J]` in meters |
| rest pose | `TRS[J]` in canonical parent space |
| frames | `TRS[F][J]` in canonical parent space |

`<clip>.<engine>.spose` contains `u32 sample_count`, `u32 joint_count` and `TRS[sample_count][joint_count]` in canonical local order. Engine IDs are `raw_trs`, `prepose_uniform`, `prepose_layered`, `acl` and `ozz`. There are `2F − 1` samples. Sample `i` represents `i / (2 × rate)` seconds, including both endpoints and every half-frame. A 90-key stride sequence covers three nominal seconds and has a last key at `89 / 30` seconds. No engine samples a wrap seam.

### Independent error measurement

The Rust oracle builds its own double-precision reference from `.sclip`. Translation and scale use linear interpolation. Rotation uses shortest-arc normalized linear interpolation. Both reference and decoded quaternions are normalized in double precision before composing full affine matrices down the hierarchy. No codec's FK output or certification statistics enter the error calculation.

For each joint and sample, transform the six local points `±rX`, `±rY`, `±rZ` through both model matrices. Keep the largest Euclidean distance in millimeters. This probes six directions and can underestimate the continuous sphere maximum. Report the maximum and nearest-rank P99 across all `J × (2F − 1)` values. Contact maximum uses ankles and toes 7, 8, 11 and 12 at every sample, including swing. Raw TRS can show small nonzero errors from float interpolation. The oracle covers decoded poses only. Blend and FK jobs are timed separately.

## Configuration and timing

- **prepose** uses `SkeletonBindPose`, explicit `bone_shell_radii`, uniform source channels and the default cook policy including bounds and certification. StandardLimb requests 0.1 mm. The extra layered run requests 0.01 mm on the pelvis and contacts, 1 mm on joints 21 and up and 0.1 mm elsewhere. Radii stay fixed. Serial timing uses one Rayon worker. A separate default pool measures parallel cooking. Pool creation and dispatch are outside the timer. The driver requires byte identity between the two cooks.
- **ACL** uses `get_default_compression_settings()`, per-track precision `0.0001f`, canonical parents, shell distances and bind transforms. Variable default subtracks restore the same bind pose on decode. Sampling uses `seek` with no rounding. `decompress_track` targets canonical joint 37. Full FK multiplies local RTM affine matrices in parent order.
- **ozz** uses `AnimationOptimizer` with per-joint `Setting(0.0001f, radius)` followed by `AnimationBuilder`. The driver recovers the DFS permutation from joint names, checks parents and applies the map to keys, radii and decoded SoA lanes. The optimizer tolerance governs key reduction. Runtime packing also quantizes keys, including half-float translations and scales. The driver reuses one `SamplingJob::Context` across seeks and clamps time divided by the last key time to `[0, 1]`.
- **Raw TRS** stores ten contiguous floats per joint per frame. Integer sampling reads the exact key. Fractional sampling uses float LERP and shortest-arc NLERP with prepose's deterministic arithmetic helpers. The baseline implements direct indexing, weighted quaternion accumulation with hemisphere correction and an affine FK loop. There is no compression stage.

Size divides raw payload bytes (`40 × J × F`) by each clip's bytes. The denominator is the complete pclip, ACL `get_size()`, ozz resident `Animation::size()` or the dense raw payload. Exclude shared skeletons, exchange headers, scratch buffers, cursor contexts and output poses. The ozz number estimates memory and is not a serialized archive size.

Each cook starts from prepared native source tracks. Skeleton construction, fixture import and file I/O are outside timing. Each driver warms up once, then reports the median of three individual cooks. Runtime tests use one warmup batch and the median of 21 timed batches of 1,024 operations each, divided by 1,024. Both use monotonic clocks and preallocated native output buffers with optimization barriers. Native layouts differ. No dump conversions run in the timed loops.

1. Sequential decode visits integer frames starting at zero and repeats from zero after the last key.
2. Random decode uses a precomputed schedule. Reset SplitMix64 to `0xDEADBEEF` for each clip. Draw one word per timestamp and take `word % ((F − 1) × 65536)` in units of 1/65536 frame. Rust uses these ticks directly, ACL receives float seconds and ozz receives a normalized ratio. Float time conversions can introduce small rounding differences. The report checks that both drivers produce the same rolling checksum over the 1,024 integer ticks.
3. Joint 37 uses the same random times. It is unavailable on the 24-joint rig and in ozz.
4. Four-layer blend uses the first four random poses decoded before timing and weights `[0.4, 0.3, 0.2, 0.1]`. prepose calls `PoseBlender::blend_layers`, ozz runs `BlendingJob` and ACL has no blender.
5. Random decode plus FK includes sampling and all model matrices. prepose runs `local_to_model` with `FullAffine`, ACL uses RTM, and ozz runs `LocalToModelJob` in native DFS order.

## Inspect individual stages

After building, the following POSIX commands replay the pipeline. On Windows add `.exe` to executable names. For a Rust-only check omit the native command and use a fresh dumps directory. The standalone oracle accepts missing C++ dumps for this check. The Python report requires all 20 rows, valid timing fields and matching joint-sample counts.

```sh
rust="$BUILD_DIR/rust-target/release/shootout-rust"
cpp="$BUILD_DIR/cpp-build/shootout_cpp"
clips="$BUILD_DIR/clips"
dumps="$BUILD_DIR/dumps"
"$rust" export --out-dir "$clips"
"$rust" bench --clips-dir "$clips" --dumps-dir "$dumps" --out-json "$BUILD_DIR/rust.json"
"$cpp" --clips-dir "$clips" --dumps-dir "$dumps" --out-json "$BUILD_DIR/cpp.json"
"$rust" oracle --clips-dir "$clips" --dumps-dir "$dumps" --out-json "$BUILD_DIR/errors.json"
```
