//! Deterministic offline skeletal animation compressor, normalized V2 bit-rate optimizer,
//! streaming database packer, and real-decode certifier targeting the [`prepose`] `pclip`
//! v0.1 and `PDB0`/`PBCK` formats.
//!
//! [Documentation](https://frankorz.com/prepose/) ·
//! [Cooking & precision guide](https://frankorz.com/prepose/guides/cooking-and-precision/) ·
//! [Streaming database guide](https://frankorz.com/prepose/guides/streaming-database/)
//!
//! `prepose-cook` accepts pure in-memory slices ([`RawSkeleton`] and [`RawClip`]) with zero
//! DCC parser dependencies. Final emitted bytes are parsed and decoded through the real
//! runtime [`prepose::ClipView`] and [`prepose::local_to_model`] before returning
//! [`PrecisionOutcome::Certified`].
//!
//! # Precision budgets
//!
//! | Preset | Shell radius | Max error | Typical bones |
//! | --- | ---: | ---: | --- |
//! | [`BonePrecisionPreset::PrecisionContact`] | 3 cm | 0.01 mm | Pelvis, feet, contact effectors |
//! | [`BonePrecisionPreset::StandardLimb`] | 3 cm | 0.1 mm | Spine, arms, legs (default) |
//! | [`BonePrecisionPreset::SocketAttachment`] | Caller reach | 0.1 mm | Weapons, cameras, held props |
//! | [`BonePrecisionPreset::Cosmetic`] | 3 cm | 1.0 mm | Hair, cloth, ribbons, tails |
//!
//! # Quick start: cook, certify, and sample
//!
//! ```
//! use glam::{Quat, Vec3};
//! use prepose::{
//!     ClipBinding, ClipView, DefaultPoseSource, LocalPose, NO_PARENT, SkeletonView, Transform,
//!     sample_time_from_seconds_f64,
//! };
//! use prepose_cook::{
//!     BonePrecisionPreset, CookConfig, PrecisionOutcome, RawClip, RawJointTrack,
//!     RawKeyframeTrack, RawSkeleton, compute_skeleton_hash, cook,
//! };
//!
//! let skeleton = RawSkeleton {
//!     parents: vec![NO_PARENT, 0],
//!     rest_pose: vec![
//!         Transform::IDENTITY,
//!         Transform::new(Vec3::Y * 0.5, Quat::IDENTITY, Vec3::ONE),
//!     ],
//!     ..Default::default()
//! };
//! let clip = RawClip {
//!     sample_rate_num: 30,
//!     sample_rate_den: 1,
//!     looping: true,
//!     default_pose_source: DefaultPoseSource::SkeletonBindPose,
//!     joints: vec![
//!         RawJointTrack::default(),
//!         RawJointTrack {
//!             rotation: Some(RawKeyframeTrack::Uniform(
//!                 (0..30)
//!                     .map(|f| Quat::from_rotation_z(0.3 * (f as f32 * 0.2).sin()))
//!                     .collect(),
//!             )),
//!             ..Default::default()
//!         },
//!     ],
//!     ..Default::default()
//! };
//!
//! let report = cook(
//!     &skeleton,
//!     &clip,
//!     &CookConfig {
//!         per_bone_precision: vec![(1, BonePrecisionPreset::PrecisionContact)],
//!         ..Default::default()
//!     },
//! )?;
//! assert_eq!(report.precision_outcome, PrecisionOutcome::Certified);
//!
//! let view = ClipView::parse(&report.bytes)?;
//! let rest = LocalPose::from_transforms(&skeleton.rest_pose);
//! let sk = SkeletonView {
//!     parents: &skeleton.parents,
//!     rest_pose: rest.as_ref(),
//!     skeleton_hash: compute_skeleton_hash(&skeleton),
//! };
//! let binding = ClipBinding::try_identity(&view, &sk)?;
//! let t = sample_time_from_seconds_f64(view.header(), 0.25)?;
//! let mut pose = LocalPose::identity(2, false);
//! view.sample_pose(t, binding.as_ref(), Some(rest.as_ref()), &mut pose.as_mut())?;
//! assert_eq!(pose.as_ref().translation(1), Vec3::Y * 0.5);
//! # Ok::<(), Box<dyn core::error::Error>>(())
//! ```
//!
//! # Base-pose-aware additive cooking
//!
//! Use [`compute_additive_clip`] (or attach [`RawClip::additive_base`] with
//! [`RawAdditiveBase::Pose`] / [`RawAdditiveBase::Tracks`]) so the optimizer minimizes
//! error on the **composed** `base ⊕ additive` model-space pose and certifies real runtime
//! blending at both full (`1.0`) and half (`0.5`) weights:
//!
//! ```
//! use glam::{Quat, Vec3};
//! use prepose::{AdditiveMode, DefaultPoseSource, NO_PARENT, Transform};
//! use prepose_cook::{
//!     CookConfig, PrecisionOutcome, RawAdditiveBase, RawClip, RawJointTrack,
//!     RawKeyframeTrack, RawSkeleton, compute_additive_clip, cook,
//! };
//!
//! let skeleton = RawSkeleton {
//!     parents: vec![NO_PARENT, 0],
//!     rest_pose: vec![
//!         Transform::IDENTITY,
//!         Transform::new(Vec3::Y, Quat::IDENTITY, Vec3::ONE),
//!     ],
//!     ..Default::default()
//! };
//! let target = RawClip {
//!     default_pose_source: DefaultPoseSource::SkeletonBindPose,
//!     joints: vec![
//!         RawJointTrack::default(),
//!         RawJointTrack {
//!             rotation: Some(RawKeyframeTrack::Uniform(vec![
//!                 Quat::from_rotation_z(0.1),
//!                 Quat::from_rotation_z(0.4),
//!             ])),
//!             ..Default::default()
//!         },
//!     ],
//!     ..Default::default()
//! };
//! let additive = compute_additive_clip(
//!     &skeleton,
//!     &RawAdditiveBase::Pose(skeleton.rest_pose.clone()),
//!     &target,
//!     AdditiveMode::LocalRightMul,
//! )?;
//! let report = cook(&skeleton, &additive, &CookConfig::default())?;
//! assert_eq!(report.precision_outcome, PrecisionOutcome::Certified);
//! # Ok::<(), Box<dyn core::error::Error>>(())
//! ```
//!
//! # Asset inspection and streaming budgets
//!
//! Run [`diagnose_clip`] on the original tracks before cooking to locate authoring
//! issues. For a streaming bank, [`plan_database_budget`] estimates the padded
//! resident and cold sizes for the requested [`DatabaseBudget`]. Pass the returned
//! [`DatabaseBudgetPlan::config`] to [`build_database`] to certify and emit the bank.
//!
//! # Cold/Hot streaming databases (`PDB0` / `PBCK`)
//!
//! Use [`build_database`] to pack multiple clips into a compact hot directory plus
//! independently streamable `PBCK` segment chunks with zero-alloc hot fallback.
//!
//! # Feature flags
//!
//! | Feature | Default | Effect |
//! | --- | :---: | --- |
//! | `rayon` | Yes | Parallelizes segment optimization and database cooking while guaranteeing 100% byte-identical output to single-threaded builds. |
#![forbid(unsafe_code)]
#![cfg_attr(docsrs, feature(doc_cfg))]

mod additive;
pub mod database;
mod diagnostics;
mod error_metric;
mod input;
mod metadata;
mod optimize;
mod pack;
mod preprocess;
mod quantize;
mod verify;

pub use additive::compute_additive_clip;
pub use database::{
    BulkChunkBlob, DatabaseBudget, DatabaseBudgetPlan, DatabaseConfig, DatabaseReport,
    build_database, plan_database_budget,
};
pub use diagnostics::{
    AssetDiagnostic, AssetDiagnosticKind, AssetReport, diagnose_clip,
    diagnose_clip_with_velocity_threshold,
};
pub use glam::{Quat, Vec3};
pub use input::*;
pub use prepose;
use prepose::math;
pub use prepose::{AdditiveMode, DefaultPoseSource, ScaleInheritance, Transform};
use preprocess::SourceClip;
pub use preprocess::compute_skeleton_hash;
type Result<T> = core::result::Result<T, CookError>;
type Value = [f32; 4];
const R: usize = 0;
const T: usize = 1;
const S: usize = 2;
const SCALAR: usize = 3;

fn channel(x: Transform, kind: usize) -> Value {
    match kind {
        R => x.rotation.to_array(),
        T => x.translation.extend(0.).to_array(),
        _ => x.scale.extend(0.).to_array(),
    }
}
fn transform([q, t, s]: [Value; 3]) -> Transform {
    Transform::new(
        Vec3::from_slice(&t),
        Quat::from_array(q),
        Vec3::from_slice(&s),
    )
}
fn interpolate(a: Value, b: Value, alpha: f32, rotation: bool) -> Value {
    if alpha == 0. {
        a
    } else if rotation {
        math::quat_nlerp(Quat::from_array(a), Quat::from_array(b), alpha).to_array()
    } else {
        core::array::from_fn(|i| math::lerp_f32(a[i], b[i], alpha))
    }
}

/// Compress and independently certify a clip. Inspect `precision_outcome` before shipping.
///
/// With a [`RawClip::additive_base`], certification compares the runtime blend
/// and FK to the composed reference at weights 1 and 0.5. If full-precision
/// recovery cannot meet the budget, this returns [`CookError::Verification`].
pub fn cook(skeleton: &RawSkeleton, clip: &RawClip, config: &CookConfig) -> Result<CookReport> {
    let source = preprocess::prepare(skeleton, clip, config)?;
    let report = encode(&source);
    if source.closing.is_some()
        && !matches!(&report, Ok(r) if r.precision_outcome == PrecisionOutcome::Certified)
    {
        drop(report);
        drop(source);
        let mut full = config.clone();
        full.deduplicate_loop_end_frame = false;
        return encode(&preprocess::prepare(skeleton, clip, &full)?);
    }
    report
}

fn encode(source: &SourceClip) -> Result<CookReport> {
    use optimize::Recovery;
    let mut plan = optimize::optimize(source);
    let mut raw_scalars = false;
    let mut recoveries = [
        Recovery::Full,
        Recovery::Chains,
        Recovery::Folds,
        Recovery::Raw,
    ]
    .into_iter();
    loop {
        let (report, failed, scalar_failure) = verify::certify(source, pack::pack(source, &plan)?)?;
        if report.precision_outcome == PrecisionOutcome::Certified || source.closing.is_some() {
            return Ok(report);
        }
        // Independent segment searches omit shared and wrapped midpoints.
        // Repair scalar streams on their own dense grid before touching joints.
        if scalar_failure && !raw_scalars {
            optimize::recover_scalars(source, &mut plan);
            raw_scalars = true;
        } else if !recoveries.any(|recovery| {
            optimize::recover_segments(source, &mut plan, &failed, recovery, raw_scalars)
        }) {
            break;
        }
    }
    // Release global folds too. Never loop if wire sanitization is itself lossy.
    drop(plan);
    let recovery = optimize::recover_all(source, raw_scalars);
    let (report, _, _) = verify::certify(source, pack::pack(source, &recovery)?)?;
    if source.additive_base.is_some() && report.precision_outcome != PrecisionOutcome::Certified {
        return Err(CookError::Verification);
    }
    Ok(report)
}
/// Alias for [`cook`].
pub use cook as cook_clip;

#[cfg(test)]
mod tests {
    use super::*;
    use RawKeyframeTrack::{Sparse, Uniform};
    use prepose::format::{
        self, NO_PARENT, optional_flags as opt, required_features as req, tlv_tag,
    };
    fn word(b: &[u8], i: usize) -> usize {
        format::read_u32_le(b, i).unwrap() as usize
    }
    fn float(b: &[u8], i: usize) -> f32 {
        format::read_f32_le(b, i).unwrap()
    }
    fn rig(n: usize) -> (RawSkeleton, RawClip) {
        (
            RawSkeleton {
                parents: (0..n)
                    .map(|j| if j == 0 { NO_PARENT } else { (j - 1) as u16 })
                    .collect(),
                rest_pose: vec![Transform::IDENTITY; n],
                ..Default::default()
            },
            RawClip {
                joints: vec![RawJointTrack::default(); n],
                ..Default::default()
            },
        )
    }
    fn certified(sk: &RawSkeleton, clip: &RawClip, cfg: &CookConfig) -> CookReport {
        let r = cook(sk, clip, cfg).unwrap();
        assert_eq!(
            r.precision_outcome,
            PrecisionOutcome::Certified,
            "ratio {}",
            r.max_normalized_error_ratio
        );
        assert_eq!(r.total_bytes % 16, 0);
        assert_eq!(r.total_bytes, 4 * word(&r.bytes, 2));
        assert_eq!(
            format::compute_content_hash(&r.bytes),
            word(&r.bytes, 15) as u32
        );
        assert!(r.p99_bone_error_m <= r.max_bone_error_m);
        r
    }
    #[test]
    fn empty_single_and_automatic_grid() {
        let (sk, mut clip) = rig(1);
        for n in [0, 1, 20, 32, 75] {
            clip.joints[0].translation = Some(Uniform(
                (0..n).map(|f| Vec3::new(f as f32, 1., 2.)).collect(),
            ));
            let bytes = certified(&sk, &clip, &CookConfig::default()).bytes;
            assert_eq!(word(&bytes, 6), n);
            let shift = if n <= 32 { 5 } else { 4 };
            assert_eq!(word(&bytes, 10) & 255, shift);
            assert_eq!(word(&bytes, 9), n.div_ceil(1 << shift));
            let dir = word(&bytes, 22);
            if n == 0 {
                assert_eq!(dir, 0);
                assert_eq!(word(&bytes, 30), 0);
                continue;
            }
            assert_eq!(word(&bytes, dir + 4) == 0, n <= 32);
            if n == 1 {
                assert_eq!(word(&bytes, 24), 0);
                assert_eq!(float(&bytes, word(&bytes, 18) + 1), 1.);
            }
        }
        let empty = cook(
            &RawSkeleton::default(),
            &RawClip::default(),
            &CookConfig::default(),
        )
        .unwrap();
        assert_eq!(empty.total_bytes, 128);
    }
    #[test]
    fn layered_chain_compression_and_serial_parity() {
        let (mut sk, mut clip) = rig(24);
        clip.default_pose_source = DefaultPoseSource::SkeletonBindPose;
        for (j, b) in clip.joints.iter_mut().enumerate() {
            if j > 0 {
                sk.rest_pose[j].translation = Vec3::Y * 0.08;
            }
            b.rotation = Some(Uniform(
                (0..75)
                    .map(|f| Quat::from_rotation_z(0.13 * (f as f32 * 0.12 + j as f32).sin()))
                    .collect(),
            ));
        }
        clip.joints[0].translation = Some(Uniform(
            (0..75).map(|i| Vec3::X * (i as f32 * 0.02)).collect(),
        ));
        let cfg = CookConfig {
            per_bone_precision: vec![
                (23, BonePrecisionPreset::PrecisionContact),
                (
                    16,
                    BonePrecisionPreset::SocketAttachment { shell_radius: 1. },
                ),
                (18, BonePrecisionPreset::Cosmetic),
            ],
            ..Default::default()
        };
        let report = certified(&sk, &clip, &cfg);
        assert!(report.max_normalized_error_ratio <= 1.);
        eprintln!(
            "chain bytes {}, ratio {:.3}, max {:.6} mm, p99 {:.6} mm, normalized {:.6}, CRC {:08x}",
            report.total_bytes,
            report.compression_ratio,
            report.max_bone_error_mm(),
            report.p99_bone_error_mm(),
            report.max_normalized_error_ratio,
            word(&report.bytes, 15)
        );
        assert!(
            report.compression_ratio > 4.,
            "ratio {}",
            report.compression_ratio
        );
        let src = preprocess::prepare(&sk, &clip, &cfg).unwrap();
        assert_eq!(src.bones[23].tolerance, 1e-5_f32 as f64);
        assert!(src.bones[16].shell >= 1.);
        let serial = pack::pack(&src, &optimize::serial(&src)).unwrap();
        assert_eq!(serial, report.bytes);
        assert_eq!(report.bytes, cook(&sk, &clip, &cfg).unwrap().bytes);
    }
    #[test]
    fn agile_layered_jitter_keeps_cosmetic_branches_compressed() {
        let (mut sk, mut clip) = rig(65);
        clip.default_pose_source = DefaultPoseSource::SkeletonBindPose;
        let mut config = CookConfig::default();
        let mut state = 0x51c1_10b4_u32;
        let mut noise = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / 8388608. - 1.
        };
        for (j, track) in clip.joints.iter_mut().enumerate() {
            sk.parents[j] = match j {
                0 => NO_PARENT,
                5 | 9 => 0,
                13 | 17 => 3,
                21.. if j % 6 == 0 => 4,
                _ => (j - 1) as u16,
            };
            let rest = match j {
                0 => Vec3::Y * 0.81,
                1..=4 => Vec3::Y * 0.16,
                5..=12 => -Vec3::Y * 0.28,
                13..=20 => Vec3::X * 0.22,
                _ => Vec3::new(0.025, -0.05, -0.03),
            };
            sk.rest_pose[j].translation = rest;
            if matches!(j, 0 | 7 | 8 | 11 | 12) {
                config
                    .per_bone_precision
                    .push((j as u16, BonePrecisionPreset::PrecisionContact));
            } else if j >= 21 {
                config
                    .per_bone_precision
                    .push((j as u16, BonePrecisionPreset::Cosmetic));
            }
            let mut rotation = Vec::new();
            let mut translation = Vec::new();
            for f in 0..180 {
                let phase = f as f32 * core::f32::consts::TAU / 19.;
                let turn = core::f32::consts::PI * ((f % 60) as f32 / 6.).min(1.);
                let mut offset = rest;
                let q = if j == 0 {
                    offset.x = 0.48 * (0.35 * phase).sin();
                    offset.z = 0.28 * turn.cos();
                    Quat::from_rotation_y(turn)
                } else {
                    let amplitude = if j >= 21 { 0.11 } else { 0.55 };
                    Quat::from_rotation_x(amplitude * (phase - 0.41 * j as f32).sin())
                };
                let jitter = math::quat_mul(
                    Quat::from_rotation_x(0.004 * noise()),
                    Quat::from_rotation_y(0.003 * noise()),
                );
                rotation.push(math::quat_mul(q, jitter));
                translation.push(offset + Vec3::Z * (0.00023 * noise()));
            }
            track.rotation = Some(Uniform(rotation));
            track.translation = Some(Uniform(translation));
        }
        let run = || certified(&sk, &clip, &config);
        #[cfg(feature = "rayon")]
        let report = {
            let pool = |n| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(n)
                    .build()
                    .unwrap()
            };
            let serial = pool(1).install(run);
            let parallel = pool(4).install(run);
            assert!(serial.bytes == parallel.bytes);
            assert_eq!(
                serial.max_normalized_error_ratio,
                parallel.max_normalized_error_ratio
            );
            parallel
        };
        #[cfg(not(feature = "rayon"))]
        let report = run();
        assert!(report.max_normalized_error_ratio <= 1.);
        assert!(
            report.compression_ratio >= 4.,
            "{} bytes",
            report.total_bytes
        );
    }

    #[test]
    fn folded_parent_offset_tightens_only_the_failing_child() {
        let (mut sk, mut clip) = rig(3);
        sk.parents[2] = 0;
        // At one bit the child rounds 8 um down to zero. Together with the
        // folded 9 um parent offset that exceeds its 10 um contact budget.
        clip.joints[0].translation = Some(Uniform(vec![Vec3::X * 9e-6]));
        clip.joints[0].rotation = Some(Uniform(vec![Quat::IDENTITY, Quat::from_rotation_x(0.3)]));
        clip.joints[1].translation =
            Some(Uniform(vec![Vec3::ZERO, Vec3::X * 8e-6, Vec3::X * 32e-6]));
        clip.joints[2].translation = Some(Uniform(vec![Vec3::ZERO, Vec3::Y, Vec3::ZERO]));
        let cfg = CookConfig {
            per_bone_precision: vec![(1, BonePrecisionPreset::PrecisionContact)],
            ..Default::default()
        };
        let src = preprocess::prepare(&sk, &clip, &cfg).unwrap();
        let plan = optimize::optimize(&src);
        assert_eq!(plan.tracks[3].class, format::SubTrackClass::Default);
        let data = &plan.segments[0].data;
        assert_eq!(data[4].as_ref().unwrap().bits, 6);
        assert_eq!(data[5].as_ref().unwrap().bits, 3);
        certified(&sk, &clip, &cfg);
    }

    #[test]
    fn seam_repair_preserves_sibling_in_both_segments() {
        let (mut sk, mut clip) = rig(3);
        sk.parents[2] = 0;
        clip.joints[0].translation = Some(Uniform(
            (0..48).map(|i| Vec3::Y * (i as f32 * 0.01)).collect(),
        ));
        let turn = Quat::from_xyzw(-1., 0., 0., 0.);
        clip.joints[1].rotation = Some(Uniform(
            (0..48)
                .map(|i| if i < 16 { Quat::IDENTITY } else { turn })
                .collect(),
        ));
        clip.joints[2].rotation = Some(Uniform(
            (0..48)
                .map(|i| Quat::from_rotation_z(i as f32 * 0.035))
                .collect(),
        ));
        let cfg = CookConfig::default();
        let src = preprocess::prepare(&sk, &clip, &cfg).unwrap();
        let plan = optimize::optimize(&src);
        let (_, failed, _) = verify::certify(&src, pack::pack(&src, &plan).unwrap()).unwrap();
        assert_eq!(failed, [vec![1], vec![1], vec![]]);
        let bytes = certified(&sk, &clip, &cfg).bytes;
        let dir = word(&bytes, 22);
        for (i, segment) in plan.segments.iter().take(2).enumerate() {
            let fmt = word(&bytes, dir + 8 * i + 3) * 4;
            assert_eq!(bytes[fmt], format::WIDTH_QUAT_F32);
            assert_eq!(bytes[fmt + 1], segment.data[2].as_ref().unwrap().fmt);
            assert_eq!(bytes[fmt + 2], format::WIDTH_RAW);
        }
    }
    #[test]
    fn cubic_preserves_authored_sign_and_time_scaled_tangents() {
        let (sk, mut clip) = rig(1);
        clip.sample_rate_num = 1;
        let zero = Quat::from_xyzw(0., 0., 0., 0.);
        clip.joints[0].rotation = Some(Sparse {
            times_sec: vec![0., 2.],
            values: vec![Quat::IDENTITY, Quat::from_xyzw(0., 0., 0.6, -0.8)],
            in_tangents: Some(vec![zero; 2]),
            out_tangents: Some(vec![Quat::from_xyzw(0.4, 0., 0., 0.), zero]),
            interpolation: RawInterpolation::CubicSpline,
        });
        let cfg = CookConfig::default();
        let src = preprocess::prepare(&sk, &clip, &cfg).unwrap();
        let expected = math::quat_safe_norm(Quat::from_xyzw(0.1, 0., 0.3, 0.1), Quat::IDENTITY);
        assert!(math::quat_dot(expected, src.bones[0].samples[1].rotation) > 0.999999);
        certified(&sk, &clip, &cfg);
    }
    #[test]
    fn root_cycle_and_loop_deduplication() {
        let (sk, mut clip) = rig(1);
        clip.looping = true;
        clip.joints[0].translation = Some(Uniform(vec![Vec3::ZERO, Vec3::Y, Vec3::ZERO]));
        let q = Quat::from_rotation_z(core::f32::consts::FRAC_PI_2);
        clip.root_motion = Some(RawRootMotion {
            translations: Uniform(vec![Vec3::X, Vec3::X + Vec3::Y, Vec3::X + Vec3::Y * 2.]),
            rotations: Uniform(vec![q, q, math::quat_mul(q, q)]),
            step: true,
            cycle_override: None,
        });
        let mut cfg = CookConfig::default();
        for trim in [false, true] {
            cfg.deduplicate_loop_end_frame = trim;
            let bytes = certified(&sk, &clip, &cfg).bytes;
            let root = word(&bytes, 26);
            assert_eq!(word(&bytes, 6), if trim { 2 } else { 3 });
            assert_eq!(word(&bytes, root), 1);
            assert!((float(&bytes, root + 1) - 2.).abs() < 1e-6);
            assert!(float(&bytes, root + 2).abs() < 1e-6);
            assert!((float(&bytes, root + 6) - q.z).abs() < 1e-6);
            assert_eq!(word(&bytes, 27), 12 + 7 * word(&bytes, 6));
        }
        clip.scalars.push(curve(vec![0., 1., 2.]));
        assert_eq!(word(&certified(&sk, &clip, &cfg).bytes, 6), 3);
    }
    #[test]
    fn rapid_half_turn_and_physical_axis_changes() {
        let (sk, mut clip) = rig(1);
        let x = Quat::from_xyzw(1., 0., 0., 0.);
        clip.joints[0].rotation = Some(Uniform(
            (0..32)
                .map(|f| if f < 16 { Quat::IDENTITY } else { x })
                .collect(),
        ));
        let mut cfg = CookConfig {
            segment_shift: Some(4),
            ..Default::default()
        };
        let b = certified(&sk, &clip, &cfg).bytes;
        let dir = word(&b, 22);
        assert_eq!(word(&b, 21), 8);
        assert_eq!(b[4 * word(&b, dir + 3)], 0);
        assert_eq!(b[4 * word(&b, dir + 11)], 32);
        assert_eq!(word(&b, dir + 6), 0);
        // A negative-axis half turn has an ambiguous endpoint, but only one correct midpoint.
        clip.joints[0].rotation = Some(Uniform(vec![Quat::IDENTITY, -x, Quat::IDENTITY, -x]));
        cfg.segment_shift = None;
        let b = certified(&sk, &clip, &cfg).bytes;
        let view = prepose::ClipView::parse(&b).unwrap();
        let mid = view
            .sample_joint(prepose::SampleTime::new(0, 32_768), 0, None)
            .unwrap();
        assert!(mid.rotation.x < -0.7 && mid.rotation.w > 0.7);
        // With strictly negative dropped W, Drop-Largest flips sign, forcing WIDTH_QUAT_F32.
        let neg_w = math::quat_safe_norm(Quat::from_xyzw(0.0, 0.0, 0.0, -1.0), Quat::IDENTITY);
        clip.joints[0].rotation = Some(Uniform(vec![Quat::IDENTITY, -x, neg_w, x]));
        let b2 = certified(&sk, &clip, &cfg).bytes;
        assert_eq!(b2[4 * word(&b2, word(&b2, 22) + 3)], format::WIDTH_QUAT_F32);
    }
    #[test]
    fn floors_negative_zero_nonuniform_scale_and_additive_flags() {
        let (mut sk, mut clip) = rig(2);
        sk.rest_pose[0].scale = Vec3::new(-0., 2., 3.);
        clip.default_pose_source = DefaultPoseSource::SkeletonBindPose;
        clip.joints[1].scale = Some(Uniform(vec![
            Vec3::new(-0., 1., 1.),
            Vec3::new(-0.1, 1., 2.),
        ]));
        let cfg = CookConfig {
            scale_inheritance: ScaleInheritance::IgnoreParentScale,
            ..Default::default()
        };
        for mode in [AdditiveMode::LocalRightMul, AdditiveMode::MeshSpace] {
            clip.additive_mode = mode;
            let src = preprocess::prepare(&sk, &clip, &cfg).unwrap();
            assert_eq!(src.bones[0].default.scale.x, -cfg.scale_floor);
            let r = certified(&sk, &clip, &cfg);
            let b = &r.bytes;
            assert!(r.diagnostics.contains(&CookDiagnostic::ScaleFloored(1)));
            assert_eq!(word(b, 10) >> 16, mode as usize);
            assert_ne!(word(b, 4) as u32 & opt::HAS_NEGATIVE_SCALE, 0);
            assert_ne!(word(b, 4) as u32 & opt::SCALE_COMPENSATE_NO_SHEAR, 0);
            assert_eq!(word(b, 3) as u32 & req::UNIFORM_SCALE, 0);
        }
        clip.default_pose_source = DefaultPoseSource::AdditiveIdentity;
        clip.joints[1].scale = Some(Uniform(vec![Vec3::splat(0.1), Vec3::splat(1.)]));
        let b = certified(&sk, &clip, &cfg).bytes;
        assert_ne!(word(&b, 3) as u32 & req::UNIFORM_SCALE, 0);
        assert_eq!(word(&b, 21), 2);
    }
    fn curve(v: Vec<f32>) -> RawScalarTrack {
        RawScalarTrack {
            values: Uniform(v),
            error_tolerance: None,
            per_interval_step: None,
        }
    }
    #[test]
    fn scalar_midpoint_rounding_and_wrap_recovery_keep_skeleton_compressed() {
        let (sk, mut clip) = rig(1);
        clip.joints[0].translation = Some(Uniform(vec![Vec3::ZERO, Vec3::X, Vec3::ZERO, Vec3::X]));
        let u = f32::EPSILON * 0.5;
        let lo = 1. - u;
        let hi = 1. + 10. * u;
        let b = 1. + 6. * u;
        // Two bits round 1 to lo. The midpoint with b moves by two units.
        assert_eq!(
            math::lerp_f32(1., b, 0.5) - math::lerp_f32(lo, b, 0.5),
            2. * u
        );
        let cfg = CookConfig::default();
        for (wrap, step, keys) in [
            (false, false, vec![lo, 1., b, hi]),
            (false, true, vec![lo, 1., b, hi]),
            (true, false, vec![b, hi, lo, 1.]),
        ] {
            clip.looping = wrap;
            clip.scalars = vec![RawScalarTrack {
                error_tolerance: Some(u),
                per_interval_step: Some(vec![false, step, false, false]),
                ..curve(keys)
            }];
            let src = preprocess::prepare(&sk, &clip, &cfg).unwrap();
            let plan = optimize::optimize(&src);
            let bits = plan.segments[0].data[3].as_ref().unwrap().bits;
            if step || wrap {
                assert_eq!(bits, 2);
            } else {
                assert!(bits > 2 && bits < 32);
            }
            let (_, failed, scalar) =
                verify::certify(&src, pack::pack(&src, &plan).unwrap()).unwrap();
            assert!(failed.iter().all(Vec::is_empty));
            assert_eq!(scalar, wrap);
            let r = certified(&sk, &clip, &cfg);
            let view = prepose::ClipView::parse(&r.bytes).unwrap();
            assert_eq!(view.segment_desc(0).unwrap().bits_per_frame, 3);
            let dir = word(&r.bytes, word(&r.bytes, 28) + 5);
            assert_eq!(
                word(&r.bytes, dir + 2),
                if wrap { 32 } else { bits as usize }
            );
        }
    }

    #[test]
    fn unnormalized_bind_rotation_folds_to_constant() {
        let (mut sk, mut clip) = rig(1);
        sk.rest_pose[0].rotation = Quat::from_xyzw(0., 0., 2., 2.);
        clip.default_pose_source = DefaultPoseSource::SkeletonBindPose;
        clip.duration_sec = Some(1.);
        let r = certified(&sk, &clip, &CookConfig::default());
        assert_eq!(
            word(&r.bytes, word(&r.bytes, 16)) & 3,
            format::SubTrackClass::Constant as usize
        );
        assert_eq!(
            prepose::ClipView::parse(&r.bytes)
                .unwrap()
                .header()
                .anim_rot_count,
            0
        );
    }

    #[test]
    fn scalar_classes_modes_and_sparse_transform_masks() {
        let (sk, mut clip) = rig(1);
        clip.joints[0].translation = Some(Uniform((0..75).map(|i| Vec3::X * i as f32).collect()));
        let linear = curve((0..75).map(|i| i as f32 * 0.125).collect());
        clip.scalars = vec![
            curve(vec![0.]),
            curve(vec![1.]),
            linear.clone(),
            RawScalarTrack {
                per_interval_step: Some(vec![true; 75]),
                ..linear.clone()
            },
            RawScalarTrack {
                per_interval_step: Some((0..75).map(|i| i % 2 == 1).collect()),
                ..linear
            },
        ];
        let cfg = CookConfig {
            enable_frame_stripping: true,
            ..Default::default()
        };
        let r = certified(&sk, &clip, &cfg);
        let b = &r.bytes;
        let dir = word(b, 22);
        let s = word(b, 28);
        assert_eq!(word(b, dir + 1), 0x8001);
        assert_ne!(word(b, 3) as u32 & req::HAS_STRIPPED_FRAMES, 0);
        assert_eq!(word(b, s), 5 | (1 << 16));
        assert_eq!(word(b, s + 1), 3 | (1 << 16));
        let m = word(b, s + 2) * 4;
        assert_eq!(&b[m..m + 5], &[0, 1, 2, 6, 10]);
        assert_eq!(word(b, word(b, word(b, s + 5) + 5)), 0xaaaa);
        assert!(r.max_scalar_error <= 1e-4);
    }
    #[test]
    fn tlvs_tree_levels_and_outward_bounds() {
        let (mut sk, mut clip) = rig(5);
        sk.parents = vec![NO_PARENT, 0, 1, 0, 1];
        clip.joints[0].translation = Some(Uniform(vec![Vec3::ZERO, Vec3::X * 2.]));
        let b = certified(
            &sk,
            &clip,
            &CookConfig {
                emit_bfsl: true,
                ..Default::default()
            },
        )
        .bytes;
        let s = word(&b, 30);
        assert_eq!(word(&b, s), tlv_tag::BNDS as usize);
        assert_eq!(word(&b, s + 1), 4);
        assert_eq!(float(&b, s + 2), 1.);
        assert!((1.03..1.031).contains(&float(&b, s + 5)));
        let bfs = s + 6;
        assert_eq!(word(&b, bfs), tlv_tag::BFSL as usize);
        assert_eq!(
            (2..11).map(|k| word(&b, bfs + k)).collect::<Vec<_>>(),
            vec![2, 5, 0, 1, 3, 5, 1 << 16, 3 | (2 << 16), 4]
        );
    }
    #[test]
    fn invalid_inputs_and_rebase() {
        let (mut sk, mut clip) = rig(1);
        let mut cfg = CookConfig::default();
        sk.parents[0] = 0;
        assert!(cook(&sk, &clip, &cfg).is_err());
        sk.parents[0] = NO_PARENT;
        clip.sample_rate_den = 0;
        assert!(cook(&sk, &clip, &cfg).is_err());
        clip.sample_rate_den = 1;
        clip.joints[0].rotation = Some(Uniform(vec![Quat::from_xyzw(0., 0., 0., 0.)]));
        assert!(cook(&sk, &clip, &cfg).is_err());
        clip.joints[0].rotation = None;
        clip.joints[0].translation = Some(Uniform(vec![Vec3::NAN]));
        assert!(cook(&sk, &clip, &cfg).is_err());
        clip.joints[0].translation = Some(Uniform(vec![Vec3::X * 200_000., Vec3::X * 200_001.]));
        cfg.rebase_extreme_translations = true;
        let src = preprocess::prepare(&sk, &clip, &cfg).unwrap();
        assert_eq!(src.bones[0].samples[1].translation, Vec3::X);
        assert!(matches!(
            certified(&sk, &clip, &cfg).diagnostics[0],
            CookDiagnostic::ExtremeTranslation { joint: Some(0), .. }
        ));
    }
    #[test]
    fn child_rebase_warning_preserves_the_parent_lever_arm() {
        let (sk, mut clip) = rig(2);
        let offset = Vec3::X * 200_000.;
        clip.joints[0].rotation = Some(Uniform(vec![
            Quat::IDENTITY,
            Quat::from_rotation_z(0.00001),
        ]));
        clip.joints[1].translation = Some(Uniform(vec![offset]));
        clip.root_motion = Some(root_track(vec![200_000., 200_001.], None));
        let cfg = CookConfig {
            rebase_extreme_translations: true,
            ..Default::default()
        };
        let src = preprocess::prepare(&sk, &clip, &cfg).unwrap();
        assert!(src.bones[0].shell > 200_000.);
        let r = certified(&sk, &clip, &cfg);
        assert_eq!(
            r.diagnostics,
            [
                CookDiagnostic::ExtremeTranslation {
                    joint: Some(1),
                    distance_m: 200_000.,
                    origin: [0.; 3]
                },
                CookDiagnostic::ExtremeTranslation {
                    joint: None,
                    distance_m: 200_000. + 1.,
                    origin: [200_000., 0., 0.]
                },
            ]
        );
        let view = prepose::ClipView::parse(&r.bytes).unwrap();
        let t = prepose::SampleTime::new(1, 0);
        let parent = view.sample_joint(t, 0, None).unwrap();
        let child = view.sample_joint(t, 1, None).unwrap();
        assert_eq!(child.translation, offset);
        assert!((math::quat_mul_vec3(parent.rotation, child.translation).y - 2.).abs() < 1e-4);
    }

    #[test]
    fn static_additive_base_counts_against_zero_frame_budget() {
        let (sk, mut clip) = rig(64);
        clip.additive_base = Some(RawAdditiveBase::Pose(sk.rest_pose.clone()));
        for (mode, extra) in [
            (AdditiveMode::LocalRightMul, 0),
            (AdditiveMode::MeshSpace, size_of::<error_metric::Affine>()),
        ] {
            clip.additive_mode = mode;
            let bytes = 64 * (size_of::<Transform>() + extra);
            let cfg = CookConfig {
                max_working_bytes: bytes - 1,
                ..Default::default()
            };
            assert!(
                matches!(cook(&sk, &clip, &cfg), Err(CookError::WorkingSetExceeded { estimated_bytes, .. }) if estimated_bytes == bytes as u64)
            );
        }
    }

    #[test]
    fn impossible_precision_is_bounded() {
        let (sk, mut clip) = rig(1);
        clip.joints[0].translation = Some(Uniform(vec![Vec3::X * 1e-37]));
        let cfg = CookConfig {
            default_precision: BonePrecisionPreset::Custom(BonePrecisionRule {
                shell_radius: 1.,
                error_tolerance: 1e-39,
            }),
            ..Default::default()
        };
        let report = cook(&sk, &clip, &cfg).unwrap();
        assert_eq!(
            report.precision_outcome,
            PrecisionOutcome::BestEffortExceeded
        );
        assert_eq!(report.max_bone_error_m, 1e-37_f32 as f64);
    }

    #[test]
    fn certification_reads_modified_payload_even_with_valid_crc() {
        let (sk, mut clip) = rig(1);
        clip.joints[0].translation = Some(Uniform(vec![Vec3::ZERO, Vec3::X]));
        let cfg = CookConfig::default();
        let src = preprocess::prepare(&sk, &clip, &cfg).unwrap();
        let mut bytes = certified(&sk, &clip, &cfg).bytes;
        let offset = 4 * word(&bytes, word(&bytes, 22) + 6);
        bytes[offset] ^= 1;
        assert!(matches!(
            verify::certify(&src, bytes.clone()),
            Err(CookError::Verification)
        ));
        let hash = format::compute_content_hash(&bytes);
        bytes[60..64].copy_from_slice(&hash.to_le_bytes());
        let (r, _, _) = verify::certify(&src, bytes).unwrap();
        assert_eq!(r.precision_outcome, PrecisionOutcome::BestEffortExceeded);
        assert_eq!(r.max_bone_error_m, 1.);
    }
    #[test]
    fn scalar_only_unaligned_raw_and_zero_slots() {
        let (sk, mut clip) = rig(0);
        let mut raw = curve(
            (0..40)
                .map(|i| {
                    if i % 3 == 0 {
                        0.12345679
                    } else {
                        i as f32 - 20.
                    }
                })
                .collect(),
        );
        raw.error_tolerance = Some(0.);
        clip.scalars = vec![curve((0..40).map(|i| (i % 2) as f32).collect()), raw];
        let r = certified(&sk, &clip, &CookConfig::default());
        let b = &r.bytes;
        assert_eq!(word(b, 16), 0);
        let sec = word(b, 28);
        let dir = word(b, sec + 5);
        for i in 0..3 {
            let fmt = 4 * word(b, dir + 8 * i + 3);
            let slot = 4 * word(b, dir + 8 * i + 4);
            assert_eq!(&b[fmt..fmt + 2], &[1, format::WIDTH_RAW]);
            assert_eq!(&b[slot + 2..slot + 4], &[0, 0]);
            assert_eq!(word(b, dir + 8 * i + 2), 33);
        }
        assert_eq!(r.max_scalar_error, 0.);
    }
    #[test]
    fn checkpoints_constants_step_and_binding_hash() {
        let (mut sk, mut clip) = rig(35);
        sk.parents.fill(NO_PARENT);
        clip.sample_rate_num = 2;
        for (i, j) in clip.joints.iter_mut().enumerate() {
            j.rotation = Some(Uniform(vec![Quat::from_xyzw(-1., 0., 0., 0.)]));
            j.translation = Some(if i % 2 == 0 {
                Uniform(vec![Vec3::Y])
            } else {
                Sparse {
                    times_sec: vec![0., 1.],
                    values: vec![Vec3::ZERO, Vec3::X],
                    in_tangents: None,
                    out_tangents: None,
                    interpolation: RawInterpolation::Step,
                }
            });
        }
        let mut mixed = curve(vec![1., 2., 3.]);
        mixed.per_interval_step = Some(vec![true, false]);
        clip.scalars = vec![mixed; 35];
        let cfg = CookConfig::default();
        let b = certified(&sk, &clip, &cfg).bytes;
        let classes = word(&b, 16);
        let checkpoints = classes + 15;
        assert_eq!(word(&b, checkpoints + 1), 32);
        assert_eq!(word(&b, checkpoints + 3), 16 | (16 << 16));
        assert_eq!(word(&b, classes + 11), 0xaaaa_aaaa);
        assert_eq!(word(&b, word(&b, 18)), 0x5555_5555);
        let meta = word(&b, word(&b, 28) + 2);
        assert_eq!(word(&b, meta + 12), 32);
        let digest = &b[44..52];
        sk.rest_pose[0].rotation = -Quat::IDENTITY;
        assert_eq!(digest, &certified(&sk, &clip, &cfg).bytes[44..52]);
        sk.skeleton_hash = Some(0x1122334455667788);
        assert_eq!(
            &certified(&sk, &clip, &cfg).bytes[44..52],
            &0x1122334455667788u64.to_le_bytes()
        );
    }
    #[test]
    fn sparse_linear_uses_shortest_arc_and_validates_times() {
        let (sk, mut clip) = rig(1);
        clip.sample_rate_num = 2;
        clip.joints[0].rotation = Some(Sparse {
            times_sec: vec![0., 1.],
            values: vec![Quat::IDENTITY, -Quat::from_rotation_z(0.4)],
            in_tangents: None,
            out_tangents: None,
            interpolation: RawInterpolation::Linear,
        });
        let cfg = CookConfig::default();
        let src = preprocess::prepare(&sk, &clip, &cfg).unwrap();
        assert!(
            math::quat_dot(src.bones[0].samples[1].rotation, Quat::from_rotation_z(0.2)) > 0.999999
        );
        if let Some(Sparse { times_sec, .. }) = &mut clip.joints[0].rotation {
            times_sec[1] = 0.;
        }
        assert!(cook(&sk, &clip, &cfg).is_err());
    }

    #[test]
    fn cross_segment_arc_recovery_preserves_unaffected_segment() {
        let (sk, mut clip) = rig(1);
        let turn = Quat::from_xyzw(-1., 0., 0., 0.);
        clip.joints[0].rotation = Some(Uniform(
            (0..48)
                .map(|f| if f < 16 { Quat::IDENTITY } else { turn })
                .collect(),
        ));
        let cfg = CookConfig::default();
        let src = preprocess::prepare(&sk, &clip, &cfg).unwrap();
        let initial = pack::pack(&src, &optimize::optimize(&src)).unwrap();
        let (report, failed, _) = verify::certify(&src, initial).unwrap();
        assert_eq!(failed, [vec![0], vec![0], vec![]]);
        assert!(report.max_bone_error_m > 0.05);
        let b = certified(&sk, &clip, &cfg).bytes;
        let dir = word(&b, 22);
        assert_eq!(word(&b, dir + 2), 128);
        assert_eq!(word(&b, dir + 10), 128);
        assert_eq!(word(&b, dir + 18), 0);
    }
    #[test]
    fn near_uniform_projection_respects_contact_tolerance() {
        let (sk, mut clip) = rig(1);
        clip.joints[0].scale = Some(Uniform(vec![Vec3::new(1., 1.001, 1.), Vec3::splat(2.)]));
        let cfg = CookConfig::default();
        let r = certified(&sk, &clip, &cfg);
        assert_ne!(word(&r.bytes, 3) as u32 & req::UNIFORM_SCALE, 0);
        assert!(r.max_bone_error_m > 1e-5);
        let contact = CookConfig {
            default_precision: BonePrecisionPreset::PrecisionContact,
            ..cfg
        };
        let r = certified(&sk, &clip, &contact);
        assert_eq!(word(&r.bytes, 3) as u32 & req::UNIFORM_SCALE, 0);
        assert!(r.max_bone_error_m <= 1e-5);
    }
    #[test]
    fn compensated_fk_removes_parent_shear_while_preserving_offset() {
        let (sk, mut clip) = rig(3);
        let turn = Quat::from_xyzw(0.0, 0.0, 0.6, 0.8);
        clip.joints[0].scale = Some(Uniform(vec![Vec3::new(3., 1., 0.5)]));
        clip.joints[1].translation = Some(Uniform(vec![Vec3::X]));
        clip.joints[1].rotation = Some(Uniform(vec![turn]));
        clip.joints[2].translation = Some(Uniform(vec![Vec3::X]));
        for (mode, expected_child2_x) in [
            (ScaleInheritance::FullAffine, 3.0 + 3.0 * 0.28),
            (ScaleInheritance::IgnoreParentScale, 3.0 + 0.28),
        ] {
            let cfg = CookConfig {
                scale_inheritance: mode,
                ..Default::default()
            };
            let src = preprocess::prepare(&sk, &clip, &cfg).unwrap();
            let models = error_metric::fk(&src, |j| src.bones[j].samples[0]);
            // Direct child stays attached at scaled parent offset (3, 0, 0) in both modes:
            assert!((error_metric::extent(models[1], 0.).0.0[0] - 3.0).abs() < 1e-6);
            // Grandchild offset along rotated child X sees parent scale ONLY in FullAffine:
            assert!((error_metric::extent(models[2], 0.).0.0[0] - expected_child2_x).abs() < 1e-5);
        }
    }
    #[test]
    fn raw_binding_hash_and_floored_default_survive_real_sampling() {
        let (mut sk, mut clip) = rig(1);
        sk.rest_pose[0].scale = Vec3::new(-0., 2., 3.);
        clip.default_pose_source = DefaultPoseSource::SkeletonBindPose;
        clip.duration_sec = Some(0.);
        let hash = compute_skeleton_hash(&sk);
        for scale_floor in [1e-4, 0.01] {
            let cfg = CookConfig {
                scale_floor,
                ..Default::default()
            };
            let r = certified(&sk, &clip, &cfg);
            let view = prepose::ClipView::parse(&r.bytes).unwrap();
            assert_eq!(view.header().skeleton_hash, hash);
            assert_ne!(
                word(&r.bytes, word(&r.bytes, 16) + 2) & 3,
                format::SubTrackClass::Default as usize
            );
            let rest = prepose::LocalPose::from_transforms(&sk.rest_pose);
            let mut pose = prepose::LocalPose::identity(1, true);
            view.sample_pose(
                prepose::SampleTime::ZERO,
                prepose::ClipBindingRef::Identity { joint_count: 1 },
                Some(rest.as_ref()),
                &mut pose.as_mut(),
            )
            .unwrap();
            assert_eq!(pose.as_ref().scale(0), Vec3::new(-scale_floor, 2., 3.));
        }
        sk.skeleton_hash = Some(42);
        assert_eq!(compute_skeleton_hash(&sk), hash);
        sk.rest_pose[0].scale.x = -1e-4;
        assert_ne!(compute_skeleton_hash(&sk), hash);
    }

    #[test]
    fn runtime_rounding_rejects_fold_and_preserves_scalar_compression() {
        let (mut sk, mut clip) = rig(2);
        clip.default_pose_source = DefaultPoseSource::SkeletonBindPose;
        sk.rest_pose[0].translation.x = 4096.;
        sk.rest_pose[1].translation.x = 0.00022;
        clip.joints[1].translation = Some(Uniform(vec![Vec3::X * 0.00027]));
        clip.scalars.push(curve(vec![0., 1.]));
        for scale_inheritance in [
            ScaleInheritance::FullAffine,
            ScaleInheritance::IgnoreParentScale,
        ] {
            let cfg = CookConfig {
                scale_inheritance,
                ..Default::default()
            };
            let src = preprocess::prepare(&sk, &clip, &cfg).unwrap();
            let bytes = pack::pack(&src, &optimize::optimize(&src)).unwrap();
            let (r, failed, _) = verify::certify(&src, bytes).unwrap();
            assert_eq!(failed, [vec![1]]);
            assert_eq!(r.max_bone_error_m, 1. / 2048.);
            let r = certified(&sk, &clip, &cfg);
            assert_eq!(r.max_bone_error_m, 0.);
            let scalar_dir = word(&r.bytes, word(&r.bytes, 28) + 5);
            assert_eq!(word(&r.bytes, scalar_dir + 2), 1);
        }
    }

    #[test]
    fn nonfinite_runtime_models_cannot_be_certified() {
        let (sk, mut clip) = rig(2);
        for joint in &mut clip.joints {
            joint.scale = Some(Uniform(vec![Vec3::splat(1e20)]));
        }
        let cfg = CookConfig {
            emit_bnds: false,
            ..Default::default()
        };
        let r = cook(&sk, &clip, &cfg).unwrap();
        assert_eq!(r.precision_outcome, PrecisionOutcome::BestEffortExceeded);
        assert!(r.max_bone_error_m.is_infinite());
        assert!(matches!(
            cook(&sk, &clip, &CookConfig::default()),
            Err(CookError::Overflow)
        ));
    }

    #[test]
    fn loop_trimming_respects_arc_reflection_and_scalar_budget() {
        let (sk, mut clip) = rig(1);
        clip.looping = true;
        let cfg = CookConfig {
            deduplicate_loop_end_frame: true,
            ..Default::default()
        };
        let turn = Quat::from_xyzw(1., 0., 0., 0.);
        clip.joints[0].rotation = Some(Uniform(vec![Quat::IDENTITY, turn, -Quat::IDENTITY]));
        assert_eq!(word(&certified(&sk, &clip, &cfg).bytes, 6), 3);
        clip.joints[0].rotation = None;
        clip.joints[0].scale = Some(Uniform(vec![Vec3::splat(1e-4), Vec3::splat(-1e-4)]));
        assert_eq!(word(&certified(&sk, &clip, &cfg).bytes, 6), 2);
        clip.joints[0].scale = None;
        clip.scalars = vec![RawScalarTrack {
            error_tolerance: Some(0.125),
            ..curve(vec![0.125, 0.125, 0.25])
        }];
        assert_eq!(word(&certified(&sk, &clip, &cfg).bytes, 6), 3);
        // Trimming and folding each fit separately, but the original endpoint
        // would miss the tolerance if both were accepted together.
        clip.scalars[0].values = Uniform(vec![0.12, 0.1, 0.14]);
        let src = preprocess::prepare(&sk, &clip, &cfg).unwrap();
        assert_eq!(src.n, 2);
        let (r, _, _) =
            verify::certify(&src, pack::pack(&src, &optimize::optimize(&src)).unwrap()).unwrap();
        assert_eq!(r.precision_outcome, PrecisionOutcome::BestEffortExceeded);
        assert_eq!(word(&certified(&sk, &clip, &cfg).bytes, 6), 3);
    }

    fn root_track(positions: Vec<f32>, cycle: Option<f32>) -> RawRootMotion {
        RawRootMotion {
            translations: Uniform(positions.into_iter().map(|x| Vec3::X * x).collect()),
            rotations: Uniform(vec![Quat::IDENTITY]),
            step: false,
            cycle_override: cycle.map(|x| (Vec3::X * x, Quat::IDENTITY)),
        }
    }
    #[test]
    fn single_frame_root_interpolates_toward_cycle_override() {
        let (sk, mut clip) = rig(0);
        clip.looping = true;
        clip.root_motion = Some(root_track(vec![5.], Some(4.)));
        let r = certified(&sk, &clip, &CookConfig::default());
        let view = prepose::ClipView::parse(&r.bytes).unwrap();
        assert_eq!(
            view.sample_root(prepose::SampleTime::new(0, 32768))
                .unwrap()
                .0,
            Vec3::X * 7.
        );
    }

    #[test]
    fn rotated_large_cycle_keeps_seam_and_inverse_in_binary64() {
        let (sk, mut clip) = rig(0);
        clip.looping = true;
        let turn = Quat::from_rotation_z(core::f32::consts::FRAC_PI_2);
        let mut root = root_track(vec![0., 0.], None);
        root.rotations = Uniform(vec![turn]);
        root.cycle_override = Some((Vec3::X * 128., turn));
        clip.root_motion = Some(root);
        let r = certified(&sk, &clip, &CookConfig::default());
        let view = prepose::ClipView::parse(&r.bytes).unwrap();
        let mid = view
            .sample_root(prepose::SampleTime::new(1, 32768))
            .unwrap()
            .0;
        assert!(math::vec3_length(mid - Vec3::Y * 64.) < 1e-5);
        let back = view
            .sample_root_delta(
                prepose::RootTime::ZERO,
                prepose::RootTime::new(-1, prepose::SampleTime::ZERO),
            )
            .unwrap();
        assert!(math::vec3_length(back.translation - Vec3::Y * 128.) < 1e-5);
    }

    #[test]
    fn root_seam_and_cycles_are_checked_before_shipping() {
        let (sk, mut clip) = rig(0);
        clip.looping = true;
        let cfg = CookConfig {
            deduplicate_loop_end_frame: true,
            ..Default::default()
        };
        for (positions, cycle, n) in [
            (vec![0., 1., 2.], Some(3.), 3),
            (vec![0., 1.], None, 2),
            (vec![0., 1., 2.], Some(2.), 2),
        ] {
            clip.root_motion = Some(root_track(positions, cycle));
            assert_eq!(word(&certified(&sk, &clip, &cfg).bytes, 6), n);
        }
        // Seam midpoint is 3.7e38 > f32::MAX, so even binary64 interpolation overflows on narrow.
        clip.root_motion = Some(root_track(vec![2e38, 2e38], Some(3.4e38)));
        assert!(matches!(cook(&sk, &clip, &cfg), Err(CookError::Overflow)));
        // STEP avoids seam composition, but inverting this cycle still overflows.
        let mut root = root_track(vec![0., 0.], None);
        root.step = true;
        root.cycle_override = Some((
            Vec3::new(3e38, 3e38, 0.),
            Quat::from_rotation_z(core::f32::consts::FRAC_PI_4),
        ));
        clip.root_motion = Some(root);
        assert!(matches!(cook(&sk, &clip, &cfg), Err(CookError::Overflow)));
    }

    #[test]
    fn ntsc_step_and_cubic_negative_zero_survive_resampling() {
        let (sk, mut clip) = rig(1);
        clip.sample_rate_num = 24000;
        clip.sample_rate_den = 1001;
        clip.joints[0].translation = Some(Sparse {
            times_sec: vec![0., 0.375375],
            values: vec![Vec3::ZERO, Vec3::X],
            in_tangents: None,
            out_tangents: None,
            interpolation: RawInterpolation::Step,
        });
        clip.joints[0].scale = Some(Sparse {
            times_sec: vec![0., 0.375375],
            values: vec![Vec3::new(-0., 1., 1.); 2],
            in_tangents: Some(vec![Vec3::ZERO; 2]),
            out_tangents: Some(vec![Vec3::ZERO; 2]),
            interpolation: RawInterpolation::CubicSpline,
        });
        let cfg = CookConfig::default();
        let r = certified(&sk, &clip, &cfg);
        let view = prepose::ClipView::parse(&r.bytes).unwrap();
        assert_eq!(view.header().logical_frames, 10);
        for f in 0..10 {
            let x = view
                .sample_joint(prepose::SampleTime::new(f, 0), 0, None)
                .unwrap();
            assert_eq!(x.translation, if f == 9 { Vec3::X } else { Vec3::ZERO });
            assert_eq!(x.scale.x, -cfg.scale_floor);
        }
    }

    #[test]
    fn bounds_capture_quarter_frame_scale_products_in_both_directions() {
        let (mut sk, mut clip) = rig(4);
        sk.bone_shell_radii = Some(vec![0.001, 0.001, 0.001, 1.]);
        for reverse in [false, true] {
            for (j, joint) in clip.joints.iter_mut().enumerate() {
                let mut keys = vec![Vec3::ONE, Vec3::splat(0.01)];
                if (j == 3) != reverse {
                    keys.reverse();
                }
                joint.scale = Some(Uniform(keys));
            }
            let report = certified(&sk, &clip, &CookConfig::default());
            let view = prepose::ClipView::parse(&report.bytes).unwrap();
            let time = prepose::SampleTime::new(0, if reverse { 49152 } else { 16384 });
            let radius: f32 = (0..4)
                .map(|j| view.sample_joint(time, j, None).unwrap().scale.x)
                .product();
            assert!(radius > 0.1);
            assert!(view.segment_bounds(0).unwrap().radius >= radius);
        }
    }

    #[test]
    fn bounds_cover_quarter_turns_hidden_at_the_midpoint() {
        let (sk, mut clip) = rig(5);
        for joint in &mut clip.joints[..4] {
            joint.rotation = Some(Uniform(vec![
                Quat::IDENTITY,
                Quat::from_xyzw(0., 0., 1., 0.),
            ]));
        }
        clip.joints[4].translation = Some(Uniform(vec![Vec3::X]));
        // Four coaxial half turns return the tip to +X at the midpoint.
        // Both quarter probes move it to the opposite side of the root.
        for additive in [false, true] {
            if additive {
                clip.additive_mode = AdditiveMode::LocalRightMul;
                clip.additive_base = Some(RawAdditiveBase::Tracks(core::mem::replace(
                    &mut clip.joints,
                    vec![RawJointTrack::default(); 5],
                )));
                clip.duration_sec = Some(1. / 30.);
            }
            let report = certified(&sk, &clip, &CookConfig::default());
            let sphere = prepose::ClipView::parse(&report.bytes)
                .unwrap()
                .segment_bounds(0)
                .unwrap();
            for fraction in [0.25, 0.75] {
                let turn =
                    math::quat_nlerp(Quat::IDENTITY, Quat::from_xyzw(0., 0., 1., 0.), fraction);
                let tip = (0..4).fold(Vec3::X, |p, _| math::quat_mul_vec3(turn, p));
                assert!(math::vec3_length(tip - sphere.center) <= sphere.radius);
            }
        }
    }

    #[test]
    fn bounds_cover_interior_extrema_and_segment_seams() {
        let (sk, mut clip) = rig(2);
        for n in [2, 17] {
            let mut scale = vec![Vec3::ONE; n];
            scale[n - 1] = Vec3::splat(4.);
            let mut position = vec![Vec3::X * 4.; n];
            position[n - 1] = Vec3::X;
            clip.looping = true;
            clip.joints[0].scale = Some(Uniform(scale));
            clip.joints[1].translation = Some(Uniform(position));
            let cfg = CookConfig {
                segment_shift: Some(4),
                ..Default::default()
            };
            let r = certified(&sk, &clip, &cfg);
            let view = prepose::ClipView::parse(&r.bytes).unwrap();
            for i in 0..view.header().segment_count {
                let sphere = view.segment_bounds(i).unwrap();
                assert!(sphere.center.x + sphere.radius > 6.25);
            }
        }
        clip.joints[0].translation = Some(Uniform(vec![Vec3::X * 65536.]));
        let r = certified(&sk, &clip, &CookConfig::default());
        let bounds = prepose::ClipView::parse(&r.bytes)
            .unwrap()
            .segment_bounds(0)
            .unwrap();
        assert!(bounds.center.x + bounds.radius > 65536. + 6.25);
    }

    #[test]
    fn additive_half_turn_keeps_authored_direction_at_half_weight() {
        let (sk, mut clip) = rig(1);
        clip.default_pose_source = DefaultPoseSource::AdditiveIdentity;
        let q = Quat::from_xyzw(-1., 0., 0., 0.);
        clip.joints[0].rotation = Some(Uniform(vec![q]));
        for mode in [AdditiveMode::LocalRightMul, AdditiveMode::MeshSpace] {
            clip.additive_mode = mode;
            let r = certified(&sk, &clip, &CookConfig::default());
            let view = prepose::ClipView::parse(&r.bytes).unwrap();
            let decoded = view
                .sample_joint(prepose::SampleTime::ZERO, 0, None)
                .unwrap()
                .rotation;
            assert_eq!(decoded, q);
            assert!(math::quat_nlerp(Quat::IDENTITY, decoded, 0.5).x < 0.);
            assert_eq!(
                r.bytes[4 * word(&r.bytes, word(&r.bytes, 22) + 3)],
                format::WIDTH_QUAT_F32
            );
        }
    }

    #[test]
    fn working_set_and_output_limits_are_structured() {
        let (sk, mut clip) = rig(256);
        clip.duration_sec = Some(999999. / 30.);
        assert!(matches!(
            cook(&sk, &clip, &CookConfig::default()),
            Err(CookError::WorkingSetExceeded { .. })
        ));
        let (sk, mut clip) = rig(0);
        clip.scalars = vec![curve(vec![0., 1.])];
        let cfg = CookConfig {
            max_working_bytes: 1,
            ..Default::default()
        };
        assert!(matches!(
            cook(&sk, &clip, &cfg),
            Err(CookError::WorkingSetExceeded { max_bytes: 1, .. })
        ));
        let cfg = CookConfig {
            max_output_bytes: 1,
            ..Default::default()
        };
        let expected = certified(&sk, &clip, &CookConfig::default()).total_bytes as u64;
        assert_eq!(
            cook(&sk, &clip, &cfg).unwrap_err(),
            CookError::OutputSizeExceeded {
                actual_bytes: expected,
                max_bytes: 1
            }
        );
    }

    #[test]
    fn compensated_shell_growth_is_linear_and_stripping_preserves_signs() {
        let (sk, mut clip) = rig(16);
        for b in &mut clip.joints {
            b.translation = Some(Uniform(vec![Vec3::X]));
            b.scale = Some(Uniform(vec![Vec3::splat(2.)]));
        }
        let cfg = CookConfig {
            scale_inheritance: ScaleInheritance::IgnoreParentScale,
            enable_frame_stripping: true,
            ..Default::default()
        };
        let src = preprocess::prepare(&sk, &clip, &cfg).unwrap();
        assert!((src.bones[0].shell - 30.06).abs() < 1e-6);
        let (sk, mut clip) = rig(1);
        let a = Vec3::splat(1e-4);
        clip.joints[0].scale = Some(Uniform(vec![a, -a, a]));
        let r = certified(&sk, &clip, &cfg);
        assert_eq!(word(&r.bytes, word(&r.bytes, 22) + 1), 7);
    }

    #[test]
    fn rejected_stripping_retries_full_grid_before_raw_widths() {
        let (sk, mut clip) = rig(1);
        // The midpoint fits the stripping budget on its own. Folding T first
        // leaves too little room to omit the scale key at any bit rate.
        clip.joints[0].translation = Some(Uniform(vec![Vec3::X * 0.00009]));
        clip.joints[0].scale = Some(Uniform(vec![
            Vec3::ONE,
            Vec3::splat(1.5009),
            Vec3::splat(2.),
        ]));
        let cfg = CookConfig {
            enable_frame_stripping: true,
            ..Default::default()
        };
        let src = preprocess::prepare(&sk, &clip, &cfg).unwrap();
        assert!(error_metric::Grid::new(&src, 0..5).strip_ok(0, 0b101, 3));
        let plan = optimize::optimize(&src);
        assert_eq!(plan.tracks[T].class, format::SubTrackClass::Default);
        assert_eq!(plan.segments[0].mask, 0b111);
        assert!(plan.segments[0].data[S].as_ref().unwrap().fmt < format::WIDTH_RAW);
        certified(&sk, &clip, &cfg);
    }

    #[test]
    fn uniform_flag_uses_folded_scales_even_with_three_components() {
        let (sk, mut clip) = rig(1);
        clip.joints[0].scale = Some(Uniform(vec![Vec3::new(0.998, 1.002, 1.)]));
        let r = certified(&sk, &clip, &CookConfig::default());
        assert_eq!(word(&r.bytes, 3) as u32 & req::UNIFORM_SCALE, 0);
        assert_ne!(word(&r.bytes, 4) as u32 & opt::UNIFORM_SCALE_ONLY, 0);
    }
}
