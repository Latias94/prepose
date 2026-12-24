//! Deterministic offline animation compression and byte-level certification for `pclip` v0.1.
#![forbid(unsafe_code)]
#![cfg_attr(docsrs, feature(doc_cfg))]

mod error_metric;
mod input;
mod metadata;
mod optimize;
mod pack;
mod preprocess;
mod quantize;
mod verify;

pub use glam::{Quat, Vec3};
pub use input::*;
pub use prepose;
use prepose::math;
pub use prepose::{AdditiveMode, DefaultPoseSource, ScaleInheritance, Transform};
use preprocess::SourceClip;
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
pub fn cook(skeleton: &RawSkeleton, clip: &RawClip, config: &CookConfig) -> Result<CookReport> {
    let source = preprocess::prepare(skeleton, clip, config)?;
    let mut plan = optimize::optimize(&source);
    let (report, failed) = verify::certify(&source, pack::pack(&source, &plan)?)?;
    if report.precision_outcome == PrecisionOutcome::Certified {
        return Ok(report);
    }
    // A shared or wrapped midpoint can exceed the budget even when the two
    // independent segment searches succeeded. Retry only the affected spans.
    if failed.contains(&false) {
        optimize::recover_segments(&source, &mut plan, &failed);
        let (repaired, _) = verify::certify(&source, pack::pack(&source, &plan)?)?;
        if repaired.precision_outcome == PrecisionOutcome::Certified {
            return Ok(repaired);
        }
    }
    // Release global folds too. Never loop if wire sanitization is itself lossy.
    drop(plan);
    let recovery = optimize::lossless(&source);
    let (report, _) = verify::certify(&source, pack::pack(&source, &recovery)?)?;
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
        assert_eq!(b[4 * word(&b, word(&b, 22) + 3)], format::WIDTH_QUAT_F32);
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
        let (r, _) = verify::certify(&src, bytes).unwrap();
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
        let (report, failed) = verify::certify(&src, initial).unwrap();
        assert_eq!(failed, [true, true, false]);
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
}
