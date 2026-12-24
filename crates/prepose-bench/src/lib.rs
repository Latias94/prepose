//! Shared procedural humanoid rigs, deterministic BLAKE3 pose hashing, and 3D regression helpers.

#![forbid(unsafe_code)]

#[cfg(feature = "gltf-fixtures")]
pub mod gltf_loader;
pub mod parity;

use glam::{Affine3A, Mat4, Quat, Vec3};
use prepose::{DualQuat, JointVelocity, LocalPoseRef, NO_PARENT, RootMotionDelta, Transform, math};
use prepose_cook::{
    BonePrecisionPreset, CookConfig, CookReport, PrecisionOutcome, RawClip, RawJointTrack,
    RawKeyframeTrack, RawRootMotion, RawScalarTrack, RawSkeleton, cook,
};

/// Canonical procedural humanoid fixture bundle with layered precision presets, root motion,
/// and synchronized morph/IK scalar curves.
#[derive(Clone, Debug)]
pub struct HumanoidFixture {
    /// Topological parent-before-child skeleton.
    pub skeleton: RawSkeleton,
    /// Raw clip ready for [`prepose_cook::cook`].
    pub clip: RawClip,
    /// Default layered precision cook configuration.
    pub config: CookConfig,
    /// Inverse bind matrices matching the rest pose.
    pub inverse_bind: Vec<Affine3A>,
}

/// Small deterministic SplitMix64 PRNG (zero external RNG dependencies).
#[derive(Copy, Clone, Debug)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    /// Seed a deterministic PRNG.
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Generate the next `u64`.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Deterministic float in `[-1.0, 1.0]`.
    pub fn next_signed_f32(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        ((bits as f32) / 16_777_215.0) * 2.0 - 1.0
    }
}

/// Build a realistic multi-limb procedural humanoid rig and animated clip.
///
/// Supports arbitrary `joint_count >= 6` (typically `24`, `65`, or `128`):
/// - Joint `0`: Pelvis (`PrecisionContact`)
/// - Spine/Neck/Head chain, Left/Right legs ending in `PrecisionContact` feet,
///   Left/Right arms ending in `SocketAttachment` hands (`0.75 m` weapon/socket shell),
///   plus remaining fingers/hair/cape bones (`Cosmetic` or `StandardLimb`).
pub fn make_humanoid_fixture(
    joint_count: usize,
    frames: usize,
    seed: u64,
    with_non_unit_scale: bool,
) -> HumanoidFixture {
    assert!(joint_count >= 6, "humanoid fixture requires >= 6 joints");
    let mut rng = SplitMix64::new(seed);
    let mut parents = Vec::with_capacity(joint_count);
    let mut rest_pose = Vec::with_capacity(joint_count);
    let mut per_bone_precision = Vec::new();

    // 0: pelvis
    parents.push(NO_PARENT);
    rest_pose.push(Transform::new(
        Vec3::new(0.0, 0.95, 0.0),
        Quat::IDENTITY,
        Vec3::ONE,
    ));
    per_bone_precision.push((0_u16, BonePrecisionPreset::PrecisionContact));

    // Build branching humanoid topology:
    // 1..=3: spine0, spine1, head
    // 4..=5: left leg (hip->foot), right leg (hip->foot) if small, or 4-joint legs/arms for larger rigs
    let leg_len: usize = if joint_count >= 24 { 4 } else { 1 };
    let arm_len: usize = if joint_count >= 24 { 4 } else { 1 };
    let spine_len: usize = if joint_count >= 24 { 4 } else { 3 };

    let mut spine_top = 0_u16;
    for s in 0..spine_len {
        if parents.len() >= joint_count {
            break;
        }
        let j = parents.len() as u16;
        parents.push(spine_top);
        rest_pose.push(Transform::new(
            Vec3::new(0.0, 0.16, 0.0),
            Quat::IDENTITY,
            Vec3::ONE,
        ));
        spine_top = j;
        if s == spine_len - 1 {
            per_bone_precision.push((
                j,
                BonePrecisionPreset::SocketAttachment { shell_radius: 0.4 },
            ));
        }
    }

    // Left and right legs from pelvis (0)
    for side in [-1.0_f32, 1.0_f32] {
        let mut p = 0_u16;
        for seg in 0..leg_len {
            if parents.len() >= joint_count {
                break;
            }
            let j = parents.len() as u16;
            parents.push(p);
            let offset = if seg == 0 {
                Vec3::new(side * 0.11, -0.05, 0.0)
            } else if seg == leg_len - 1 {
                Vec3::new(0.0, -0.08, 0.12)
            } else {
                Vec3::new(0.0, -0.38, 0.0)
            };
            rest_pose.push(Transform::new(offset, Quat::IDENTITY, Vec3::ONE));
            if seg >= leg_len.saturating_sub(2) {
                per_bone_precision.push((j, BonePrecisionPreset::PrecisionContact));
            }
            p = j;
        }
    }

    // Left and right arms from upper spine
    let chest = spine_top.saturating_sub(1);
    for side in [-1.0_f32, 1.0_f32] {
        let mut p = chest;
        for seg in 0..arm_len {
            if parents.len() >= joint_count {
                break;
            }
            let j = parents.len() as u16;
            parents.push(p);
            let offset = if seg == 0 {
                Vec3::new(side * 0.18, 0.04, 0.0)
            } else {
                Vec3::new(side * 0.25, 0.0, 0.0)
            };
            rest_pose.push(Transform::new(offset, Quat::IDENTITY, Vec3::ONE));
            if seg == arm_len - 1 {
                per_bone_precision.push((
                    j,
                    BonePrecisionPreset::SocketAttachment { shell_radius: 0.75 },
                ));
            }
            p = j;
        }
    }

    // Remaining joints: fingers / hair / cape chains attached under chest/head/arms
    while parents.len() < joint_count {
        let j = parents.len() as u16;
        let chain_idx = (j as usize) % 6;
        let p = if chain_idx == 0 { spine_top } else { j - 1 };
        parents.push(p);
        rest_pose.push(Transform::new(
            Vec3::new(0.0, -0.05, -0.03),
            Quat::IDENTITY,
            Vec3::ONE,
        ));
        per_bone_precision.push((j, BonePrecisionPreset::Cosmetic));
    }

    // Deterministic smooth multi-frequency motions per joint
    let mut joints = Vec::with_capacity(joint_count);
    for j in 0..joint_count {
        let phase_x = rng.next_signed_f32() * 0.5;
        let phase_y = rng.next_signed_f32() * 0.5;
        let phase_z = rng.next_signed_f32() * 0.5;
        let freq = 1.0 + (j % 4) as f32 * 0.5;
        let amp = if j == 0 {
            0.12
        } else if j < 18 {
            0.35
        } else {
            0.22
        };

        // Leave ~25% of distal cosmetic joints at rest pose to exercise Default folding
        let is_static_rest = j >= 24 && (j % 4 == 0);
        let is_constant = j >= 24 && (j % 4 == 1);

        let rotation = if is_static_rest {
            None
        } else if is_constant {
            let q = algebraic_quat(0.15 * phase_x, -0.1 * phase_y, 0.2 * phase_z);
            Some(RawKeyframeTrack::Uniform(vec![q; frames]))
        } else {
            let samples = (0..frames)
                .map(|f| {
                    let u = if frames > 1 {
                        f as f32 / frames as f32
                    } else {
                        0.0
                    };
                    algebraic_quat(
                        amp * smooth_sin(freq * u + phase_x),
                        0.6 * amp * smooth_cos(freq * u + phase_y),
                        0.5 * amp * smooth_sin(2.0 * freq * u + phase_z),
                    )
                })
                .collect();
            Some(RawKeyframeTrack::Uniform(samples))
        };

        let translation = if j == 0 {
            let samples = (0..frames)
                .map(|f| {
                    let u = if frames > 1 {
                        f as f32 / frames as f32
                    } else {
                        0.0
                    };
                    Vec3::new(
                        0.04 * smooth_sin(u),
                        0.95 + 0.05 * smooth_cos(2.0 * u),
                        0.03 * smooth_cos(u),
                    )
                })
                .collect();
            Some(RawKeyframeTrack::Uniform(samples))
        } else {
            None
        };

        let scale = if with_non_unit_scale && (j == 1 || j == 4) {
            let samples = (0..frames)
                .map(|f| {
                    let u = if frames > 1 {
                        f as f32 / frames as f32
                    } else {
                        0.0
                    };
                    let s = 1.0 + 0.08 * smooth_sin(u);
                    if j == 1 {
                        Vec3::new(s, 1.0 / s, 1.0)
                    } else {
                        Vec3::splat(s)
                    }
                })
                .collect();
            Some(RawKeyframeTrack::Uniform(samples))
        } else {
            None
        };

        joints.push(RawJointTrack {
            rotation,
            translation,
            scale,
        });
    }

    // Root motion moving smoothly forward along +Z with gentle yaw
    let root_t: Vec<Vec3> = (0..frames)
        .map(|f| {
            let frac = f as f32 / (frames.max(1) as f32);
            Vec3::new(0.15 * smooth_sin(frac), 0.0, frac * 2.4)
        })
        .collect();
    let root_q: Vec<Quat> = (0..frames)
        .map(|f| {
            let frac = f as f32 / (frames.max(1) as f32);
            algebraic_quat(0.0, 0.25 * smooth_sin(frac), 0.0)
        })
        .collect();

    // Synchronized morph / IK weight scalar curves (Default, Constant, Linear, Step, Mixed)
    let scalars = vec![
        RawScalarTrack {
            values: RawKeyframeTrack::Uniform(vec![0.0; frames]),
            error_tolerance: Some(1e-4),
            per_interval_step: None,
        },
        RawScalarTrack {
            values: RawKeyframeTrack::Uniform(vec![0.75; frames]),
            error_tolerance: Some(1e-4),
            per_interval_step: None,
        },
        RawScalarTrack {
            values: RawKeyframeTrack::Uniform(
                (0..frames)
                    .map(|f| {
                        let u = f as f32 / frames.max(1) as f32;
                        0.5 + 0.5 * smooth_sin(u)
                    })
                    .collect(),
            ),
            error_tolerance: Some(1e-4),
            per_interval_step: None,
        },
        RawScalarTrack {
            values: RawKeyframeTrack::Uniform(
                (0..frames)
                    .map(|f| if f % 8 < 4 { 1.0 } else { 0.0 })
                    .collect(),
            ),
            error_tolerance: Some(1e-4),
            per_interval_step: Some(vec![true; frames]),
        },
        RawScalarTrack {
            values: RawKeyframeTrack::Uniform(
                (0..frames)
                    .map(|f| (f as f32 / frames.max(1) as f32) * 2.0)
                    .collect(),
            ),
            error_tolerance: Some(1e-4),
            per_interval_step: Some((0..frames).map(|f| f % 5 == 0).collect()),
        },
    ];

    // Compute exact model-space inverse bind matrices for rest pose
    let mut bind_models = vec![Affine3A::IDENTITY; joint_count];
    for j in 0..joint_count {
        let local = math::affine_from_trs(
            rest_pose[j].translation,
            rest_pose[j].rotation,
            rest_pose[j].scale,
        );
        bind_models[j] = if parents[j] == NO_PARENT {
            local
        } else {
            math::affine_mul(bind_models[parents[j] as usize], local)
        };
    }
    let inverse_bind = bind_models
        .into_iter()
        .map(|m| Affine3A::from_translation((-m.translation).into()))
        .collect();

    let skeleton = RawSkeleton {
        parents,
        rest_pose,
        bone_shell_radii: None,
        skeleton_hash: None,
    };
    let clip = RawClip {
        sample_rate_num: 30,
        sample_rate_den: 1,
        duration_sec: None,
        looping: true,
        default_pose_source: prepose::DefaultPoseSource::SkeletonBindPose,
        additive_mode: prepose::AdditiveMode::None,
        additive_base: None,
        joints,
        root_motion: Some(RawRootMotion {
            translations: RawKeyframeTrack::Uniform(root_t),
            rotations: RawKeyframeTrack::Uniform(root_q),
            step: false,
            cycle_override: Some((Vec3::new(0.0, 0.0, 2.4), Quat::IDENTITY)),
        }),
        scalars,
    };
    let config = CookConfig {
        per_bone_precision,
        emit_bnds: true,
        emit_bfsl: true,
        ..Default::default()
    };

    HumanoidFixture {
        skeleton,
        clip,
        config,
        inverse_bind,
    }
}

/// Cook a [`HumanoidFixture`] and assert [`PrecisionOutcome::Certified`].
pub fn cook_fixture(fixture: &HumanoidFixture) -> CookReport {
    let report = cook(&fixture.skeleton, &fixture.clip, &fixture.config)
        .expect("fixture cook should succeed");
    assert_eq!(
        report.precision_outcome,
        PrecisionOutcome::Certified,
        "fixture exceeded precision budget: ratio={}",
        report.max_normalized_error_ratio
    );
    report
}

/// Pure polynomial `C^1` smooth periodic wave (period 1.0, range `[-1, 1]`, zero host `libm`).
pub fn smooth_sin(cycles: f32) -> f32 {
    let wrapped = cycles - (cycles as i32) as f32;
    let p = if wrapped < 0.0 {
        wrapped + 1.0
    } else {
        wrapped
    };
    if p < 0.5 {
        let t = p * 2.0;
        4.0 * t * (1.0 - t)
    } else {
        let t = (p - 0.5) * 2.0;
        -(4.0 * t * (1.0 - t))
    }
}

/// Phase-shifted pure polynomial `C^1` wave (zero host `libm`).
pub fn smooth_cos(cycles: f32) -> f32 {
    smooth_sin(cycles + 0.25)
}

/// Cross-OS bit-exact algebraic unit quaternion (Cayley map + `prepose::math::quat_safe_norm`,
/// zero host `sin`/`cos` libm calls).
pub fn algebraic_quat(rx: f32, ry: f32, rz: f32) -> Quat {
    math::quat_safe_norm(
        Quat::from_xyzw(rx * 0.5, ry * 0.5, rz * 0.5, 1.0),
        Quat::IDENTITY,
    )
}

/// Feed every bit of a [`LocalPoseRef`] into a BLAKE3 hasher (including padding lanes).
pub fn hash_local_pose(hasher: &mut blake3::Hasher, pose: LocalPoseRef<'_>) {
    hasher.update(&(pose.joint_count() as u64).to_le_bytes());
    hasher.update(&[u8::from(pose.all_scales_unit())]);
    for b in pose.tr_blocks() {
        for arr in [&b.tx, &b.ty, &b.tz, &b.rx, &b.ry, &b.rz, &b.rw] {
            for &v in arr {
                hasher.update(&v.to_le_bytes());
            }
        }
    }
    if !pose.all_scales_unit()
        && let Some(scales) = pose.scale_blocks()
    {
        for b in scales {
            for arr in [&b.sx, &b.sy, &b.sz] {
                for &v in arr {
                    hasher.update(&v.to_le_bytes());
                }
            }
        }
    }
}

/// Feed every bit of a [`Mat4`] slice into a BLAKE3 hasher.
pub fn hash_mat4s(hasher: &mut blake3::Hasher, mats: &[Mat4]) {
    for m in mats {
        for v in m.to_cols_array() {
            hasher.update(&v.to_le_bytes());
        }
    }
}

/// Feed every bit of a [`DualQuat`] slice into a BLAKE3 hasher.
pub fn hash_dual_quats(hasher: &mut blake3::Hasher, dqs: &[DualQuat]) {
    for dq in dqs {
        for v in dq.real.to_array() {
            hasher.update(&v.to_le_bytes());
        }
        for v in dq.dual.to_array() {
            hasher.update(&v.to_le_bytes());
        }
    }
}

/// Feed a [`RootMotionDelta`] into a BLAKE3 hasher.
pub fn hash_root_delta(hasher: &mut blake3::Hasher, delta: RootMotionDelta) {
    for v in delta.translation.to_array() {
        hasher.update(&v.to_le_bytes());
    }
    for v in delta.rotation.to_array() {
        hasher.update(&v.to_le_bytes());
    }
}

/// Feed every bit of a [`JointVelocity`] slice into a BLAKE3 hasher.
pub fn hash_velocities(hasher: &mut blake3::Hasher, vels: &[JointVelocity]) {
    for v in vels {
        for x in v.linear.to_array() {
            hasher.update(&x.to_le_bytes());
        }
        for x in v.angular.to_array() {
            hasher.update(&x.to_le_bytes());
        }
    }
}

/// Bit-exact equality helper for [`Transform`] (catches `+0.0` vs `-0.0` drift).
pub fn transform_bits_eq(a: Transform, b: Transform) -> bool {
    a.translation.to_array().map(f32::to_bits) == b.translation.to_array().map(f32::to_bits)
        && a.rotation.to_array().map(f32::to_bits) == b.rotation.to_array().map(f32::to_bits)
        && a.scale.to_array().map(f32::to_bits) == b.scale.to_array().map(f32::to_bits)
}

/// Read `PROPTEST_CASES` from environment with a fast local default (`48`).
pub fn proptest_cases(default_cases: u32) -> u32 {
    std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default_cases)
}

/// Serial cloth-like chain. Every rotation affects all downstream shell probes.
pub fn make_deep_chain_fixture(joints: usize, frames: usize) -> HumanoidFixture {
    assert!((1..=prepose::MAX_JOINTS).contains(&joints) && frames > 0);
    let mut skeleton = RawSkeleton::default();
    let mut clip = RawClip {
        default_pose_source: prepose::DefaultPoseSource::SkeletonBindPose,
        ..RawClip::default()
    };
    let mut inverse_bind = Vec::with_capacity(joints);
    let offset = Vec3::new(0., -0.0625, 0.);
    for j in 0..joints {
        skeleton
            .parents
            .push(if j == 0 { NO_PARENT } else { (j - 1) as u16 });
        skeleton.rest_pose.push(Transform::new(
            if j == 0 { Vec3::ZERO } else { offset },
            Quat::IDENTITY,
            Vec3::ONE,
        ));
        inverse_bind.push(Affine3A::from_translation(-offset * j as f32));
        let samples = (0..frames)
            .map(|f| {
                let phase = f as f32 / 75. - j as f32 / 32.;
                algebraic_quat(
                    0.05 * smooth_cos(phase),
                    0.02 * smooth_sin(phase),
                    0.08 * smooth_sin(phase * 1.5),
                )
            })
            .collect();
        clip.joints.push(RawJointTrack {
            rotation: Some(RawKeyframeTrack::Uniform(samples)),
            ..Default::default()
        });
    }
    HumanoidFixture {
        skeleton,
        clip,
        inverse_bind,
        config: CookConfig::default(),
    }
}
