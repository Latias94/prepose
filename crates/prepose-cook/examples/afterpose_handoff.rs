//! Downstream engine handoff pattern:
//! 1. Near-field hero rig: zero-staging-buffer `PoseWriter` sink directly writing
//!    AoS 48-byte `Transform`s (ABI-identical to `afterpose::Transform`) plus
//!    analytic velocities (`sample_with_velocity`) for inertialization.
//! 2. Far-LOD crowd character: `CompiledLodMask` + `local_to_model_lod` evaluating
//!    only active joints and their ancestors.
//!
//! Run with:
//! ```sh
//! cargo run -p prepose-cook --example afterpose_handoff
//! ```

use glam::{Affine3A, Quat, Vec3};
use prepose::{
    ClipBinding, ClipView, CompiledLodMask, DefaultPoseSource, JointVelocity, LocalPose, NO_PARENT,
    ScaleInheritance, SkeletonView, Transform, local_to_model_lod, sample_time_from_seconds_f64,
};
use prepose_cook::{
    CookConfig, PrecisionOutcome, RawClip, RawJointTrack, RawKeyframeTrack, RawSkeleton,
    compute_skeleton_hash, cook,
};

fn main() -> Result<(), Box<dyn core::error::Error>> {
    // 8-joint rig:
    // 0 root -> 1 pelvis -> 2 spine -> 3 head
    //                    -> 4 l_hip -> 5 l_foot
    //                    -> 6 r_hip -> 7 r_foot
    let skeleton = RawSkeleton {
        parents: vec![NO_PARENT, 0, 1, 2, 1, 4, 1, 6],
        rest_pose: vec![
            Transform::IDENTITY,
            Transform::new(Vec3::Y * 0.90, Quat::IDENTITY, Vec3::ONE),
            Transform::new(Vec3::Y * 0.40, Quat::IDENTITY, Vec3::ONE),
            Transform::new(Vec3::Y * 0.30, Quat::IDENTITY, Vec3::ONE),
            Transform::new(Vec3::new(-0.12, 0.0, 0.0), Quat::IDENTITY, Vec3::ONE),
            Transform::new(Vec3::new(0.0, -0.85, 0.0), Quat::IDENTITY, Vec3::ONE),
            Transform::new(Vec3::new(0.12, 0.0, 0.0), Quat::IDENTITY, Vec3::ONE),
            Transform::new(Vec3::new(0.0, -0.85, 0.0), Quat::IDENTITY, Vec3::ONE),
        ],
        ..Default::default()
    };

    let frames = 45;
    let clip = RawClip {
        sample_rate_num: 30,
        sample_rate_den: 1,
        looping: true,
        default_pose_source: DefaultPoseSource::SkeletonBindPose,
        joints: (0..8)
            .map(|j| RawJointTrack {
                rotation: Some(RawKeyframeTrack::Uniform(
                    (0..frames)
                        .map(|f| {
                            let p = (f as f32 / frames as f32) * core::f32::consts::TAU;
                            Quat::from_rotation_x(0.20 * (p + j as f32 * 0.4).sin())
                        })
                        .collect(),
                )),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };

    let report = cook(&skeleton, &clip, &CookConfig::default())?;
    assert_eq!(report.precision_outcome, PrecisionOutcome::Certified);

    let view = ClipView::parse(&report.bytes)?;
    let rest_pose = LocalPose::from_transforms(&skeleton.rest_pose);
    let sk = SkeletonView {
        parents: &skeleton.parents,
        rest_pose: rest_pose.as_ref(),
        skeleton_hash: compute_skeleton_hash(&skeleton),
    };
    let binding = ClipBinding::try_identity(&view, &sk)?;
    let t = sample_time_from_seconds_f64(view.header(), 0.65)?;

    // Near-field hero path: single-pass direct AoS `[Transform]` + `[JointVelocity]` decode
    // (zero staging buffer; 48-byte `Transform` matches `afterpose::Transform` ABI).
    let mut aos_locals = [Transform::IDENTITY; 8];
    let mut velocities = [JointVelocity::ZERO; 8];
    view.sample_pose_writer_with_velocity(
        t,
        binding.as_ref(),
        Some(rest_pose.as_ref()),
        &mut aos_locals[..],
        &mut velocities[..],
    )?;
    assert_eq!(core::mem::size_of::<Transform>(), 48);

    // Far-LOD crowd path: decode into AoSoA<8> and evaluate only the torso/head chain [0, 1, 2, 3].
    let mut local = LocalPose::identity(8, false);
    view.sample_pose(
        t,
        binding.as_ref(),
        Some(rest_pose.as_ref()),
        &mut local.as_mut(),
    )?;
    assert_eq!(aos_locals[3].rotation, local.as_ref().rotation(3));

    // Far-LOD crowd path: evaluate only the torso/head chain [0, 1, 2, 3].
    let lod = CompiledLodMask::compile(&skeleton.parents, &[3])?;
    let mut models = [Affine3A::IDENTITY; 8];
    local_to_model_lod(
        &sk,
        local.as_ref(),
        lod.active_joints(),
        Affine3A::IDENTITY,
        ScaleInheritance::FullAffine,
        &mut models,
    )?;

    println!(
        "Hero head angular velocity: {:?} rad/s | Far-LOD active joints: {:?} -> head model pos {:?}",
        velocities[3].angular,
        lod.active_joints(),
        Vec3::from(models[3].translation),
    );
    Ok(())
}
