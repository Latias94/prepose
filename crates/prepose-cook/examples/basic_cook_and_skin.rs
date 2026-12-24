//! End-to-end example: cook a layered-precision clip, verify certification,
//! mount zero-copy with `ClipView`, sample full & single-joint poses, and export
//! GPU skinning matrices.
//!
//! Run with:
//! ```sh
//! cargo run -p prepose-cook --example basic_cook_and_skin
//! ```

use glam::{Affine3A, Mat4, Quat, Vec3};
use prepose::{
    ClipBinding, ClipView, LocalPose, NO_PARENT, ScaleInheritance, SkeletonView, Transform,
    local_to_skinning_matrices, sample_time_from_seconds_f64,
};
use prepose_cook::{
    BonePrecisionPreset, CookConfig, PrecisionOutcome, RawClip, RawJointTrack, RawKeyframeTrack,
    RawSkeleton, compute_skeleton_hash, cook,
};

fn main() -> Result<(), Box<dyn core::error::Error>> {
    // 1. Define a topological (parent-before-child) 5-joint rig:
    //    0: root -> 1: spine -> 2: shoulder -> 3: hand (socket) -> 4: ribbon (cosmetic)
    let skeleton = RawSkeleton {
        parents: vec![NO_PARENT, 0, 1, 2, 3],
        rest_pose: vec![
            Transform::IDENTITY,
            Transform::new(Vec3::new(0.0, 0.90, 0.0), Quat::IDENTITY, Vec3::ONE),
            Transform::new(Vec3::new(0.0, 0.45, 0.0), Quat::IDENTITY, Vec3::ONE),
            Transform::new(Vec3::new(0.35, 0.0, 0.0), Quat::IDENTITY, Vec3::ONE),
            Transform::new(Vec3::new(0.15, 0.0, 0.0), Quat::IDENTITY, Vec3::ONE),
        ],
        ..Default::default()
    };

    let frames = 60;
    let swing = |phase: f32, amp: f32| {
        RawKeyframeTrack::Uniform(
            (0..frames)
                .map(|f| {
                    let t = (f as f32 / frames as f32) * core::f32::consts::TAU + phase;
                    Quat::from_rotation_z(amp * t.sin())
                })
                .collect(),
        )
    };

    let clip = RawClip {
        sample_rate_num: 30,
        sample_rate_den: 1,
        looping: true,
        default_pose_source: prepose::DefaultPoseSource::SkeletonBindPose,
        joints: vec![
            RawJointTrack {
                translation: Some(RawKeyframeTrack::Uniform(
                    (0..frames)
                        .map(|f| {
                            let t = (f as f32 / frames as f32) * core::f32::consts::TAU;
                            Vec3::new(0.0, 0.04 * t.sin(), 0.0)
                        })
                        .collect(),
                )),
                ..Default::default()
            },
            RawJointTrack {
                rotation: Some(swing(0.0, 0.18)),
                ..Default::default()
            },
            RawJointTrack {
                rotation: Some(swing(0.5, 0.45)),
                ..Default::default()
            },
            RawJointTrack {
                rotation: Some(swing(1.0, 0.30)),
                ..Default::default()
            },
            RawJointTrack {
                rotation: Some(swing(1.7, 0.65)),
                ..Default::default()
            },
        ],
        ..Default::default()
    };

    // 2. Cook with layered physical error budgets and independent real-decode certification.
    let config = CookConfig {
        per_bone_precision: vec![
            (0, BonePrecisionPreset::PrecisionContact),
            (
                3,
                BonePrecisionPreset::SocketAttachment { shell_radius: 0.75 },
            ),
            (4, BonePrecisionPreset::Cosmetic),
        ],
        emit_bfsl: true,
        ..Default::default()
    };
    let report = cook(&skeleton, &clip, &config)?;
    assert_eq!(report.precision_outcome, PrecisionOutcome::Certified);
    println!(
        "Cooked {} bytes ({:.2}x compression), max error {:.4} mm, max normalized ratio {:.3}",
        report.total_bytes,
        report.compression_ratio,
        report.max_bone_error_mm(),
        report.max_normalized_error_ratio,
    );

    // 3. Zero-copy mount and stateless random-access sampling at t = 0.73 s.
    let view = ClipView::parse(&report.bytes)?;
    let rest_pose = LocalPose::from_transforms(&skeleton.rest_pose);
    let sk = SkeletonView {
        parents: &skeleton.parents,
        rest_pose: rest_pose.as_ref(),
        skeleton_hash: compute_skeleton_hash(&skeleton),
    };
    let binding = ClipBinding::try_identity(&view, &sk)?;

    let t = sample_time_from_seconds_f64(view.header(), 0.73)?;
    let mut local = LocalPose::identity(skeleton.parents.len(), false);
    view.sample_pose(
        t,
        binding.as_ref(),
        Some(rest_pose.as_ref()),
        &mut local.as_mut(),
    )?;

    // O(1) single-joint query matches the full-pose sample for joint 3.
    let hand_only = view.sample_joint(t, 3, Some(skeleton.rest_pose[3]))?;
    assert_eq!(hand_only.rotation, local.as_ref().rotation(3));

    // 4. Compute exact inverse bind matrices for this translation-only bind pose,
    //    then export GPU skinning matrices.
    let mut rest_models = vec![Affine3A::IDENTITY; skeleton.parents.len()];
    prepose::local_to_model(
        &sk,
        rest_pose.as_ref(),
        Affine3A::IDENTITY,
        ScaleInheritance::FullAffine,
        &mut rest_models,
    )?;
    let inv_bind: Vec<Affine3A> = rest_models
        .iter()
        .map(|m| Affine3A::from_translation(-Vec3::from(m.translation)))
        .collect();

    let mut models = vec![Affine3A::IDENTITY; skeleton.parents.len()];
    let mut skin_mats = vec![Mat4::IDENTITY; skeleton.parents.len()];
    local_to_skinning_matrices(
        &sk,
        local.as_ref(),
        Affine3A::IDENTITY,
        Affine3A::IDENTITY,
        ScaleInheritance::FullAffine,
        &inv_bind,
        &mut models,
        &mut skin_mats,
    )?;
    assert!(skin_mats.iter().all(|m| m.is_finite()));
    println!(
        "Hand model position at 0.73 s: {:?} (all {} skinning matrices finite)",
        Vec3::from(models[3].translation),
        skin_mats.len()
    );
    Ok(())
}
