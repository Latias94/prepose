//! Multi-layer `AoSoA<8>` pose blending, base-pose-aware additive cooking
//! (`compute_additive_clip`), cycle-wrapping SE(3) root motion, and synchronized
//! scalar/morph curves.
//!
//! Run with:
//! ```sh
//! cargo run -p prepose-cook --example blend_and_root_motion
//! ```

use glam::{Quat, Vec3};
use prepose::{
    AdditiveMode, AdditivePose, AdditivePoseRef, BlendLayer, BlendModeConfig, ClipBinding,
    ClipView, DefaultPoseSource, LocalPose, NO_PARENT, PoseAccumulator, PoseBlender,
    RootTranslationBlend, SkeletonView, Transform, blend_root_motion, root_time_from_seconds_f64,
    sample_time_from_seconds_f64,
};
use prepose_cook::{
    CookConfig, PrecisionOutcome, RawAdditiveBase, RawClip, RawJointTrack, RawKeyframeTrack,
    RawRootMotion, RawScalarTrack, RawSkeleton, compute_additive_clip, compute_skeleton_hash, cook,
};

fn main() -> Result<(), Box<dyn core::error::Error>> {
    // 4-joint rig: 0 root -> 1 pelvis -> 2 spine -> 3 head
    let skeleton = RawSkeleton {
        parents: vec![NO_PARENT, 0, 1, 2],
        rest_pose: vec![
            Transform::IDENTITY,
            Transform::new(Vec3::Y * 0.9, Quat::IDENTITY, Vec3::ONE),
            Transform::new(Vec3::Y * 0.4, Quat::IDENTITY, Vec3::ONE),
            Transform::new(Vec3::Y * 0.3, Quat::IDENTITY, Vec3::ONE),
        ],
        ..Default::default()
    };

    let frames = 30;
    let walk_clip = RawClip {
        sample_rate_num: 30,
        sample_rate_den: 1,
        looping: true,
        default_pose_source: DefaultPoseSource::SkeletonBindPose,
        joints: vec![
            RawJointTrack::default(),
            RawJointTrack {
                rotation: Some(RawKeyframeTrack::Uniform(
                    (0..frames)
                        .map(|f| {
                            let p = (f as f32 / frames as f32) * core::f32::consts::TAU;
                            Quat::from_rotation_y(0.12 * p.sin())
                        })
                        .collect(),
                )),
                ..Default::default()
            },
            RawJointTrack {
                rotation: Some(RawKeyframeTrack::Uniform(
                    (0..frames)
                        .map(|f| {
                            let p = (f as f32 / frames as f32) * core::f32::consts::TAU;
                            Quat::from_rotation_x(0.08 * p.cos())
                        })
                        .collect(),
                )),
                ..Default::default()
            },
            RawJointTrack::default(),
        ],
        root_motion: Some(RawRootMotion {
            translations: RawKeyframeTrack::Uniform(
                (0..frames)
                    .map(|f| Vec3::new(0.0, 0.0, f as f32 * 0.05))
                    .collect(),
            ),
            rotations: RawKeyframeTrack::Uniform(vec![Quat::IDENTITY; frames]),
            step: false,
            cycle_override: Some((Vec3::new(0.0, 0.0, 1.5), Quat::IDENTITY)),
        }),
        scalars: vec![RawScalarTrack {
            values: RawKeyframeTrack::Uniform(
                (0..frames)
                    .map(|f| {
                        let p = (f as f32 / frames as f32) * core::f32::consts::TAU;
                        0.5 + 0.5 * p.sin()
                    })
                    .collect(),
            ),
            error_tolerance: Some(1e-4),
            per_interval_step: None,
        }],
        ..Default::default()
    };

    // Author a recoil target pose and convert it to a base-pose-aware additive clip.
    let mut recoil_target = walk_clip.clone();
    recoil_target.root_motion = None;
    recoil_target.scalars.clear();
    recoil_target.joints[2].rotation = Some(RawKeyframeTrack::Uniform(
        (0..frames)
            .map(|f| {
                let p = (f as f32 / frames as f32) * core::f32::consts::TAU;
                Quat::from_rotation_x(0.08 * p.cos() - 0.25 * (0.5 - 0.5 * p.cos()))
            })
            .collect(),
    ));
    let additive_raw = compute_additive_clip(
        &skeleton,
        &RawAdditiveBase::Tracks(walk_clip.joints.clone()),
        &recoil_target,
        AdditiveMode::LocalRightMul,
    )?;

    let cfg = CookConfig::default();
    let walk_report = cook(&skeleton, &walk_clip, &cfg)?;
    let add_report = cook(&skeleton, &additive_raw, &cfg)?;
    assert_eq!(walk_report.precision_outcome, PrecisionOutcome::Certified);
    assert_eq!(add_report.precision_outcome, PrecisionOutcome::Certified);

    let walk = ClipView::parse(&walk_report.bytes)?;
    let add = ClipView::parse(&add_report.bytes)?;
    let rest_pose = LocalPose::from_transforms(&skeleton.rest_pose);
    let sk = SkeletonView {
        parents: &skeleton.parents,
        rest_pose: rest_pose.as_ref(),
        skeleton_hash: compute_skeleton_hash(&skeleton),
    };
    let walk_bind = ClipBinding::try_identity(&walk, &sk)?;
    let add_bind = ClipBinding::try_identity(&add, &sk)?;

    // Sample both clips at t = 0.5 s.
    let t_walk = sample_time_from_seconds_f64(walk.header(), 0.5)?;
    let t_add = sample_time_from_seconds_f64(add.header(), 0.5)?;
    let mut walk_pose = LocalPose::identity(4, false);
    let mut add_pose = AdditivePose::identity(4, false);
    walk.sample_pose(
        t_walk,
        walk_bind.as_ref(),
        Some(rest_pose.as_ref()),
        &mut walk_pose.as_mut(),
    )?;
    add_pose.with_mut(|dst| add.sample_pose(t_add, add_bind.as_ref(), None, dst))?;

    // Blend normal layers (e.g. partial upper-body mask) and apply the additive recoil.
    let mut acc = PoseAccumulator::new(4, false);
    let mut blended = LocalPose::identity(4, false);
    let upper_mask = [0.0, 0.25, 1.0, 1.0];
    let blend_cfg = BlendModeConfig::default();
    PoseBlender::blend_layers(
        &[
            BlendLayer {
                pose: walk_pose.as_ref(),
                weight: 0.7,
                joint_mask: None,
                coverage_mask: None,
            },
            BlendLayer {
                pose: rest_pose.as_ref(),
                weight: 0.3,
                joint_mask: Some(&upper_mask),
                coverage_mask: None,
            },
        ],
        rest_pose.as_ref(),
        &blend_cfg,
        &mut acc.as_mut(),
        &mut blended.as_mut(),
    )?;
    PoseBlender::apply_additive_local(
        &mut blended.as_mut(),
        AdditivePoseRef::from_local_ref(add_pose.into_local().as_ref()),
        0.5,
        Some(&upper_mask),
        None,
        &blend_cfg,
    )?;

    // Extract cycle-wrapping root motion delta across the loop boundary (0.9 s -> 1.1 s).
    let r0 = root_time_from_seconds_f64(walk.header(), 0.9)?;
    let r1 = root_time_from_seconds_f64(walk.header(), 1.1)?;
    let delta_walk = walk.sample_root_delta(r0, r1)?;
    let blended_root = blend_root_motion(
        &[(delta_walk, 0.8)],
        RootTranslationBlend::DirectionAndLength { cancel_eps: 1e-4 },
    );

    // Sample the synchronized scalar/morph curve on the same pose clock.
    let mut scalars = [0.0_f32; 1];
    walk.sample_scalars(t_walk, &mut scalars)?;

    println!(
        "Blended spine rotation: {:?}, wrap root delta: {:?}, scalar[0]: {:.4}",
        blended.as_ref().rotation(2),
        blended_root.translation,
        scalars[0]
    );
    Ok(())
}
