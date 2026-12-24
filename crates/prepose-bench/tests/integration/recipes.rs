//! Compile-checked documentation recipes mirrored in README.md and the Astro Starlight site.

use glam::{Affine3A, Mat4, Quat, Vec3};
use prepose::{
    AccumulatorMeta, BlendLayer, BlendModeConfig, ClipBinding, ClipBindingRef, ClipView,
    CompiledLodMask, DefaultPoseSource, LocalPose, LocalPoseMut, PoseAccumulatorMut, PoseBlender,
    PoseWriter, SampleTime, ScaleInheritance, SkeletonView, TrBlock8, Transform,
    local_to_skinning_matrices, sample_time_from_seconds_f64,
};
use prepose_cook::{
    BonePrecisionPreset, CookConfig, PrecisionOutcome, RawClip, RawJointTrack, RawKeyframeTrack,
    RawSkeleton, compute_skeleton_hash, cook,
};

#[test]
fn recipe_quickstart_cook_sample_and_skin() {
    // 1. Offline bake (in your asset pipeline / build tool using `prepose-cook`)
    let skeleton = RawSkeleton {
        parents: vec![prepose::NO_PARENT, 0, 1],
        rest_pose: vec![
            Transform::IDENTITY,
            Transform::new(Vec3::Y * 0.5, Quat::IDENTITY, Vec3::ONE),
            Transform::new(Vec3::Y * 0.5, Quat::IDENTITY, Vec3::ONE),
        ],
        ..Default::default()
    };
    let frames = 30;
    let clip = RawClip {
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
                            let a = (f as f32 / frames as f32) * core::f32::consts::TAU;
                            Quat::from_xyzw(
                                0.0,
                                0.0,
                                (0.25 * a.sin()).sin(),
                                (0.25 * a.sin()).cos(),
                            )
                        })
                        .collect(),
                )),
                ..Default::default()
            },
            RawJointTrack::default(),
        ],
        ..Default::default()
    };
    let report = cook(
        &skeleton,
        &clip,
        &CookConfig {
            per_bone_precision: vec![(2, BonePrecisionPreset::PrecisionContact)],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(report.precision_outcome, PrecisionOutcome::Certified);

    // 2. Runtime zero-copy mount & stateless random-access sampling (`prepose`)
    let view = ClipView::parse(&report.bytes).unwrap();
    let rest_pose = LocalPose::from_transforms(&skeleton.rest_pose);
    let sk = SkeletonView {
        parents: &skeleton.parents,
        rest_pose: rest_pose.as_ref(),
        skeleton_hash: compute_skeleton_hash(&skeleton),
    };
    let binding = ClipBinding::try_identity(&view, &sk).unwrap();

    let t = sample_time_from_seconds_f64(view.header(), 0.42).unwrap();
    let mut local = LocalPose::identity(3, false);
    view.sample_pose(
        t,
        binding.as_ref(),
        Some(rest_pose.as_ref()),
        &mut local.as_mut(),
    )
    .unwrap();
    assert_eq!(local.as_ref().translation(1), Vec3::Y * 0.5);
    assert_eq!(local.as_ref().translation(2), Vec3::Y * 0.5);

    // 3. Fast-path LOD skinning matrix export using true model-space inverse bind matrices
    let inv_bind = [
        Affine3A::IDENTITY,
        Affine3A::from_translation(Vec3::new(0.0, -0.5, 0.0)),
        Affine3A::from_translation(Vec3::new(0.0, -1.0, 0.0)),
    ];
    let mut models = [Affine3A::IDENTITY; 3];
    let mut skin_mats = [Mat4::IDENTITY; 3];
    // Bind pose MUST yield exact identity skinning matrices!
    local_to_skinning_matrices(
        &sk,
        rest_pose.as_ref(),
        Affine3A::IDENTITY,
        Affine3A::IDENTITY,
        ScaleInheritance::FullAffine,
        &inv_bind,
        &mut models,
        &mut skin_mats,
    )
    .unwrap();
    for m in skin_mats {
        assert_eq!(m, Mat4::IDENTITY);
    }

    local_to_skinning_matrices(
        &sk,
        local.as_ref(),
        Affine3A::IDENTITY,
        Affine3A::IDENTITY,
        ScaleInheritance::FullAffine,
        &inv_bind,
        &mut models,
        &mut skin_mats,
    )
    .unwrap();
    assert!(skin_mats.iter().all(|m| m.is_finite()));
}

#[test]
fn recipe_no_alloc_stack_blend_and_direct_writer_handoff() {
    let skeleton = RawSkeleton {
        parents: vec![prepose::NO_PARENT, 0],
        rest_pose: vec![Transform::IDENTITY; 2],
        ..Default::default()
    };
    let clip = RawClip {
        joints: vec![
            RawJointTrack {
                translation: Some(RawKeyframeTrack::Uniform(vec![Vec3::ZERO, Vec3::X])),
                ..Default::default()
            },
            RawJointTrack::default(),
        ],
        ..Default::default()
    };
    let bytes = cook(&skeleton, &clip, &CookConfig::default())
        .unwrap()
        .bytes;
    let view = ClipView::parse(&bytes).unwrap();

    // Stack-only no_alloc buffers (valid in `#![no_std]` without `alloc`)
    let mut tr_a = [TrBlock8::IDENTITY; 1];
    let mut tr_b = [TrBlock8::IDENTITY; 1];
    let mut tr_acc = [TrBlock8::ZERO; 1];
    let mut tr_out = [TrBlock8::IDENTITY; 1];
    let mut weights = [[0.0_f32; 8]; 1];
    let mut meta = AccumulatorMeta::default();
    let rest_tr = [TrBlock8::IDENTITY; 1];
    let rest = prepose::LocalPoseRef::try_new(2, &rest_tr, None, true).unwrap();
    let binding = ClipBindingRef::Identity { joint_count: 2 };

    let mut pose_a = LocalPoseMut::try_new(2, &mut tr_a, None).unwrap();
    let mut pose_b = LocalPoseMut::try_new(2, &mut tr_b, None).unwrap();
    view.sample_pose(SampleTime::new(0, 0), binding, Some(rest), &mut pose_a)
        .unwrap();
    view.sample_pose(SampleTime::new(1, 0), binding, Some(rest), &mut pose_b)
        .unwrap();

    let mut acc =
        PoseAccumulatorMut::try_new(2, &mut tr_acc, None, &mut weights, &mut meta).unwrap();
    let mut out = LocalPoseMut::try_new(2, &mut tr_out, None).unwrap();
    PoseBlender::blend_layers(
        &[
            BlendLayer {
                pose: pose_a.as_ref(),
                weight: 0.5,
                joint_mask: None,
                coverage_mask: None,
            },
            BlendLayer {
                pose: pose_b.as_ref(),
                weight: 0.5,
                joint_mask: None,
                coverage_mask: None,
            },
        ],
        rest,
        &BlendModeConfig::default(),
        &mut acc,
        &mut out,
    )
    .unwrap();

    // Direct zero-staging-buffer handoff to downstream solver (e.g. `afterpose::Pose`)
    struct DownstreamSink([Transform; 2]);
    impl PoseWriter for DownstreamSink {
        fn write_rotation(&mut self, j: usize, r: Quat) {
            self.0[j].rotation = r;
        }
        fn write_translation(&mut self, j: usize, t: Vec3) {
            self.0[j].translation = t;
        }
        fn write_scale(&mut self, j: usize, s: Vec3) {
            self.0[j].scale = s;
        }
    }
    let mut sink = DownstreamSink([Transform::IDENTITY; 2]);
    out.as_ref().write_to_writer(&mut sink);
    assert!((sink.0[0].translation.x - 0.5).abs() < 1e-4);

    // LOD mask compilation
    let lod = CompiledLodMask::compile(&skeleton.parents, &[1]).unwrap();
    assert_eq!(lod.active_joints(), &[0, 1]);
}
