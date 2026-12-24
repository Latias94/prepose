//! End-to-end `prepose-cook -> prepose` integration, accuracy, ABI, serde, and bytemuck tests.

use glam::{Affine3A, Mat4, Quat, Vec3};
use prepose::{
    AdditivePose, BindError, BlendLayer, BlendModeConfig, BoundingSphere, ClipBinding,
    ClipBindingRef, ClipView, CompiledLodMask, DualQuat, JointVelocity, LocalPose,
    MissingJointPolicy, PoseAccumulator, PoseBlender, PoseWriter, RootTime, RootTranslationBlend,
    SampleTime, ScaleBlock8, ScaleInheritance, SkeletonView, TrBlock8, Transform,
    blend_root_motion, local_to_dual_quats, local_to_model, local_to_model_lod,
    local_to_skinning_affines_mapped, local_to_skinning_matrices,
    local_to_skinning_matrices_mapped, math,
};
use prepose_bench::{cook_fixture, make_humanoid_fixture, transform_bits_eq};
use prepose_cook::{CookConfig, PrecisionOutcome};

struct AoSWriter<'a>(&'a mut [Transform]);

impl PoseWriter for AoSWriter<'_> {
    fn write_rotation(&mut self, joint: usize, rotation: Quat) {
        self.0[joint].rotation = rotation;
    }
    fn write_translation(&mut self, joint: usize, translation: Vec3) {
        self.0[joint].translation = translation;
    }
    fn write_scale(&mut self, joint: usize, scale: Vec3) {
        self.0[joint].scale = scale;
    }
}

#[test]
fn humanoid_24_65_128_end_to_end_compression_and_bit_exact_sinks() {
    for &(joints, frames, seed) in &[
        (24_usize, 75_usize, 0x1111_u64),
        (65, 120, 0x2222),
        (128, 64, 0x3333),
    ] {
        let fixture = make_humanoid_fixture(joints, frames, seed, false);
        let report = cook_fixture(&fixture);
        assert_eq!(
            report.precision_outcome,
            PrecisionOutcome::Certified,
            "{joints}-bone clip exceeded precision budget: ratio={}",
            report.max_normalized_error_ratio
        );
        assert!(
            report.compression_ratio > 3.5,
            "{joints}-bone compression ratio too low: {:.2}x",
            report.compression_ratio
        );
        assert!(report.max_scalar_error <= 1e-4);

        // Verify arbitrary 1-byte unaligned slice parses identically
        let mut unaligned = Vec::with_capacity(report.bytes.len() + 1);
        unaligned.push(0xAA);
        unaligned.extend_from_slice(&report.bytes);
        let clip = ClipView::parse(&unaligned[1..]).expect("unaligned parse");
        assert_eq!(clip.header().joint_count as usize, joints);
        assert_eq!(clip.header().logical_frames as usize, frames);
        assert!(clip.segment_bounds(0).is_some());
        let bfs = clip.bfs_schedule().expect("BFSL TLV present");
        assert_eq!(bfs.joint_count() as usize, joints);

        let rest_pose = LocalPose::from_transforms(&fixture.skeleton.rest_pose);
        let sk = SkeletonView {
            parents: &fixture.skeleton.parents,
            rest_pose: rest_pose.as_ref(),
            skeleton_hash: clip.header().skeleton_hash,
        };
        let binding = ClipBinding::try_identity(&clip, &sk).unwrap();

        let mut aosoa = LocalPose::identity(joints, false);
        let mut aos = vec![Transform::IDENTITY; joints];
        let mut exported = vec![Transform::IDENTITY; joints];

        for sample_time in [
            SampleTime::new(0, 0),
            SampleTime::new(15, 32_768),
            SampleTime::new((frames - 1) as u32, 49_152),
        ] {
            clip.sample_pose(
                sample_time,
                binding.as_ref(),
                Some(rest_pose.as_ref()),
                &mut aosoa.as_mut(),
            )
            .unwrap();
            assert!(aosoa.all_scales_unit());

            let mut writer = AoSWriter(&mut aos);
            clip.sample_pose_writer(
                sample_time,
                binding.as_ref(),
                Some(rest_pose.as_ref()),
                &mut writer,
            )
            .unwrap();
            aosoa.write_transforms(&mut exported).unwrap();
            for j in 0..joints {
                assert!(
                    transform_bits_eq(exported[j], aos[j]),
                    "sample_pose != sample_pose_writer bit-exact at joint {j}"
                );
            }

            // O(1) single-joint sample MUST match full pose bit-for-bit
            for j in [0, 1, 7, 8, 15, joints / 2, joints - 1] {
                let single = clip
                    .sample_joint(sample_time, j, Some(fixture.skeleton.rest_pose[j]))
                    .unwrap();
                assert!(
                    transform_bits_eq(single, aos[j]),
                    "sample_joint({j}) diverged bit-exact"
                );
            }
        }

        // Verify skinning matrices and DualQuat agree on transforming a vertex
        let mut models = vec![Affine3A::IDENTITY; joints];
        let mut mats = vec![Mat4::IDENTITY; joints];
        let palette: Vec<u16> = (0..joints as u16).collect();
        let mut dqs = vec![DualQuat::IDENTITY; joints];
        local_to_skinning_matrices(
            &sk,
            aosoa.as_ref(),
            Affine3A::IDENTITY,
            Affine3A::IDENTITY,
            ScaleInheritance::FullAffine,
            &fixture.inverse_bind,
            &mut models,
            &mut mats,
        )
        .unwrap();
        local_to_dual_quats(
            &sk,
            aosoa.as_ref(),
            Affine3A::IDENTITY,
            Affine3A::IDENTITY,
            &palette,
            &fixture.inverse_bind,
            &mut models,
            &mut dqs,
        )
        .unwrap();
        let p = Vec3::new(0.12, -0.34, 0.56);
        for j in 0..joints {
            let v_mat = mats[j].transform_point3(p);
            let dq = dqs[j];
            let t_dq = math::quat_mul(dq.dual, dq.real.conjugate());
            let t_vec = Vec3::new(2.0 * t_dq.x, 2.0 * t_dq.y, 2.0 * t_dq.z);
            let v_dq = math::quat_mul_vec3(dq.real, p) + t_vec;
            assert!(
                (v_mat - v_dq).length() < 1e-4,
                "Mat4 vs DualQuat mismatch at joint {j}: {v_mat:?} vs {v_dq:?}"
            );
        }
    }
}

#[test]
fn partial_mapped_overlay_blend_velocity_and_lod_fk_pipeline() {
    let fixture = make_humanoid_fixture(24, 48, 0x7777, true);
    let report = cook_fixture(&fixture);
    let clip = ClipView::parse(&report.bytes).unwrap();
    let rest_pose = LocalPose::from_transforms(&fixture.skeleton.rest_pose);
    let sk = SkeletonView {
        parents: &fixture.skeleton.parents,
        rest_pose: rest_pose.as_ref(),
        skeleton_hash: clip.header().skeleton_hash,
    };

    // Reordered mapping onto a larger 30-joint target skeleton
    let mut big_parents = fixture.skeleton.parents.clone();
    let mut big_rest = fixture.skeleton.rest_pose.clone();
    for k in 0..6 {
        big_parents.push(k as u16);
        big_rest.push(Transform::new(
            Vec3::new(0.0, 0.1, 0.0),
            Quat::IDENTITY,
            Vec3::ONE,
        ));
    }
    let big_rest_pose = LocalPose::from_transforms(&big_rest);
    // Verify default expanded skeleton hash is rejected when mismatched
    let mismatched_sk = SkeletonView {
        parents: &big_parents,
        rest_pose: big_rest_pose.as_ref(),
        skeleton_hash: clip.header().skeleton_hash ^ 1,
    };
    let track_to_joint: Vec<u16> = (0..24_u16).rev().collect();
    assert!(matches!(
        ClipBinding::try_mapped(
            &clip,
            &mismatched_sk,
            &track_to_joint,
            MissingJointPolicy::ZeroWeightMask,
        ),
        Err(BindError::SkeletonHashMismatch { .. })
    ));

    // Compatible skeleton sharing an explicit external binding hash with genuinely reversed tracks
    let big_sk = SkeletonView {
        parents: &big_parents,
        rest_pose: big_rest_pose.as_ref(),
        skeleton_hash: clip.header().skeleton_hash,
    };
    let overlay_binding = ClipBinding::try_mapped(
        &clip,
        &big_sk,
        &track_to_joint,
        MissingJointPolicy::ZeroWeightMask,
    )
    .unwrap();
    let ClipBindingRef::Mapped {
        coverage_mask: Some(cov),
        ..
    } = overlay_binding.as_ref()
    else {
        panic!("expected coverage mask");
    };
    assert_eq!(&cov[24..30], &[0.0; 6]);

    let mut base_pose = LocalPose::identity(30, true);
    let mut overlay_pose = LocalPose::identity(30, true);
    let mut vels = vec![JointVelocity::ZERO; 30];
    clip.sample_with_velocity(
        SampleTime::new(12, 16_384),
        overlay_binding.as_ref(),
        Some(big_rest_pose.as_ref()),
        &mut base_pose.as_mut(),
        vels.as_mut_slice(),
    )
    .unwrap();
    // Crucial check: ScaleFlag propagation updated `base_pose.all_scales_unit()` in place!
    assert!(!base_pose.all_scales_unit());
    assert!(
        vels.iter()
            .all(|v| v.linear.is_finite() && v.angular.is_finite())
    );

    clip.sample_pose(
        SampleTime::new(30, 49_152),
        overlay_binding.as_ref(),
        Some(big_rest_pose.as_ref()),
        &mut overlay_pose.as_mut(),
    )
    .unwrap();

    let mut acc = PoseAccumulator::new(30, true);
    let mut blended = LocalPose::identity(30, true);
    let cfg = BlendModeConfig::default();
    PoseBlender::blend_layers(
        &[
            BlendLayer {
                pose: base_pose.as_ref(),
                weight: 0.7,
                joint_mask: None,
                coverage_mask: Some(cov),
            },
            BlendLayer {
                pose: overlay_pose.as_ref(),
                weight: 0.3,
                joint_mask: None,
                coverage_mask: Some(cov),
            },
        ],
        big_rest_pose.as_ref(),
        &cfg,
        &mut acc.as_mut(),
        &mut blended.as_mut(),
    )
    .unwrap();
    // Unmapped joints 24..30 had coverage 0.0 -> exact rest pose!
    for (j, &expected) in big_rest.iter().enumerate().take(30).skip(24) {
        assert_eq!(blended.as_ref().transform(j), expected);
    }

    // Additive local + root motion blend + LOD FK + mapped skinning affines
    let add = AdditivePose::identity(30, false);
    PoseBlender::apply_additive_local(&mut blended.as_mut(), add.as_ref(), 0.5, None, None, &cfg)
        .unwrap();

    let d0 = clip
        .sample_root_delta(RootTime::ZERO, RootTime::new(1, SampleTime::new(10, 0)))
        .unwrap();
    let d1 = clip
        .sample_root_delta(RootTime::ZERO, RootTime::new(2, SampleTime::new(10, 0)))
        .unwrap();
    let blended_rm = blend_root_motion(&[(d0, 0.5), (d1, 0.5)], RootTranslationBlend::default());
    assert!(blended_rm.translation.is_finite() && blended_rm.rotation.is_finite());

    let lod = CompiledLodMask::compile(&fixture.skeleton.parents, &[8, 12]).unwrap();
    let mut full_models = vec![Affine3A::IDENTITY; 24];
    let mut lod_models = vec![Affine3A::IDENTITY; 24];
    let mut p24 = LocalPose::identity(24, true);
    clip.sample_pose(
        SampleTime::new(5, 0),
        ClipBindingRef::Identity { joint_count: 24 },
        Some(rest_pose.as_ref()),
        &mut p24.as_mut(),
    )
    .unwrap();
    for inh in [
        ScaleInheritance::FullAffine,
        ScaleInheritance::IgnoreParentScale,
    ] {
        local_to_model(&sk, p24.as_ref(), Affine3A::IDENTITY, inh, &mut full_models).unwrap();
        local_to_model_lod(
            &sk,
            p24.as_ref(),
            lod.active_joints(),
            Affine3A::IDENTITY,
            inh,
            &mut lod_models,
        )
        .unwrap();
        for &j in lod.active_joints() {
            assert_eq!(full_models[j as usize], lod_models[j as usize]);
        }
    }

    let palette = [0_u16, 4, 8, 12];
    let inv: Vec<Affine3A> = palette
        .iter()
        .map(|&j| fixture.inverse_bind[j as usize])
        .collect();
    let mut out_mats = vec![Mat4::IDENTITY; 4];
    let mut out_affines = vec![Affine3A::IDENTITY; 4];
    local_to_skinning_matrices_mapped(
        &sk,
        p24.as_ref(),
        Affine3A::IDENTITY,
        Affine3A::IDENTITY,
        ScaleInheritance::FullAffine,
        &palette,
        &inv,
        &mut full_models,
        &mut out_mats,
    )
    .unwrap();
    local_to_skinning_affines_mapped(
        &sk,
        p24.as_ref(),
        Affine3A::IDENTITY,
        Affine3A::IDENTITY,
        ScaleInheritance::FullAffine,
        &palette,
        &inv,
        &mut full_models,
        &mut out_affines,
    )
    .unwrap();
    for i in 0..4 {
        assert_eq!(out_mats[i], math::affine_to_mat4(out_affines[i]));
    }
}

#[test]
fn stripped_frames_and_ignore_parent_scale_cook_match_runtime() {
    let mut fixture = make_humanoid_fixture(24, 64, 0x9999, true);
    fixture.config = CookConfig {
        scale_inheritance: ScaleInheritance::IgnoreParentScale,
        enable_frame_stripping: true,
        ..fixture.config
    };
    let report = cook_fixture(&fixture);
    assert_eq!(report.precision_outcome, PrecisionOutcome::Certified);
    let clip = ClipView::parse(&report.bytes).unwrap();
    let rest_pose = LocalPose::from_transforms(&fixture.skeleton.rest_pose);
    let mut pose = LocalPose::identity(24, true);
    clip.sample_pose(
        SampleTime::new(19, 32_768),
        ClipBindingRef::Identity { joint_count: 24 },
        Some(rest_pose.as_ref()),
        &mut pose.as_mut(),
    )
    .unwrap();
    let sk = SkeletonView {
        parents: &fixture.skeleton.parents,
        rest_pose: rest_pose.as_ref(),
        skeleton_hash: clip.header().skeleton_hash,
    };
    let mut models = vec![Affine3A::IDENTITY; 24];
    local_to_model(
        &sk,
        pose.as_ref(),
        Affine3A::IDENTITY,
        ScaleInheritance::IgnoreParentScale,
        &mut models,
    )
    .unwrap();
    assert!(models.iter().all(|m| m.is_finite()));
}

#[test]
fn serde_and_bytemuck_pod_contracts() {
    let tf = Transform::new(Vec3::new(1.0, 2.0, 3.0), Quat::IDENTITY, Vec3::splat(1.5));
    let json = serde_json::to_string(&tf).unwrap();
    let rt: Transform = serde_json::from_str(&json).unwrap();
    assert_eq!(rt, tf);

    let st = SampleTime::new(42, 16_384);
    assert_eq!(
        serde_json::from_str::<SampleTime>(&serde_json::to_string(&st).unwrap()).unwrap(),
        st
    );
    let root_t = RootTime::new(-3, st);
    assert_eq!(
        serde_json::from_str::<RootTime>(&serde_json::to_string(&root_t).unwrap()).unwrap(),
        root_t
    );

    assert_eq!(bytemuck::bytes_of(&tf).len(), 48);
    assert_eq!(bytemuck::bytes_of(&TrBlock8::IDENTITY).len(), 224);
    assert_eq!(bytemuck::bytes_of(&ScaleBlock8::IDENTITY).len(), 96);
    assert_eq!(bytemuck::bytes_of(&BoundingSphere::default()).len(), 16);
    assert_eq!(bytemuck::bytes_of(&DualQuat::IDENTITY).len(), 32);
}
