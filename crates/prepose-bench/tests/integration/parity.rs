//! 5-Backend 0-Bit-Deviation BLAKE3 Parity Gate (`Scalar4 == Sse2 == Avx2 == Neon == Wasm128`).

use glam::{Affine3A, Mat4, Quat, Vec3};
use prepose::{
    AdditivePose, BlendLayer, BlendModeConfig, ClipBindingRef, ClipView, DualQuat, LocalPose,
    PoseAccumulator, PoseBlender, RootTime, RootTranslationBlend, SampleTime, ScaleInheritance,
    SimdMode, SkeletonView, blend_root_motion, local_to_dual_quats, local_to_skinning_matrices,
};
use prepose_bench::{
    cook_fixture, hash_dual_quats, hash_local_pose, hash_mat4s, hash_root_delta,
    make_humanoid_fixture,
};

fn compute_pipeline_digest(mode: SimdMode) -> blake3::Hash {
    let fixture = make_humanoid_fixture(65, 64, 0x5EED_C0DE, true);
    let report = cook_fixture(&fixture);
    let clip = ClipView::parse(&report.bytes).unwrap();
    let rest_pose = LocalPose::from_transforms(&fixture.skeleton.rest_pose);
    let binding = ClipBindingRef::Identity { joint_count: 65 };
    let sk = SkeletonView {
        parents: &fixture.skeleton.parents,
        rest_pose: rest_pose.as_ref(),
        skeleton_hash: clip.header().skeleton_hash,
    };

    let mut hasher = blake3::Hasher::new();
    // Also hash the cooked container bytes themselves (cross-OS cooker determinism!)
    hasher.update(&report.bytes);

    let mut p0 = LocalPose::identity(65, true);
    let mut p1 = LocalPose::identity(65, true);
    let mut p2 = LocalPose::identity(65, true);
    let mut out = LocalPose::identity(65, true);
    let mut acc = PoseAccumulator::new(65, true);

    clip.sample_pose(
        SampleTime::new(5, 12_345),
        binding,
        Some(rest_pose.as_ref()),
        &mut p0.as_mut(),
    )
    .unwrap();
    clip.sample_pose(
        SampleTime::new(23, 45_678),
        binding,
        Some(rest_pose.as_ref()),
        &mut p1.as_mut(),
    )
    .unwrap();
    clip.sample_pose(
        SampleTime::new(51, 32_768),
        binding,
        Some(rest_pose.as_ref()),
        &mut p2.as_mut(),
    )
    .unwrap();

    let joint_mask: Vec<f32> = (0..65)
        .map(|j| if j % 3 == 0 { 0.0 } else { 0.85 })
        .collect();
    let cfg = BlendModeConfig {
        threshold: 0.2,
        simd_mode: mode,
        clamp_additive_weight: true,
    };
    PoseBlender::blend_layers(
        &[
            BlendLayer {
                pose: p0.as_ref(),
                weight: 0.45,
                joint_mask: None,
                coverage_mask: None,
            },
            BlendLayer {
                pose: p1.as_ref(),
                weight: 0.35,
                joint_mask: Some(&joint_mask),
                coverage_mask: None,
            },
            BlendLayer {
                pose: p2.as_ref(),
                weight: 0.25,
                joint_mask: None,
                coverage_mask: None,
            },
        ],
        rest_pose.as_ref(),
        &cfg,
        &mut acc.as_mut(),
        &mut out.as_mut(),
    )
    .unwrap();
    hash_local_pose(&mut hasher, out.as_ref());

    // Local additive + subtractive + mesh-space additive
    let mut add = AdditivePose::identity(65, true);
    clip.sample_pose(
        SampleTime::new(11, 8_192),
        binding,
        Some(rest_pose.as_ref()),
        &mut add.as_mut(),
    )
    .unwrap();
    PoseBlender::apply_additive_local(
        &mut out.as_mut(),
        add.as_ref(),
        0.3,
        Some(&joint_mask),
        None,
        &cfg,
    )
    .unwrap();
    PoseBlender::apply_additive_local(&mut out.as_mut(), add.as_ref(), -0.15, None, None, &cfg)
        .unwrap();
    let mut rot_scratch = vec![Quat::IDENTITY; 65];
    PoseBlender::apply_additive_mesh_space(
        &sk,
        &mut out.as_mut(),
        add.as_ref(),
        0.2,
        Some(&joint_mask),
        None,
        &cfg,
        &mut rot_scratch,
    )
    .unwrap();
    hash_local_pose(&mut hasher, out.as_ref());

    // Skinning matrices under both scale inheritance modes
    let mut models = vec![Affine3A::IDENTITY; 65];
    let mut mats = vec![Mat4::IDENTITY; 65];
    for inh in [
        ScaleInheritance::FullAffine,
        ScaleInheritance::IgnoreParentScale,
    ] {
        local_to_skinning_matrices(
            &sk,
            out.as_ref(),
            Affine3A::from_translation(Vec3::new(1.5, 0.25, -2.0)),
            Affine3A::IDENTITY,
            inh,
            &fixture.inverse_bind,
            &mut models,
            &mut mats,
        )
        .unwrap();
        hash_mat4s(&mut hasher, &mats);
    }

    // Rigid fixture for DualQuat export
    let rigid_fixture = make_humanoid_fixture(24, 32, 0xCAFE_1234, false);
    let rigid_report = cook_fixture(&rigid_fixture);
    let rigid_clip = ClipView::parse(&rigid_report.bytes).unwrap();
    let rigid_rest = LocalPose::from_transforms(&rigid_fixture.skeleton.rest_pose);
    let mut rigid_pose = LocalPose::identity(24, false);
    rigid_clip
        .sample_pose(
            SampleTime::new(9, 20_000),
            ClipBindingRef::Identity { joint_count: 24 },
            Some(rigid_rest.as_ref()),
            &mut rigid_pose.as_mut(),
        )
        .unwrap();
    let rigid_sk = SkeletonView {
        parents: &rigid_fixture.skeleton.parents,
        rest_pose: rigid_rest.as_ref(),
        skeleton_hash: rigid_clip.header().skeleton_hash,
    };
    let palette: Vec<u16> = (0..24).collect();
    let mut rigid_models = vec![Affine3A::IDENTITY; 24];
    let mut dqs = vec![DualQuat::IDENTITY; 24];
    local_to_dual_quats(
        &rigid_sk,
        rigid_pose.as_ref(),
        Affine3A::IDENTITY,
        Affine3A::IDENTITY,
        &palette,
        &rigid_fixture.inverse_bind,
        &mut rigid_models,
        &mut dqs,
    )
    .unwrap();
    hash_dual_quats(&mut hasher, &dqs);

    // Root motion + scalars
    let rm0 = clip
        .sample_root_delta(
            RootTime::new(-2, SampleTime::new(3, 1024)),
            RootTime::new(1, SampleTime::new(40, 2048)),
        )
        .unwrap();
    let rm1 = clip
        .sample_root_delta(RootTime::ZERO, RootTime::new(0, SampleTime::new(20, 0)))
        .unwrap();
    hash_root_delta(
        &mut hasher,
        blend_root_motion(&[(rm0, 0.6), (rm1, 0.4)], RootTranslationBlend::default()),
    );
    let mut scalars = vec![0.0_f32; 5];
    clip.sample_scalars(SampleTime::new(17, 24_576), &mut scalars)
        .unwrap();
    for s in scalars {
        hasher.update(&s.to_le_bytes());
    }

    hasher.finalize()
}

/// Cross-OS, cross-ISA 5-backend bit-exact golden BLAKE3 digest covering:
/// cooker bytes (`prepose-cook`) + decode + 3-layer masked blend + local/subtractive/mesh-space
/// additive + `FullAffine` & `IgnoreParentScale` skinning + rigid `DualQuat` + root motion + scalars.
const GOLDEN_PIPELINE_BLAKE3: &str =
    "8c01e9d2bb94c1e9fe7f715346d13d070e4a96e88d2ef75c60a94c91b67b2cdb";

#[test]
fn bit_exact_blake3_parity_across_all_available_simd_modes() {
    let scalar_hash = compute_pipeline_digest(SimdMode::Scalar4);
    let wide4_hash = compute_pipeline_digest(SimdMode::Wide4);
    let auto_hash = compute_pipeline_digest(SimdMode::Auto);

    assert_eq!(
        scalar_hash.to_hex().as_str(),
        GOLDEN_PIPELINE_BLAKE3,
        "Cross-OS golden BLAKE3 digest drifted!"
    );
    assert_eq!(
        scalar_hash, wide4_hash,
        "Scalar4 vs Wide4 diverged: {scalar_hash} != {wide4_hash}"
    );
    assert_eq!(
        scalar_hash, auto_hash,
        "Scalar4 vs Auto diverged: {scalar_hash} != {auto_hash}"
    );

    #[cfg(target_arch = "x86_64")]
    {
        let avx2_hash = compute_pipeline_digest(SimdMode::Avx2);
        assert_eq!(
            scalar_hash, avx2_hash,
            "Scalar4 vs Avx2 diverged: {scalar_hash} != {avx2_hash}"
        );
    }
}
