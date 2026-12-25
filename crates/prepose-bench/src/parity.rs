//! 5-Backend 0-Bit-Deviation BLAKE3 Parity Gate (`Scalar4 == Sse2 == Avx2 == Neon == Wasm128`).

#![forbid(unsafe_code)]

use crate::{
    cook_fixture, hash_dual_quats, hash_local_pose, hash_mat4s, hash_root_delta, hash_velocities,
    make_humanoid_fixture,
};
use glam::{Affine3A, Mat4, Quat, Vec3};
use prepose::{
    AdditivePose, BlendLayer, BlendModeConfig, ClipBindingRef, ClipView, DualQuat, JointVelocity,
    LocalPose, PoseAccumulator, PoseBlender, RootTime, RootTranslationBlend, SampleTime,
    ScaleInheritance, SimdLevel, SimdMode, SkeletonView, blend_root_motion, local_to_dual_quats,
    local_to_skinning_matrices,
};

/// Hash all pipeline stages. `mode` selects the blend backend only.
/// `ClipView` always decodes with `Auto`. The integration parity test forces
/// decode backends separately through `DatabaseView::with_simd_mode`.
pub fn compute_pipeline_digest(mode: SimdMode) -> blake3::Hash {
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
    hasher.update(&report.bytes);

    let mut p0 = LocalPose::identity(65, true);
    let mut p1 = LocalPose::identity(65, true);
    let mut p2 = LocalPose::identity(65, true);
    let mut out = LocalPose::identity(65, true);
    let mut acc = PoseAccumulator::new(65, true);
    let mut vels = vec![JointVelocity::ZERO; 65];

    clip.sample_with_velocity(
        SampleTime::new(5, 12_345),
        binding,
        Some(rest_pose.as_ref()),
        &mut p0.as_mut(),
        vels.as_mut_slice(),
    )
    .unwrap();
    hash_local_pose(&mut hasher, p0.as_ref());
    hash_velocities(&mut hasher, &vels);

    clip.sample_smoothed_velocity(
        SampleTime::new(23, 45_678),
        2,
        binding,
        Some(rest_pose.as_ref()),
        vels.as_mut_slice(),
    )
    .unwrap();
    hash_velocities(&mut hasher, &vels);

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

    // Hash every intermediate additive/subtractive/mesh-space stage independently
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
    hash_local_pose(&mut hasher, out.as_ref());

    PoseBlender::apply_additive_local(&mut out.as_mut(), add.as_ref(), -0.15, None, None, &cfg)
        .unwrap();
    hash_local_pose(&mut hasher, out.as_ref());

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

    // Root motion (forward, backward, multi-cycle) + scalars
    let rm0 = clip
        .sample_root_delta(
            RootTime::new(-2, SampleTime::new(3, 1024)),
            RootTime::new(1, SampleTime::new(40, 2048)),
        )
        .unwrap();
    let rm1 = clip
        .sample_root_delta(RootTime::new(2, SampleTime::new(20, 0)), RootTime::ZERO)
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
/// cooker bytes + decode + analytic & smoothed velocity + 3-layer masked blend +
/// intermediate local/subtractive/mesh-space additive + `FullAffine` & `IgnoreParentScale`
/// skinning + rigid `DualQuat` + forward/backward multi-cycle SE(3) root motion + scalars.
pub const GOLDEN_PIPELINE_BLAKE3: &str =
    "1010187e21f547d1031e34286b44797b575619a9af9564ca1ea5ef961b49964f";

/// Verified dispatch levels and common digest for the current target.
#[derive(Debug)]
pub struct ParityReport {
    /// Forced scalar mode.
    pub scalar4: SimdLevel,
    /// Native four-lane mode, or scalar fallback.
    pub wide4: SimdLevel,
    /// Best available mode.
    pub auto: SimdLevel,
    /// Digest shared by all tested modes.
    pub digest: blake3::Hash,
}

/// Check dispatch and the frozen digest for every blend mode available on this build.
pub fn verify_all_backends() -> Result<ParityReport, String> {
    let scalar4 = SimdLevel::resolve(SimdMode::Scalar4);
    let wide4 = SimdLevel::resolve(SimdMode::Wide4);
    let auto = SimdLevel::resolve(SimdMode::Auto);
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let expected = SimdLevel::Neon;
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    let expected = SimdLevel::Sse2;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let expected = SimdLevel::Wasm128;
    #[cfg(not(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    let expected = SimdLevel::Scalar4;
    if scalar4 != SimdLevel::Scalar4 || wide4 != expected {
        return Err(format!(
            "Dispatch mismatch: scalar4={scalar4:?} wide4={wide4:?} expected={expected:?}"
        ));
    }
    let digest = compute_pipeline_digest(SimdMode::Scalar4);
    if digest.to_hex().as_str() != GOLDEN_PIPELINE_BLAKE3 {
        return Err(format!(
            "Scalar4 digest {digest} differs from {GOLDEN_PIPELINE_BLAKE3}"
        ));
    }
    for mode in [
        SimdMode::Wide4,
        SimdMode::Auto,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ] {
        let actual = compute_pipeline_digest(mode);
        if actual != digest {
            return Err(format!(
                "{mode:?} ({:?}) digest {actual} differs from Scalar4 {digest}",
                SimdLevel::resolve(mode)
            ));
        }
    }
    Ok(ParityReport {
        scalar4,
        wide4,
        auto,
        digest,
    })
}
