//! Cross-platform parity gate shared with the WASI executable.
#![forbid(unsafe_code)]

use prepose::{
    BulkChunkView, ClipBindingRef, ClipView, DatabaseView, DeterministicFpGuard, JointVelocity,
    LocalPose, SampleTier, SampleTime, SimdLevel, SimdMode,
};
use prepose_bench::parity::{GOLDEN_PIPELINE_BLAKE3, verify_all_backends};
use prepose_bench::{make_humanoid_fixture, transform_bits_eq};
use prepose_cook::{DatabaseConfig, build_database};

#[test]
fn auto_resolves_native_backend() {
    let auto = SimdLevel::resolve(SimdMode::Auto);
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    assert_eq!(auto, SimdLevel::Neon);
    #[cfg(target_arch = "x86_64")]
    assert_eq!(
        auto,
        if std::is_x86_feature_detected!("avx2") {
            SimdLevel::Avx2
        } else {
            SimdLevel::Sse2
        }
    );
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    assert_eq!(auto, SimdLevel::Wasm128);
    assert!(auto.lanes() >= SimdLevel::resolve(SimdMode::Wide4).lanes());
}

#[test]
fn bit_exact_blake3_parity_across_all_available_simd_modes() {
    let before = DeterministicFpGuard::is_canonical_thread_state();
    {
        let _guard = DeterministicFpGuard::enter();
        assert!(DeterministicFpGuard::is_canonical_thread_state());
        // Only blending varies here. ClipView always decodes with Auto.
        let report = verify_all_backends().unwrap();
        assert_eq!(report.digest.to_hex().as_str(), GOLDEN_PIPELINE_BLAKE3);
        assert!(DeterministicFpGuard::is_canonical_thread_state());
    }
    assert_eq!(DeterministicFpGuard::is_canonical_thread_state(), before);
}

#[test]
fn database_decode_pose_and_velocity_match_scalar_bits() {
    let _guard = DeterministicFpGuard::enter();
    let n = 65;
    let fixture = make_humanoid_fixture(n, 64, 0x5EED_C0DE, true);
    let bank = build_database(
        &[(&fixture.skeleton, &fixture.clip, &fixture.config)],
        &DatabaseConfig::default(),
    )
    .unwrap();
    let db = DatabaseView::parse(&bank.database_header).unwrap();
    let hot = ClipView::parse(&bank.hot_clips[0]).unwrap();
    let pages: Vec<_> = bank
        .chunks
        .iter()
        .map(|page| Some(BulkChunkView::parse(&page.bytes).unwrap()))
        .collect();
    let binding = ClipBindingRef::Identity { joint_count: n };
    let rest = LocalPose::from_transforms(&fixture.skeleton.rest_pose);
    let rest = Some(rest.as_ref());
    for (chunks, expected) in [
        (pages.as_slice(), SampleTier::FullResident),
        (&[][..], SampleTier::HotFallback),
    ] {
        for time in [
            SampleTime::ZERO,
            SampleTime::new(5, 12_345),
            SampleTime::new(15, 32_768),
            SampleTime::new(hot.header().logical_frames - 1, 54_321),
        ] {
            let decode = |mode| {
                let mut pose = LocalPose::identity(n, true);
                let mut velocities = vec![JointVelocity::ZERO; n];
                let tier = db
                    .with_simd_mode(mode)
                    .sample_with_velocity(
                        0,
                        hot,
                        time,
                        binding,
                        rest,
                        chunks,
                        &mut pose.as_mut(),
                        &mut velocities[..],
                    )
                    .unwrap();
                assert_eq!(tier, expected);
                (pose, velocities)
            };
            let (reference, velocities) = decode(SimdMode::Scalar4);
            for mode in [SimdMode::Wide4, SimdMode::Auto] {
                let (actual, result) = decode(mode);
                for j in 0..n {
                    assert!(
                        transform_bits_eq(
                            reference.as_ref().transform(j),
                            actual.as_ref().transform(j)
                        ),
                        "pose {mode:?} {expected:?} {time:?} joint {j}"
                    );
                    let bits = |v: JointVelocity| {
                        [v.linear, v.angular].map(|x| x.to_array().map(f32::to_bits))
                    };
                    assert_eq!(
                        bits(velocities[j]),
                        bits(result[j]),
                        "velocity {mode:?} {expected:?} {time:?} joint {j}"
                    );
                }
            }
        }
    }
}
