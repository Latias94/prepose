//! Cross-platform parity gate shared with the WASI executable.
#![forbid(unsafe_code)]

use prepose::{DeterministicFpGuard, SimdLevel, SimdMode};
use prepose_bench::parity::{GOLDEN_PIPELINE_BLAKE3, verify_all_backends};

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
        // Checks the frozen digest for Scalar4, Wide4, Auto and explicit AVX2 on x86.
        let report = verify_all_backends().unwrap();
        assert_eq!(report.digest.to_hex().as_str(), GOLDEN_PIPELINE_BLAKE3);
        assert!(DeterministicFpGuard::is_canonical_thread_state());
    }
    assert_eq!(DeterministicFpGuard::is_canonical_thread_state(), before);
}
