//! Cross-platform parity gate shared with the WASI executable.
#![forbid(unsafe_code)]

#[test]
fn bit_exact_blake3_parity_across_all_available_simd_modes() {
    prepose_bench::parity::verify_all_backends().unwrap();
}
