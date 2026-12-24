//! Run the shared bit-exact parity gate on a native or WASI host.
#![forbid(unsafe_code)]

fn main() -> Result<(), String> {
    let report = prepose_bench::parity::verify_all_backends()?;
    println!(
        "arch={} scalar4={:?} wide4={:?} auto={:?} blake3={}",
        std::env::consts::ARCH,
        report.scalar4,
        report.wide4,
        report.auto,
        report.digest
    );
    Ok(())
}
