//! Consolidated integration test binary for `prepose` + `prepose-cook`:
//! - `e2e`: Full cook -> parse -> bind -> sample -> blend -> FK / skinning / DQS & ABI handoff.
//! - `parity`: 5-backend 0-bit-deviation BLAKE3 golden hash verification.
//! - `fuzz`: `proptest` untrusted-input & byte-mutation fuzzing (0 panics, 0 NaNs).
//! - `recipes`: Compile-checked documentation recipes.

mod e2e;
mod fuzz;
mod parity;
mod recipes;
#[cfg(feature = "gltf-fixtures")]
mod regression_baseline;
