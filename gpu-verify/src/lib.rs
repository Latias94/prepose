//! Compile the runtime shader module directly while its public export is pending.
#![no_std]
#![forbid(unsafe_code)]

#[path = "../../crates/prepose/src/shaders.rs"]
pub mod shaders;
