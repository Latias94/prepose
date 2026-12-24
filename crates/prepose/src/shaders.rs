//! WebGPU compute kernels for validated `pclip` v0.1 containers in clip joint order.
//!
//! Parse each clip on the host before uploading its unchanged bytes. Supply matching
//! skeleton data, disjoint output ranges and sufficient space for every dispatch.
//! GPU floating-point results may differ from CPU results by rounding.

// Also buildable as a standalone no_std crate. Inside prepose the crate root sets no_std.
#![allow(
    unused_attributes,
    reason = "no_std is crate-level when built standalone"
)]
#![no_std]
#![forbid(unsafe_code)]

/// Decode nonempty clips with `main(ceil(max_joint_count / 64), instance_count, 1)`.
/// Group 0 contains the pooled clip words, [`GpuDecodeInstance`] array, rest transforms
/// and writable local transforms at bindings 0 through 3. Both transform buffers use
/// the 48-byte `prepose::Transform` layout. Bind a dummy transform for identity clips.
pub const PCLIP_DECODE_WGSL: &str = include_str!("../shaders/pclip_decode.wgsl");

/// Dispatch `main(ceil(level_count / 64), pose_count, 1)` once per increasing BFSL
/// depth, including the root and last levels. Each row is one contiguous pose for
/// the same skeleton. The host must check that parents precede children by depth.
///
/// Group 0 bindings in order are pooled clip words, local transforms, `u32` parents
/// (root `65535`), inverse binds, writable models, writable skin matrices, writable
/// `vec4<f32>` rotation scratch and the [`GpuFkLevelParams`] uniform. Matrices are
/// column-major 4x4 floats. Parents and inverse binds are shared across rows.
/// Character root and palette space transforms are identity.
pub const PCLIP_FK_BFSL_WGSL: &str = include_str!("../shaders/pclip_fk_bfsl.wgsl");

/// One row of the decode dispatch, stored with a 24-byte stride.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct GpuDecodeInstance {
    /// First word of the clip header in the pool, a multiple of four.
    pub clip_word_offset: u32,
    /// First rest transform for bind-pose defaults, in transform elements.
    pub rest_pose_offset: u32,
    /// First output transform, in transform elements.
    pub out_pose_offset: u32,
    /// Logical frame before loop wrapping or end clamping.
    pub frame: u32,
    /// Fraction of a frame in units of 1/65536, in `0..=65535`.
    pub fraction_u16: u32,
    /// Number of joints in the clip header.
    pub joint_count: u32,
}

/// Uniform for one BFSL depth dispatch, shared by all poses in the batch.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct GpuFkLevelParams {
    /// Pool word index of `max_depth`, computed as `clip_word_offset` plus the
    /// payload offset from `BfsScheduleView::raw_location().1`.
    pub bfsl_word_offset: u32,
    /// Zero-based depth through `max_depth` inclusive.
    pub level: u32,
    /// First joint element in the locals, model, skin and rotation buffers.
    pub pose_offset: u32,
    /// Use `0` for full affine inheritance and `1` for parent scale compensation.
    pub ignore_parent_scale: u32,
}
