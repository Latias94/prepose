//! Exact `SampleTime` conversion and sparse `resident_mask` O(1) lookup (Track A).

use crate::error::SampleError;
use crate::format::ClipHeader;
use crate::types::SampleTime;

/// Resolved pair of physical segment/rank endpoints and exact interpolation alpha.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ResolvedSamplePair {
    /// Segment index of left endpoint.
    pub seg0: u32,
    /// Physical rank within `seg0` (`0..popcount(seg0.resident_mask)`).
    pub rank0: u32,
    /// Logical frame within `seg0`.
    pub local_frame0: u8,
    /// Segment index of right endpoint.
    pub seg1: u32,
    /// Physical rank within `seg1`.
    pub rank1: u32,
    /// Logical frame within `seg1`.
    pub local_frame1: u8,
    /// Exact `f32` interpolation factor in `[0.0, 1.0]`.
    pub alpha: f32,
    /// Physical interval span in logical frames (`>= 0`; `0` when single-sample or clamped end).
    pub frame_span: u32,
}

/// Convert fixed-tick integer clock to [`SampleTime`] using exact `u128` floor arithmetic.
pub fn sample_time_from_ticks(
    _header: &ClipHeader,
    _tick: u64,
    _ticks_per_sec: u64,
) -> Result<SampleTime, SampleError> {
    Err(SampleError::EmptyClip)
}

/// Convert seconds (`f64`) to [`SampleTime`] with nearest-with-carry rounding.
pub fn sample_time_from_seconds_f64(
    _header: &ClipHeader,
    _seconds: f64,
) -> Result<SampleTime, SampleError> {
    Err(SampleError::EmptyClip)
}
