//! Self-contained Section `[6]` Scalar / Morph / IK curve sampling (Track A).

use crate::error::SampleError;
use crate::types::SampleTime;
use crate::wire::ClipView;

impl<'a> ClipView<'a> {
    /// Sample all scalar curves into `out` (`out.len() == header().scalar_track_count`).
    pub fn sample_scalars(&self, _time: SampleTime, _out: &mut [f32]) -> Result<(), SampleError> {
        Err(SampleError::NoScalarCurves)
    }

    /// Sample a single scalar curve by index in O(1) time.
    pub fn sample_scalar(
        &self,
        _time: SampleTime,
        _scalar_index: usize,
    ) -> Result<f32, SampleError> {
        Err(SampleError::NoScalarCurves)
    }
}
