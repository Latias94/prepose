//! High-precision Root Motion sampling and multi-cycle SE(3) delta extraction (Track A).

use glam::{Quat, Vec3};

use crate::error::SampleError;
use crate::types::{RootMotionDelta, RootTime, SampleTime};
use crate::wire::ClipView;

impl<'a> ClipView<'a> {
    /// Sample root translation and unit rotation at `time` within the primary cycle.
    pub fn sample_root(&self, _time: SampleTime) -> Result<(Vec3, Quat), SampleError> {
        Err(SampleError::NoRootMotion)
    }

    /// Sample exact cycle-aware SE(3) root displacement `X(from)^-1 * X(to)` across forward,
    /// backward, or multi-cycle looping intervals.
    pub fn sample_root_delta(
        &self,
        _from: RootTime,
        _to: RootTime,
    ) -> Result<RootMotionDelta, SampleError> {
        Err(SampleError::NoRootMotion)
    }
}
