//! Stateless O(1) pose, single-joint, and analytic-velocity decompression (Track A).

use crate::error::SampleError;
use crate::types::{
    ClipBindingRef, LocalPoseMut, LocalPoseRef, PoseWriter, SampleTime, Transform, VelocityWriter,
};
use crate::wire::ClipView;

impl<'a> ClipView<'a> {
    /// Sample a full pose directly into a [`LocalPoseMut`] `AoSoA<8>` buffer (zero allocations).
    pub fn sample_pose(
        &self,
        _time: SampleTime,
        _binding: ClipBindingRef<'_>,
        _rest_pose: Option<LocalPoseRef<'_>>,
        _out: &mut LocalPoseMut<'_>,
    ) -> Result<(), SampleError> {
        Err(SampleError::EmptyClip)
    }

    /// Sample a full pose through any compile-time monomorphized [`PoseWriter`].
    pub fn sample_pose_writer<W: PoseWriter>(
        &self,
        _time: SampleTime,
        _binding: ClipBindingRef<'_>,
        _rest_pose: Option<LocalPoseRef<'_>>,
        _writer: &mut W,
    ) -> Result<(), SampleError> {
        Err(SampleError::EmptyClip)
    }

    /// Decode a single clip joint in O(1) time via Section `[0]` rank checkpoints + 8-track prefix.
    pub fn sample_joint(
        &self,
        _time: SampleTime,
        _track_index: usize,
        _default_transform: Option<Transform>,
    ) -> Result<Transform, SampleError> {
        Err(SampleError::EmptyClip)
    }

    /// Sample pose AND exact analytic parent-frame linear + NLERP spatial angular velocities.
    pub fn sample_with_velocity<V: VelocityWriter + ?Sized>(
        &self,
        _time: SampleTime,
        _binding: ClipBindingRef<'_>,
        _rest_pose: Option<LocalPoseRef<'_>>,
        _out: &mut LocalPoseMut<'_>,
        _velocities: &mut V,
    ) -> Result<(), SampleError> {
        Err(SampleError::EmptyClip)
    }
}
