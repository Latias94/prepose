//! Owned and borrowed `AoSoA<8>` pose and accumulator operations.

use glam::Vec3;

#[cfg(feature = "alloc")]
use crate::{AdditivePose, LocalPose, PoseAccumulator, blocks_for_joints};
use crate::{
    BlendError, LocalPoseMut, LocalPoseRef, PoseAccumulatorMut, PoseWriter, ScaleBlock8, TrBlock8,
    Transform,
};

pub(crate) fn check_count(expected: usize, actual: usize) -> Result<(), BlendError> {
    if expected != actual {
        return Err(BlendError::JointCountMismatch { expected, actual });
    }
    Ok(())
}

impl LocalPoseRef<'_> {
    /// Export exactly one transform per logical joint in skeleton order.
    pub fn write_transforms(&self, out: &mut [Transform]) -> Result<(), BlendError> {
        check_count(self.joint_count, out.len())?;
        for (i, dst) in out.iter_mut().enumerate() {
            *dst = self.transform(i);
        }
        Ok(())
    }

    /// Stream directly into a downstream solver without a staging buffer.
    pub fn write_to_writer<W: PoseWriter + ?Sized>(&self, writer: &mut W) {
        for i in 0..self.joint_count {
            writer.write_transform(i, self.transform(i));
        }
    }

    /// Stream directly into a downstream solver, propagating length or storage errors.
    pub fn try_write_to_writer<W: PoseWriter + ?Sized>(
        &self,
        writer: &mut W,
    ) -> Result<(), crate::SampleError> {
        if let Some(actual) = writer.expected_len() {
            if actual != self.joint_count {
                return Err(crate::SampleError::LengthMismatch {
                    expected: self.joint_count,
                    actual,
                });
            }
        }
        for i in 0..self.joint_count {
            writer.try_write_transform(i, self.transform(i))?;
        }
        Ok(())
    }
}

impl LocalPoseMut<'_> {
    /// Reset every lane, including any reserved scale storage, to identity.
    pub fn reset_identity(&mut self) {
        self.tr.fill(TrBlock8::IDENTITY);
        if let Some(scale) = self.scale_blocks_mut_raw() {
            scale.fill(ScaleBlock8::IDENTITY);
        }
        self.all_scales_unit.set(true);
    }

    /// Copy a pose, keeping unit scales implicit when the destination tracks the flag.
    pub fn copy_from(&mut self, src: LocalPoseRef<'_>) -> Result<(), BlendError> {
        check_count(self.joint_count, src.joint_count())?;
        if !src.all_scales_unit() {
            let dst = self
                .scale_blocks_mut_raw()
                .ok_or(BlendError::MissingScaleStorage)?;
            dst.copy_from_slice(src.scale_blocks().ok_or(BlendError::MissingScaleStorage)?);
        }
        self.tr.copy_from_slice(src.tr_blocks());
        self.set_all_scales_unit(src.all_scales_unit());
        self.restore_padding_lanes();
        Ok(())
    }

    /// Import a dense array, checking storage before changing any joint.
    pub fn copy_from_transforms(&mut self, src: &[Transform]) -> Result<(), BlendError> {
        check_count(self.joint_count, src.len())?;
        let unit = src.iter().all(|t| t.scale == Vec3::ONE);
        if !unit && !self.has_scale_storage() {
            return Err(BlendError::MissingScaleStorage);
        }
        self.import(src, unit);
        Ok(())
    }

    fn import(&mut self, src: &[Transform], unit: bool) {
        self.set_all_scales_unit(unit);
        for (i, t) in src.iter().enumerate() {
            self.set_translation(i, t.translation);
            self.set_rotation(i, t.rotation);
            if !unit {
                self.set_scale(i, t.scale);
            }
        }
        self.restore_padding_lanes();
    }
}

#[cfg(feature = "alloc")]
impl LocalPose {
    /// Allocate an identity pose with optional reserved scale storage.
    pub fn identity(joint_count: usize, with_scale: bool) -> Self {
        let blocks = blocks_for_joints(joint_count);
        Self {
            joint_count,
            tr: alloc::vec![TrBlock8::IDENTITY; blocks].into_boxed_slice(),
            scale: with_scale
                .then(|| alloc::vec![ScaleBlock8::IDENTITY; blocks].into_boxed_slice()),
            all_scales_unit: true,
        }
    }

    /// Import a dense pose, allocating scale blocks only when needed.
    pub fn from_transforms(src: &[Transform]) -> Self {
        let scaled = src.iter().any(|t| t.scale != Vec3::ONE);
        let mut pose = Self::identity(src.len(), scaled);
        pose.with_mut(|view| view.import(src, !scaled));
        pose
    }

    /// Import a dense pose with an explicit scale storage policy.
    pub fn from_transforms_with_scale_storage(
        src: &[Transform],
        allocate_scale: bool,
    ) -> Result<Self, BlendError> {
        let mut pose = Self::identity(src.len(), allocate_scale);
        pose.with_mut(|view| view.copy_from_transforms(src))?;
        Ok(pose)
    }

    /// Run an edit against [`Self::as_mut`].
    pub fn with_mut<R>(&mut self, edit: impl FnOnce(&mut LocalPoseMut<'_>) -> R) -> R {
        let mut view = self.as_mut();
        edit(&mut view)
    }

    /// Number of logical joints.
    pub fn joint_count(&self) -> usize {
        self.joint_count
    }
    /// Number of eight-joint blocks.
    pub fn block_count(&self) -> usize {
        self.tr.len()
    }
    /// Whether scale blocks have been allocated.
    pub fn has_scale_storage(&self) -> bool {
        self.scale.is_some()
    }
    /// Whether every scale is guaranteed to be one.
    pub fn all_scales_unit(&self) -> bool {
        self.all_scales_unit
    }

    /// Lazily reserve unit-scale blocks without disturbing existing data.
    pub fn ensure_scale_storage(&mut self) {
        self.scale.get_or_insert_with(|| {
            alloc::vec![ScaleBlock8::IDENTITY; self.tr.len()].into_boxed_slice()
        });
    }

    /// Reset all joints without reallocating.
    pub fn reset_identity(&mut self) {
        self.with_mut(|view| view.reset_identity());
    }
    /// Export exactly one transform per logical joint.
    pub fn write_transforms(&self, out: &mut [Transform]) -> Result<(), BlendError> {
        self.as_ref().write_transforms(out)
    }
}

#[cfg(feature = "alloc")]
impl AdditivePose {
    /// Allocate a neutral delta pose.
    pub fn identity(joint_count: usize, with_scale: bool) -> Self {
        Self::from_local(LocalPose::identity(joint_count, with_scale))
    }
    /// Interpret local transforms as additive deltas.
    pub fn from_local(pose: LocalPose) -> Self {
        Self { pose }
    }
    /// Recover the underlying local pose without copying.
    pub fn into_local(self) -> LocalPose {
        self.pose
    }
    /// Borrow the local delta buffer.
    pub fn as_mut(&mut self) -> LocalPoseMut<'_> {
        self.pose.as_mut()
    }
    /// Edit deltas and propagate the scale flag back to the owner.
    pub fn with_mut<R>(&mut self, edit: impl FnOnce(&mut LocalPoseMut<'_>) -> R) -> R {
        self.pose.with_mut(edit)
    }
}

impl PoseAccumulatorMut<'_> {
    /// Clear all sums and pass metadata.
    pub fn reset(&mut self) {
        self.tr.fill(TrBlock8::ZERO);
        if let Some(scale) = &mut self.scale {
            scale.fill(ScaleBlock8::ZERO);
        }
        self.weights.fill([0.0; 8]);
        *self.meta = Default::default();
    }
}

#[cfg(feature = "alloc")]
impl PoseAccumulator {
    /// Allocate zeroed sums for a streaming blend.
    pub fn new(joint_count: usize, with_scale: bool) -> Self {
        let blocks = blocks_for_joints(joint_count);
        Self {
            joint_count,
            tr: alloc::vec![TrBlock8::ZERO; blocks].into_boxed_slice(),
            scale: with_scale.then(|| alloc::vec![ScaleBlock8::ZERO; blocks].into_boxed_slice()),
            weights: alloc::vec![[0.0; 8]; blocks].into_boxed_slice(),
            meta: Default::default(),
        }
    }
    /// Number of logical joints.
    pub fn joint_count(&self) -> usize {
        self.joint_count
    }
    /// Whether scale sums have been allocated.
    pub fn has_scale_storage(&self) -> bool {
        self.scale.is_some()
    }
    /// Clear sums and pass metadata without reallocating.
    pub fn reset(&mut self) {
        self.as_mut().reset();
    }
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;

    #[test]
    fn dense_round_trip_and_storage_transitions() {
        let mut src = [Transform::IDENTITY; 9];
        src[8].translation = Vec3::new(1.0, -0.0, 3.0);
        let mut pose = LocalPose::from_transforms(&src);
        assert!(!pose.has_scale_storage());
        src[8].scale = Vec3::splat(2.0);
        assert_eq!(
            LocalPose::from_transforms_with_scale_storage(&src, false),
            Err(BlendError::MissingScaleStorage)
        );
        pose.ensure_scale_storage();
        pose.with_mut(|dst| dst.copy_from_transforms(&src)).unwrap();
        assert!(!pose.all_scales_unit());
        let mut copy = LocalPose::identity(9, true);
        copy.with_mut(|dst| pose.as_ref().write_to_writer(dst));
        let mut out = [Transform::IDENTITY; 9];
        copy.write_transforms(&mut out).unwrap();
        assert_eq!(out, src);
        assert_eq!(out[8].translation.y.to_bits(), (-0.0f32).to_bits());
        assert!(copy.write_transforms(&mut out[..8]).is_err());
        pose.reset_identity();
        copy.with_mut(|dst| dst.copy_from(pose.as_ref())).unwrap();
        assert!(copy.all_scales_unit());
        assert_eq!(copy.as_ref().scale(8), Vec3::ONE);
        assert_eq!(copy.as_ref().scale_blocks().unwrap()[1].sx[0], 2.0);
    }
}

#[cfg(test)]
mod borrowed_tests {
    use super::*;
    use crate::{AccumulatorMeta, BlendModeConfig, PoseBlender};
    use glam::Quat;

    #[test]
    fn untracked_unit_scales_survive_reborrowing_and_zeroed_accumulator() {
        let unit = LocalPoseRef::try_new(1, &[TrBlock8::IDENTITY], None, true).unwrap();
        let mut tr = [TrBlock8::IDENTITY];
        let mut scales = [ScaleBlock8::IDENTITY];
        let mut sums = [TrBlock8::IDENTITY];
        let mut scale_sums = [ScaleBlock8::IDENTITY];
        let mut weights = [[2.0; 8]];
        let mut meta = AccumulatorMeta {
            num_passes: 7,
            global_weight: 2.0,
            has_non_unit_scale: true,
            has_partial_pass: true,
        };
        let acc = PoseAccumulatorMut::try_new_zeroed(
            1,
            &mut sums,
            Some(&mut scale_sums),
            &mut weights,
            &mut meta,
        )
        .unwrap();
        assert_eq!(acc.tr_blocks(), &[TrBlock8::ZERO]);
        assert_eq!(acc.scale_blocks().unwrap(), &[ScaleBlock8::ZERO]);
        assert_eq!(acc.weight_blocks(), &[[0.0; 8]]);
        assert_eq!(*acc.meta, AccumulatorMeta::default());
        for finalize in [false, true] {
            let mut out = LocalPoseMut::try_new(1, &mut tr, Some(&mut scales)).unwrap();
            assert!(out.set_scale(0, Vec3::splat(2.0)));
            if finalize {
                PoseBlender::finalize(&acc, unit, &BlendModeConfig::default(), &mut out).unwrap();
            } else {
                out.copy_from(unit).unwrap();
            }
            let view = LocalPoseMut::try_new(1, &mut tr, Some(&mut scales)).unwrap();
            assert_eq!(view.as_ref().scale(0), Vec3::ONE);
        }
    }

    #[test]
    fn direct_scale_edits_materialize_units_and_missing_storage_is_atomic() {
        let mut tr = [TrBlock8::IDENTITY];
        let mut scales = [ScaleBlock8::ZERO];
        let mut unit = true;
        let mut view =
            LocalPoseMut::try_new_tracked(2, &mut tr, Some(&mut scales), &mut unit).unwrap();
        view.scale_blocks_mut().unwrap()[0].sx[0] = 2.0;
        assert_eq!(view.as_ref().scale(0), Vec3::new(2.0, 1.0, 1.0));
        assert!(view.set_scale(1, Vec3::splat(3.0)));
        assert_eq!(view.as_ref().scale(0), Vec3::new(2.0, 1.0, 1.0));
        assert!(!unit);
        let mut unscaled = LocalPoseMut::try_new(2, &mut tr, None).unwrap();
        assert!(!unscaled.set_transform(0, Transform::new(Vec3::X, -Quat::IDENTITY, Vec3::ZERO)));
        assert_eq!(unscaled.as_ref().transform(0), Transform::IDENTITY);
    }
}
