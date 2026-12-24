//! Fast-path LOD forward kinematics, mapped skinning palettes, and dual-quaternion export (Track B).

#[cfg(feature = "alloc")]
use alloc::boxed::Box;
use glam::{Affine3A, Mat4};

use crate::error::FkError;
use crate::types::{DualQuat, LocalPoseRef, ScaleInheritance, SkeletonView};

/// Precompiled active-joint ancestor closure for fast far-LOD partial FK.
#[derive(Clone, Debug)]
pub struct CompiledLodMask {
    /// Active DFS joint indices in topological parent-before-child order.
    #[cfg(feature = "alloc")]
    pub active_joints: Box<[u16]>,
}

/// Compute object/world-space [`Affine3A`] transforms for every joint in topological order.
pub fn local_to_model(
    _skeleton: &SkeletonView<'_>,
    _locals: LocalPoseRef<'_>,
    _character_root: Affine3A,
    _scale_inheritance: ScaleInheritance,
    _models: &mut [Affine3A],
) -> Result<(), FkError> {
    Err(FkError::LengthMismatch {
        expected: 0,
        actual: 0,
    })
}

/// Compute full-skeleton GPU skinning [`Mat4`] palette (`space_from_world * model[j] * inv_bind[j]`).
#[allow(clippy::too_many_arguments)]
pub fn local_to_skinning_matrices(
    _skeleton: &SkeletonView<'_>,
    _locals: LocalPoseRef<'_>,
    _character_root: Affine3A,
    _space_from_world: Affine3A,
    _scale_inheritance: ScaleInheritance,
    _inverse_bind: &[Affine3A],
    _model_scratch: &mut [Affine3A],
    _out: &mut [Mat4],
) -> Result<(), FkError> {
    Err(FkError::LengthMismatch {
        expected: 0,
        actual: 0,
    })
}

/// Compute mapped/subset/reordered GPU skinning [`Mat4`] palette (`out[slot] = space * model[palette[slot]] * inv_bind[slot]`).
#[allow(clippy::too_many_arguments)]
pub fn local_to_skinning_matrices_mapped(
    _skeleton: &SkeletonView<'_>,
    _locals: LocalPoseRef<'_>,
    _character_root: Affine3A,
    _space_from_world: Affine3A,
    _scale_inheritance: ScaleInheritance,
    _palette_bones: &[u16],
    _inverse_bind: &[Affine3A],
    _model_scratch: &mut [Affine3A],
    _out: &mut [Mat4],
) -> Result<(), FkError> {
    Err(FkError::LengthMismatch {
        expected: 0,
        actual: 0,
    })
}

/// Compute mapped/subset/reordered GPU skinning [`Affine3A`] palette.
#[allow(clippy::too_many_arguments)]
pub fn local_to_skinning_affines_mapped(
    _skeleton: &SkeletonView<'_>,
    _locals: LocalPoseRef<'_>,
    _character_root: Affine3A,
    _space_from_world: Affine3A,
    _scale_inheritance: ScaleInheritance,
    _palette_bones: &[u16],
    _inverse_bind: &[Affine3A],
    _model_scratch: &mut [Affine3A],
    _out: &mut [Affine3A],
) -> Result<(), FkError> {
    Err(FkError::LengthMismatch {
        expected: 0,
        actual: 0,
    })
}

/// Export unit [`DualQuat`] skinning transforms for rigid (unit-scale) skeletons.
#[allow(clippy::too_many_arguments)]
pub fn local_to_dual_quats(
    _skeleton: &SkeletonView<'_>,
    _locals: LocalPoseRef<'_>,
    _character_root: Affine3A,
    _space_from_world: Affine3A,
    _palette_bones: &[u16],
    _inverse_bind: &[Affine3A],
    _model_scratch: &mut [Affine3A],
    _out: &mut [DualQuat],
) -> Result<(), FkError> {
    Err(FkError::UnsupportedScaleForDualQuat)
}
