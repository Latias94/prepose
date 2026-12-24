//! Wide-SIMD 5-backend bit-exact pose blending, additive/subtractive layers, and root blending (Track B).

use crate::error::BlendError;
use crate::math::SimdMode;
use crate::types::{
    AdditivePoseRef, LocalPoseMut, LocalPoseRef, PoseAccumulatorMut, RootMotionDelta,
    RootTranslationBlend,
};

/// Configuration for multi-layer pose blending.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BlendModeConfig {
    /// Minimum accumulated weight threshold before blending in rest pose (default `0.1`;
    /// use `1.0` for linear fade-to-rest).
    pub threshold: f32,
    /// SIMD backend execution mode (`Auto` selects fastest bit-exact backend).
    pub simd_mode: SimdMode,
    /// Clamp additive/subtractive effective weights to `[0.0, 1.0]` when `true`.
    pub clamp_additive_weight: bool,
}

impl Default for BlendModeConfig {
    fn default() -> Self {
        Self {
            threshold: 0.1,
            simd_mode: SimdMode::Auto,
            clamp_additive_weight: false,
        }
    }
}

/// Single layer descriptor for batch pose blending.
#[derive(Copy, Clone, Debug)]
pub struct BlendLayer<'a> {
    /// Sampled pose for this layer.
    pub pose: LocalPoseRef<'a>,
    /// Global layer weight (non-positive weights are skipped for normal layers).
    pub weight: f32,
    /// Optional per-joint weight mask (`len == pose.joint_count()`).
    pub joint_mask: Option<&'a [f32]>,
    /// Optional coverage mask from [`crate::binding::ClipBinding`].
    pub coverage_mask: Option<&'a [f32]>,
}

/// Stateless wide-SIMD pose blending engine supporting both streaming and batch blending.
#[derive(Copy, Clone, Debug, Default)]
pub struct PoseBlender;

impl PoseBlender {
    /// Reset an accumulator to zero before streaming layers.
    pub fn begin(_acc: &mut PoseAccumulatorMut<'_>) {}

    /// Accumulate one normal layer into `acc`.
    pub fn accumulate_layer(
        _acc: &mut PoseAccumulatorMut<'_>,
        _layer: BlendLayer<'_>,
        _mode: SimdMode,
    ) -> Result<(), BlendError> {
        Err(BlendError::InvalidThreshold)
    }

    /// Finalize accumulated normal layers with `threshold` rest-pose completion and write to `out`.
    pub fn finalize(
        _acc: &PoseAccumulatorMut<'_>,
        _rest: LocalPoseRef<'_>,
        _config: &BlendModeConfig,
        _out: &mut LocalPoseMut<'_>,
    ) -> Result<(), BlendError> {
        Err(BlendError::InvalidThreshold)
    }

    /// Apply a local right-multiplied additive (`weight > 0`) or subtractive (`weight < 0`) layer.
    pub fn apply_additive_local(
        _base: &mut LocalPoseMut<'_>,
        _additive: AdditivePoseRef<'_>,
        _weight: f32,
        _joint_mask: Option<&[f32]>,
        _coverage_mask: Option<&[f32]>,
        _config: &BlendModeConfig,
    ) -> Result<(), BlendError> {
        Err(BlendError::InvalidWeight)
    }
}

/// Blend multiple root motion deltas deterministically.
pub fn blend_root_motion(
    _layers: &[(RootMotionDelta, f32)],
    _policy: RootTranslationBlend,
) -> RootMotionDelta {
    RootMotionDelta::IDENTITY
}
