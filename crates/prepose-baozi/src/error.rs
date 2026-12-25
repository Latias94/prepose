use core::fmt;

use baozi::PostProcessError;
use baozi::scene::{
    AnimationExtrapolation, AnimationInterpolation, EulerOrder, MeshInstanceId, NodeId,
};

/// Errors produced while conditioning or translating a [`baozi::Scene`] into
/// [`prepose_cook::RawSkeleton`] and [`prepose_cook::RawClip`].
#[derive(Debug)]
#[non_exhaustive]
pub enum BridgeError {
    /// Source scene failed structural validation before conditioning or extraction.
    InvalidScene(String),
    /// Post-processing failed inside `baozi`.
    PostProcess(PostProcessError),
    /// Import report contained error-severity diagnostics (or truncated error diagnostics).
    ImportReportHasErrors {
        /// Number of retained error diagnostics.
        error_count: usize,
        /// Whether error-severity diagnostics were omitted due to diagnostic limits.
        truncated_error: bool,
        /// Formatted error messages from retained error diagnostics.
        messages: Vec<String>,
    },
    /// Scene contains zero reachable nodes for skeleton extraction.
    EmptySkeleton,
    /// Reachable node count exceeds the maximum `prepose` joint capacity (`65,534`).
    TooManyJoints {
        /// Number of reachable nodes in `nodes_preorder()`.
        count: usize,
        /// Maximum supported joint count.
        max: usize,
    },
    /// Scene contains nodes unreachable from `scene.roots` or cyclic/inconsistent parent links.
    UnreachableNodes {
        /// Total nodes in `scene.nodes`.
        total_nodes: usize,
        /// Reachable nodes returned by `scene.nodes_preorder()`.
        reachable_nodes: usize,
    },
    /// Node local transform is non-finite or cannot be narrowed to finite `f32`.
    NonFiniteTransform {
        /// Failing scene node ID.
        node: NodeId,
        /// Optional node name.
        name: Option<String>,
    },
    /// Node matrix transform contains shear or cannot be strictly decomposed into TRS.
    ShearedOrNonTrsTransform {
        /// Failing scene node ID.
        node: NodeId,
        /// Optional node name.
        name: Option<String>,
    },
    /// Lossy TRS decomposition exceeded the configured maximum matrix reconstruction error.
    LossyTransformErrorExceeded {
        /// Failing scene node ID.
        node: NodeId,
        /// Optional node name.
        name: Option<String>,
        /// Maximum elementwise reconstruction error against the authored `f64` matrix.
        max_matrix_error: f64,
        /// Configured threshold.
        limit: f64,
    },
    /// Configured lossy matrix error threshold is non-finite or negative.
    InvalidLossyErrorLimit(f64),
    /// Scene unit scale to meters is non-finite or non-positive.
    UnsupportedUnitScale {
        /// Authored `SceneSpace::unit_scale_to_meters`.
        unit_scale_to_meters: Option<f64>,
    },
    /// Clip index passed to [`crate::extract_clip`] is out of bounds.
    ClipOutOfBounds {
        /// Requested clip index.
        clip: usize,
        /// Number of animations in the scene.
        len: usize,
    },
    /// Sample rate numerator or denominator is zero.
    InvalidSampleRate {
        /// Frames-per-second numerator.
        num: u32,
        /// Frames-per-second denominator.
        den: u32,
    },
    /// Clip declared duration is non-finite or negative.
    InvalidClipDuration {
        /// Clip index.
        clip: usize,
        /// Declared duration in seconds.
        duration: f64,
    },
    /// Channel still uses `NodeEulerRotation` (must be baked before extraction).
    UnloweredEulerChannel {
        /// Clip index.
        clip: usize,
        /// Channel index.
        channel: usize,
        /// Animated node ID.
        node: NodeId,
        /// Authored Euler rotation order.
        order: EulerOrder,
    },
    /// Channel still uses `Bezier` interpolation (must be lowered before extraction).
    UnloweredBezierChannel {
        /// Clip index.
        clip: usize,
        /// Channel index.
        channel: usize,
    },
    /// Channel uses an extrapolation mode not faithfully supported by the target policy.
    UnsupportedExtrapolation {
        /// Clip index.
        clip: usize,
        /// Channel index.
        channel: usize,
        /// Channel extrapolation rule.
        extrapolation: AnimationExtrapolation,
    },
    /// Channel uses an unsupported interpolation mode.
    UnsupportedInterpolation {
        /// Clip index.
        clip: usize,
        /// Channel index.
        channel: usize,
        /// Channel interpolation rule.
        interpolation: AnimationInterpolation,
    },
    /// Channel targets an unsupported animation property (such as an opaque or pointer target).
    UnsupportedTarget {
        /// Clip index.
        clip: usize,
        /// Channel index.
        channel: usize,
        /// Human-readable description of the target.
        target: String,
    },
    /// Channel target kind does not match its value payload or expected sample count.
    TargetValueMismatch {
        /// Clip index.
        clip: usize,
        /// Channel index.
        channel: usize,
        /// Reason for mismatch.
        detail: &'static str,
    },
    /// Channel references a node not present in the extracted skeleton.
    UnmappedNode {
        /// Clip index.
        clip: usize,
        /// Channel index.
        channel: usize,
        /// Unmapped scene node ID.
        node: NodeId,
    },
    /// Two channels in the same clip write the same joint transform component.
    DuplicateJointChannel {
        /// Clip index.
        clip: usize,
        /// Target joint index.
        joint: u16,
        /// Component name (`"translation"`, `"rotation"`, or `"scale"`).
        component: &'static str,
    },
    /// Two channels in the same clip write the same morph target weight.
    DuplicateMorphTarget {
        /// Clip index.
        clip: usize,
        /// Target mesh instance ID.
        instance: MeshInstanceId,
        /// Target morph index.
        target_index: u32,
    },
    /// Morph channel references a missing mesh instance, missing mesh, or out-of-range morph target.
    InvalidMorphBinding {
        /// Clip index.
        clip: usize,
        /// Channel index.
        channel: usize,
        /// Target mesh instance ID.
        instance: MeshInstanceId,
        /// Failure detail.
        detail: &'static str,
    },
    /// Total scalar/morph tracks in a clip exceed `prepose::format::MAX_SCALAR_TRACKS`.
    TooManyScalarTracks {
        /// Clip index.
        clip: usize,
        /// Requested scalar track count.
        count: usize,
        /// Maximum supported scalar tracks.
        max: usize,
    },
    /// Channel timestamps are empty, non-finite, negative, or not strictly increasing under
    /// the configured clock check.
    InvalidTimestamps {
        /// Clip index.
        clip: usize,
        /// Channel index.
        channel: usize,
        /// Failure detail.
        detail: &'static str,
    },
    /// Non-finite or zero-length quaternion key value.
    InvalidQuaternion {
        /// Clip index.
        clip: usize,
        /// Channel index.
        channel: usize,
        /// Keyframe index.
        key: usize,
    },
    /// Non-cubic quaternion failed strict unit-length validation.
    NonUnitQuaternion {
        /// Clip index.
        clip: usize,
        /// Channel index.
        channel: usize,
        /// Keyframe index.
        key: usize,
        /// Measured squared norm in `f64`.
        length_sq: f64,
    },
    /// Non-finite numeric sample in translation, scale, scalar, or tangent payload.
    NonFiniteSample {
        /// Clip index.
        clip: usize,
        /// Channel index.
        channel: usize,
        /// Sample index.
        sample: usize,
    },
    /// Invalid root-motion extraction configuration or unresolved root joint.
    InvalidRootMotionConfig {
        /// Clip index.
        clip: usize,
        /// Failure detail.
        detail: &'static str,
    },
    /// Root-motion sampling encountered a degenerate (zero-length or non-finite) interpolated sample.
    DegenerateRootMotionSample {
        /// Clip index.
        clip: usize,
        /// Source joint index.
        joint: u16,
        /// Frame index on the uniform sample grid.
        frame: usize,
        /// Failure detail.
        detail: &'static str,
    },
    /// Root-motion extraction combines `Step` and non-`Step` tracks that `RawRootMotion::step`
    /// cannot faithfully represent simultaneously.
    MixedRootMotionInterpolation {
        /// Clip index.
        clip: usize,
        /// Source joint index.
        joint: u16,
    },
}

impl From<PostProcessError> for BridgeError {
    fn from(value: PostProcessError) -> Self {
        Self::PostProcess(value)
    }
}

impl fmt::Display for BridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidScene(msg) => write!(f, "scene failed validation: {msg}"),
            Self::PostProcess(err) => write!(f, "baozi post-processing failed: {err}"),
            Self::ImportReportHasErrors {
                error_count,
                truncated_error,
                messages,
            } => write!(
                f,
                "baozi import report contains {error_count} error(s) (truncated_error={truncated_error}): {}",
                messages.join("; ")
            ),
            Self::EmptySkeleton => f.write_str("scene contains no reachable nodes for skeleton"),
            Self::TooManyJoints { count, max } => {
                write!(f, "skeleton joint count {count} exceeds maximum {max}")
            }
            Self::UnreachableNodes {
                total_nodes,
                reachable_nodes,
            } => write!(
                f,
                "scene has {total_nodes} nodes in arena but only {reachable_nodes} reachable from roots"
            ),
            Self::NonFiniteTransform { node, name } => {
                write!(f, "node {node:?} ({name:?}) has non-finite transform")
            }
            Self::ShearedOrNonTrsTransform { node, name } => write!(
                f,
                "node {node:?} ({name:?}) has a sheared or non-TRS matrix transform"
            ),
            Self::LossyTransformErrorExceeded {
                node,
                name,
                max_matrix_error,
                limit,
            } => write!(
                f,
                "node {node:?} ({name:?}) lossy TRS reconstruction error {max_matrix_error:.3e} exceeds limit {limit:.3e}"
            ),
            Self::InvalidLossyErrorLimit(limit) => write!(
                f,
                "invalid lossy transform reconstruction error limit {limit} (must be finite and nonnegative)"
            ),
            Self::UnsupportedUnitScale {
                unit_scale_to_meters,
            } => write!(
                f,
                "unsupported scene unit_scale_to_meters {unit_scale_to_meters:?} (must be finite and > 0)"
            ),
            Self::ClipOutOfBounds { clip, len } => {
                write!(f, "clip index {clip} out of bounds for {len} animations")
            }
            Self::InvalidSampleRate { num, den } => {
                write!(f, "invalid sample rate {num}/{den}")
            }
            Self::InvalidClipDuration { clip, duration } => {
                write!(f, "clip {clip} has invalid duration {duration}")
            }
            Self::UnloweredEulerChannel {
                clip,
                channel,
                node,
                order,
            } => write!(
                f,
                "clip {clip} channel {channel} still has unbaked Euler rotation on {node:?} ({order:?})"
            ),
            Self::UnloweredBezierChannel { clip, channel } => write!(
                f,
                "clip {clip} channel {channel} still has unlowered Bezier interpolation"
            ),
            Self::UnsupportedExtrapolation {
                clip,
                channel,
                extrapolation,
            } => write!(
                f,
                "clip {clip} channel {channel} uses unsupported extrapolation {extrapolation:?}"
            ),
            Self::UnsupportedInterpolation {
                clip,
                channel,
                interpolation,
            } => write!(
                f,
                "clip {clip} channel {channel} uses unsupported interpolation {interpolation:?}"
            ),
            Self::UnsupportedTarget {
                clip,
                channel,
                target,
            } => write!(
                f,
                "clip {clip} channel {channel} targets unsupported property {target}"
            ),
            Self::TargetValueMismatch {
                clip,
                channel,
                detail,
            } => write!(
                f,
                "clip {clip} channel {channel} target/value mismatch: {detail}"
            ),
            Self::UnmappedNode {
                clip,
                channel,
                node,
            } => write!(
                f,
                "clip {clip} channel {channel} references node {node:?} absent from extracted skeleton"
            ),
            Self::DuplicateJointChannel {
                clip,
                joint,
                component,
            } => write!(
                f,
                "clip {clip} has duplicate {component} channel for joint {joint}"
            ),
            Self::DuplicateMorphTarget {
                clip,
                instance,
                target_index,
            } => write!(
                f,
                "clip {clip} has duplicate morph channel for {instance:?} target {target_index}"
            ),
            Self::InvalidMorphBinding {
                clip,
                channel,
                instance,
                detail,
            } => write!(
                f,
                "clip {clip} channel {channel} has invalid morph binding on {instance:?}: {detail}"
            ),
            Self::TooManyScalarTracks { clip, count, max } => write!(
                f,
                "clip {clip} scalar track count {count} exceeds maximum {max}"
            ),
            Self::InvalidTimestamps {
                clip,
                channel,
                detail,
            } => write!(
                f,
                "clip {clip} channel {channel} invalid timestamps: {detail}"
            ),
            Self::InvalidQuaternion { clip, channel, key } => {
                write!(
                    f,
                    "clip {clip} channel {channel} key {key} has invalid quaternion"
                )
            }
            Self::NonUnitQuaternion {
                clip,
                channel,
                key,
                length_sq,
            } => write!(
                f,
                "clip {clip} channel {channel} key {key} has non-unit quaternion (len_sq={length_sq})"
            ),
            Self::NonFiniteSample {
                clip,
                channel,
                sample,
            } => write!(
                f,
                "clip {clip} channel {channel} sample {sample} is non-finite"
            ),
            Self::InvalidRootMotionConfig { clip, detail } => {
                write!(f, "clip {clip} invalid root motion config: {detail}")
            }
            Self::DegenerateRootMotionSample {
                clip,
                joint,
                frame,
                detail,
            } => write!(
                f,
                "clip {clip} joint {joint} frame {frame} produced degenerate root-motion sample: {detail}"
            ),
            Self::MixedRootMotionInterpolation { clip, joint } => write!(
                f,
                "clip {clip} joint {joint} mixes Step and continuous interpolation across extracted root-motion components"
            ),
        }
    }
}

impl std::error::Error for BridgeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::PostProcess(err) => Some(err),
            _ => None,
        }
    }
}
