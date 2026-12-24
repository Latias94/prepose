use glam::{Quat, Vec3};
use prepose::{AdditiveMode, DefaultPoseSource, ScaleInheritance, Transform};

/// Parent-before-child skeleton in the same order as the clip's joint tracks.
#[derive(Clone, Debug, Default)]
pub struct RawSkeleton {
    /// Root joints use `prepose::NO_PARENT`.
    pub parents: Vec<u16>,
    /// Bind transforms in parent space.
    pub rest_pose: Vec<Transform>,
    /// Optional local shell radii in meters, overriding presets.
    pub bone_shell_radii: Option<Vec<f32>>,
    /// External binding digest, or FNV-1a of canonical rest data when absent.
    pub skeleton_hash: Option<u64>,
}

/// Interpolation of authored keys before uniform sampling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RawInterpolation {
    /// Linear or shortest-arc normalized linear for rotations.
    Linear,
    /// Hold the left key.
    Step,
    /// Component-wise cubic Hermite with derivatives per second.
    CubicSpline,
}

/// A channel sampled at clip rate or keyed in seconds.
#[derive(Clone, Debug)]
pub enum RawKeyframeTrack<T> {
    /// One sample per frame, holding the last value on a longer timeline.
    Uniform(Vec<T>),
    /// Strictly increasing, nonnegative timestamps.
    Sparse {
        /// Key times in seconds.
        times_sec: Vec<f64>,
        /// Values at the keys.
        values: Vec<T>,
        /// Derivatives arriving at each key, required for cubic splines.
        in_tangents: Option<Vec<T>>,
        /// Derivatives leaving each key, required for cubic splines.
        out_tangents: Option<Vec<T>>,
        /// Sampling rule.
        interpolation: RawInterpolation,
    },
}

/// Missing channels use the clip's default pose source.
#[derive(Clone, Debug, Default)]
pub struct RawJointTrack {
    /// Local orientations.
    pub rotation: Option<RawKeyframeTrack<Quat>>,
    /// Parent-space offsets in meters.
    pub translation: Option<RawKeyframeTrack<Vec3>>,
    /// Local axis scales.
    pub scale: Option<RawKeyframeTrack<Vec3>>,
}

/// Reference poses used to optimize and certify an additive layer at full and half weight.
/// The base is external to the encoded clip. Supply the same base during playback.
#[derive(Clone, Debug)]
pub enum RawAdditiveBase {
    /// One local transform per skeleton joint, held for the entire clip.
    Pose(Vec<Transform>),
    /// One track per joint. Missing channels inherit the skeleton rest pose.
    /// Keys are resampled at the layer's rate and duration, then interpolated
    /// between frames using the same STEP and linear rules as playback.
    Tracks(Vec<RawJointTrack>),
}

/// A synchronized scalar curve, e.g. a morph weight.
#[derive(Clone, Debug)]
pub struct RawScalarTrack {
    /// Input keys.
    pub values: RawKeyframeTrack<f32>,
    /// Maximum absolute error, default `1e-4`.
    pub error_tolerance: Option<f32>,
    /// Holds on the uniform grid, length N-1 or N including the closing interval.
    /// The omitted wrap mode inherits the first interval's mode.
    pub per_interval_step: Option<Vec<bool>>,
}

/// Independent rigid root trajectory.
#[derive(Clone, Debug)]
pub struct RawRootMotion {
    /// Positions in meters.
    pub translations: RawKeyframeTrack<Vec3>,
    /// Orientations.
    pub rotations: RawKeyframeTrack<Quat>,
    /// Hold both channels at playback.
    pub step: bool,
    /// Explicit cycle displacement expressed in the first frame's axes.
    pub cycle_override: Option<(Vec3, Quat)>,
}

/// Animation input. The grid includes time zero and the rounded duration endpoint.
#[derive(Clone, Debug)]
pub struct RawClip {
    /// Frames per second numerator.
    pub sample_rate_num: u32,
    /// Frames per second denominator.
    pub sample_rate_den: u32,
    /// Omit to infer from the longest track. No keys then means zero frames.
    pub duration_sec: Option<f64>,
    /// Interpolate from the last logical frame to the first.
    pub looping: bool,
    /// Source of omitted channels.
    pub default_pose_source: DefaultPoseSource,
    /// Composition convention for the stored transforms.
    pub additive_mode: AdditiveMode,
    /// Optional external base for additive error measurement. Requires an additive mode.
    /// With `None`, errors are measured on the stored transforms alone.
    pub additive_base: Option<RawAdditiveBase>,
    /// One entry per skeleton joint.
    pub joints: Vec<RawJointTrack>,
    /// Optional uncompressed trajectory.
    pub root_motion: Option<RawRootMotion>,
    /// Curves in runtime track order.
    pub scalars: Vec<RawScalarTrack>,
}
impl Default for RawClip {
    fn default() -> Self {
        Self {
            sample_rate_num: 30,
            sample_rate_den: 1,
            duration_sec: None,
            looping: false,
            default_pose_source: DefaultPoseSource::Identity,
            additive_mode: AdditiveMode::None,
            additive_base: None,
            joints: vec![],
            root_motion: None,
            scalars: vec![],
        }
    }
}

/// Preset for object-space error measurement.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum BonePrecisionPreset {
    /// 0.1 mm at 3 cm.
    #[default]
    StandardLimb,
    /// 0.01 mm at 3 cm.
    PrecisionContact,
    /// 0.1 mm at an attachment's maximum reach.
    SocketAttachment {
        /// Reach in meters.
        shell_radius: f32,
    },
    /// 1 mm at 3 cm.
    Cosmetic,
    /// Explicit local measurement parameters.
    Custom(BonePrecisionRule),
}
/// Shell and absolute error budget in meters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BonePrecisionRule {
    /// Radius of the local shell.
    pub shell_radius: f32,
    /// Maximum object-space displacement.
    pub error_tolerance: f32,
}
impl BonePrecisionPreset {
    /// Resolve a preset to its physical parameters.
    pub fn rule(self) -> BonePrecisionRule {
        use BonePrecisionPreset::*;
        let (shell_radius, error_tolerance) = match self {
            StandardLimb => (0.03, 1e-4),
            PrecisionContact => (0.03, 1e-5),
            SocketAttachment { shell_radius } => (shell_radius, 1e-4),
            Cosmetic => (0.03, 1e-3),
            Custom(rule) => return rule,
        };
        BonePrecisionRule {
            shell_radius,
            error_tolerance,
        }
    }
}

/// Compression, preprocessing and metadata policy.
#[derive(Clone, Debug)]
pub struct CookConfig {
    /// Limit on estimated dense working storage, in bytes (default 512 MiB).
    pub max_working_bytes: usize,
    /// Limit on the padded output file, in bytes (default 256 MiB).
    pub max_output_bytes: usize,
    /// 4 or 5. Automatic selects 5 for at most 32 frames and 4 otherwise.
    pub segment_shift: Option<u8>,
    /// Precision of unlisted joints.
    pub default_precision: BonePrecisionPreset,
    /// Per-joint overrides, last entry wins.
    pub per_bone_precision: Vec<(u16, BonePrecisionPreset)>,
    /// Minimum absolute authored scale, preserving the sign of negative zero.
    pub scale_floor: f32,
    /// FK policy for shell measurement.
    pub scale_inheritance: ScaleInheritance,
    /// Remove a redundant closing key after measuring the root cycle.
    pub deduplicate_loop_end_frame: bool,
    /// Distance in meters that raises an extreme translation diagnostic.
    pub rebase_extreme_translation_threshold: f64,
    /// Subtract the first position of extreme root joints and independent root motion.
    /// Restore each reported origin externally. Child offsets retain their full
    /// lever arm and report a zero origin even when they exceed the threshold.
    pub rebase_extreme_translations: bool,
    /// Include per-segment object-space bounds from a sampled envelope with
    /// curvature margins. This does not prove containment at every instant.
    pub emit_bnds: bool,
    /// Include a breadth-first joint schedule.
    pub emit_bfsl: bool,
    /// Search for redundant interior transform frames.
    pub enable_frame_stripping: bool,
    /// Fraction of the error budget available for stripping.
    pub strip_tolerance_factor: f32,
}
impl Default for CookConfig {
    fn default() -> Self {
        Self {
            max_working_bytes: 512 * 1024 * 1024,
            max_output_bytes: prepose::ValidationLimits::default().max_bytes,
            segment_shift: None,
            default_precision: BonePrecisionPreset::StandardLimb,
            per_bone_precision: vec![],
            scale_floor: 1e-4,
            scale_inheritance: ScaleInheritance::FullAffine,
            deduplicate_loop_end_frame: false,
            rebase_extreme_translation_threshold: 100_000.,
            rebase_extreme_translations: false,
            emit_bnds: true,
            emit_bfsl: false,
            enable_frame_stripping: false,
            strip_tolerance_factor: 0.5,
        }
    }
}

/// Nonfatal changes or input quality warnings.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum CookDiagnostic {
    /// At least one scale component on this joint required flooring.
    ScaleFloored(u16),
    /// A channel exceeded the translation threshold.
    ExtremeTranslation {
        /// `None` identifies the root motion trajectory.
        joint: Option<u16>,
        /// Largest distance from the origin in meters.
        distance_m: f64,
        /// Origin subtracted before conversion to storage precision.
        origin: [f64; 3],
    },
    /// A redundant closing frame was removed.
    LoopEndRemoved,
}
/// Result of measuring the actual bitstream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrecisionOutcome {
    /// All sampled errors meet their budgets.
    Certified,
    /// Even the recovery encoding exceeds a budget.
    BestEffortExceeded,
}
/// Encoded clip and measured error statistics.
#[derive(Clone, Debug)]
pub struct CookReport {
    /// Complete `pclip` v0.1 file.
    pub bytes: Vec<u8>,
    /// Padded file size.
    pub total_bytes: usize,
    /// Dense ten-float TRS plus scalar and root samples.
    pub raw_bytes_estimate: usize,
    /// Dense size divided by file size.
    pub compression_ratio: f64,
    /// Worst shell displacement in meters.
    pub max_bone_error_m: f64,
    /// Nearest-rank 99th percentile across all joint/frame and midpoint probes in meters.
    pub p99_bone_error_m: f64,
    /// Worst ratio of a joint displacement to its own tolerance.
    pub max_normalized_error_ratio: f64,
    /// Worst absolute scalar deviation.
    pub max_scalar_error: f64,
    /// Joint and scalar certification status.
    pub precision_outcome: PrecisionOutcome,
    /// Nonfatal preprocessing findings.
    pub diagnostics: Vec<CookDiagnostic>,
}
/// Invalid input, unrepresentable data or an internal round-trip failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum CookError {
    /// Estimated dense working storage exceeds the configured budget.
    WorkingSetExceeded {
        /// Estimated bytes before allocating the dense grid.
        estimated_bytes: u64,
        /// Configured working storage limit.
        max_bytes: u64,
    },
    /// Padded wire size exceeds the configured budget.
    OutputSizeExceeded {
        /// Padded file size.
        actual_bytes: u64,
        /// Configured output limit.
        max_bytes: u64,
    },
    /// Invalid source or configuration.
    Invalid(&'static str),
    /// An additive reference is incompatible with the requested operation.
    InvalidInput(&'static str),
    /// Size or numeric range exceeded.
    Overflow,
    /// The output did not match its wire contract.
    Verification,
}
impl core::fmt::Display for CookError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::WorkingSetExceeded {
                estimated_bytes,
                max_bytes,
            } => write!(
                f,
                "estimated working set {estimated_bytes} bytes exceeds {max_bytes} bytes"
            ),
            Self::OutputSizeExceeded {
                actual_bytes,
                max_bytes,
            } => write!(
                f,
                "output size {actual_bytes} bytes exceeds {max_bytes} bytes"
            ),
            Self::Invalid(s) | Self::InvalidInput(s) => f.write_str(s),
            Self::Overflow => f.write_str("clip size or numeric overflow"),
            Self::Verification => f.write_str("invalid encoded clip"),
        }
    }
}
impl core::error::Error for CookError {}

impl CookReport {
    /// Worst measured shell error in millimeters.
    pub fn max_bone_error_mm(&self) -> f64 {
        self.max_bone_error_m * 1000.
    }
    /// Nearest-rank 99th percentile shell error in millimeters.
    pub fn p99_bone_error_mm(&self) -> f64 {
        self.p99_bone_error_m * 1000.
    }
}
