//! Structured, `#![no_std]`-compatible error types for `prepose`.

use core::fmt;

/// Errors produced when parsing or validating a `pclip` binary container.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ClipError {
    /// Input buffer is shorter than the fixed 128-byte header or truncated mid-section.
    Truncated,
    /// Input byte length is not a multiple of 4 or does not match `header.total_words * 4`.
    InvalidLength,
    /// Magic bytes did not match `*b"PCLP"` (`0x504C_4350` LE).
    InvalidMagic,
    /// Container major/minor version is unsupported by this decoder.
    UnsupportedVersion {
        /// Encoded major version.
        major: u16,
        /// Encoded minor version.
        minor: u16,
    },
    /// One or more bits in `required_features` are unknown to this decoder.
    UnsupportedFeature(u32),
    /// Reserved bits in a header, mode, segment, or format field were non-zero.
    NonZeroReservedBits,
    /// Content hash check failed.
    ChecksumMismatch {
        /// Expected hash stored in header word 15.
        expected: u32,
        /// Recomputed hash over container words.
        actual: u32,
    },
    /// A configured safety limit in [`crate::format::ValidationLimits`] was exceeded.
    LimitExceeded {
        /// Human-readable limit category.
        what: &'static str,
        /// Actual count encountered.
        actual: u64,
        /// Configured upper bound.
        max: u64,
    },
    /// A section offset/length was out of bounds, overlapped another section, or was misordered.
    InvalidSectionLayout,
    /// Header counts, sample rate, segment shift, or mode enums were invalid or inconsistent.
    InvalidHeader(&'static str),
    /// Sub-track classification, STEP flags, or O(1) rank checkpoints were invalid or inconsistent.
    InvalidClassification(&'static str),
    /// A segment descriptor, `resident_mask`, format byte, prefix sum, or bit length was invalid.
    InvalidSegment(&'static str),
    /// A constant pool, clip range, segment range, root motion, or scalar value was non-finite,
    /// subnormal, negative-extent, or degenerate.
    InvalidNumericData(&'static str),
    /// Root motion section metadata or payload was malformed.
    InvalidRootMotion(&'static str),
    /// Scalar curves section metadata or payload was malformed.
    InvalidScalarSection(&'static str),
    /// Optional metadata TLV section was malformed.
    InvalidMetadata(&'static str),
}

impl fmt::Display for ClipError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => f.write_str("pclip buffer is truncated"),
            Self::InvalidLength => {
                f.write_str("pclip byte length does not match header word count")
            }
            Self::InvalidMagic => f.write_str("invalid pclip magic"),
            Self::UnsupportedVersion { major, minor } => {
                write!(f, "unsupported pclip version {major}.{minor}")
            }
            Self::UnsupportedFeature(bits) => {
                write!(f, "unsupported pclip required_features mask 0x{bits:08x}")
            }
            Self::NonZeroReservedBits => f.write_str("non-zero reserved bits in pclip"),
            Self::ChecksumMismatch { expected, actual } => {
                write!(
                    f,
                    "pclip checksum mismatch: expected 0x{expected:08x}, got 0x{actual:08x}"
                )
            }
            Self::LimitExceeded { what, actual, max } => {
                write!(f, "pclip {what} limit exceeded: {actual} > {max}")
            }
            Self::InvalidSectionLayout => {
                f.write_str("invalid or overlapping pclip section layout")
            }
            Self::InvalidHeader(msg) => write!(f, "invalid pclip header: {msg}"),
            Self::InvalidClassification(msg) => write!(f, "invalid pclip classification: {msg}"),
            Self::InvalidSegment(msg) => write!(f, "invalid pclip segment: {msg}"),
            Self::InvalidNumericData(msg) => write!(f, "invalid pclip numeric data: {msg}"),
            Self::InvalidRootMotion(msg) => write!(f, "invalid pclip root motion: {msg}"),
            Self::InvalidScalarSection(msg) => write!(f, "invalid pclip scalar section: {msg}"),
            Self::InvalidMetadata(msg) => write!(f, "invalid pclip metadata section: {msg}"),
        }
    }
}

impl core::error::Error for ClipError {}

/// Errors produced when sampling a validated [`crate::wire::ClipView`].
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum SampleError {
    /// Clip has `logical_frames == 0`.
    EmptyClip,
    /// Requested joint or scalar index is out of range for the clip.
    TrackOutOfBounds {
        /// Requested index.
        index: usize,
        /// Available count.
        len: usize,
    },
    /// Output pose or velocity slice length did not match the bound skeleton or clip joint count.
    LengthMismatch {
        /// Expected length.
        expected: usize,
        /// Actual length provided.
        actual: usize,
    },
    /// Invalid time argument or a root displacement or velocity outside the finite `f32` range.
    InvalidTime,
    /// Clip has no root motion section.
    NoRootMotion,
    /// Clip has no scalar curves section.
    NoScalarCurves,
    /// Clip uses `DefaultPoseSource::SkeletonBindPose` but no matching rest pose was provided.
    MissingRestPose,
    /// Binding does not match the clip's joint count or skeleton contract.
    IncompatibleBinding,
    /// Requested output buffer lacks scale storage when scale data must be written.
    MissingScaleStorage,
}

impl fmt::Display for SampleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyClip => f.write_str("cannot sample an empty clip (logical_frames == 0)"),
            Self::TrackOutOfBounds { index, len } => {
                write!(f, "track index {index} out of bounds for length {len}")
            }
            Self::LengthMismatch { expected, actual } => {
                write!(f, "length mismatch: expected {expected}, got {actual}")
            }
            Self::InvalidTime => f.write_str("invalid or non-finite sample time"),
            Self::NoRootMotion => f.write_str("clip does not contain a root motion section"),
            Self::NoScalarCurves => f.write_str("clip does not contain a scalar curves section"),
            Self::MissingRestPose => {
                f.write_str("clip requires a skeleton bind pose for Default sub-tracks")
            }
            Self::IncompatibleBinding => {
                f.write_str("clip binding does not match clip or skeleton")
            }
            Self::MissingScaleStorage => {
                f.write_str("output pose lacks ScaleBlock8 storage for non-unit scale clip")
            }
        }
    }
}

impl core::error::Error for SampleError {}

/// Errors produced when building a [`crate::binding::ClipBinding`].
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum BindError {
    /// Clip and target skeleton hashes did not match for `SkeletonBindPose` resolution.
    SkeletonHashMismatch {
        /// Hash recorded in the clip header.
        clip_hash: u64,
        /// Hash provided by the target skeleton view.
        skeleton_hash: u64,
    },
    /// Track-to-joint mapping length did not match the clip joint count.
    TrackCountMismatch {
        /// Clip joint count.
        expected: usize,
        /// Mapping length provided.
        actual: usize,
    },
    /// A mapped target joint index was out of range for the target skeleton.
    JointOutOfBounds {
        /// Offending target joint index.
        joint: u16,
        /// Target skeleton joint count.
        skeleton_len: usize,
    },
    /// Two clip tracks mapped to the same target skeleton joint.
    DuplicateTargetJoint(u16),
    /// Coverage is negative, non-finite, or inconsistent with the missing-joint policy.
    InvalidCoverageMask {
        /// Target joint index in the coverage mask.
        joint: usize,
    },
    /// Target skeleton joint count exceeds `MAX_JOINTS`.
    TooManyJoints(usize),
}

impl fmt::Display for BindError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SkeletonHashMismatch {
                clip_hash,
                skeleton_hash,
            } => write!(
                f,
                "skeleton hash mismatch: clip 0x{clip_hash:016x} != skeleton 0x{skeleton_hash:016x}"
            ),
            Self::TrackCountMismatch { expected, actual } => {
                write!(
                    f,
                    "track mapping count mismatch: expected {expected}, got {actual}"
                )
            }
            Self::JointOutOfBounds {
                joint,
                skeleton_len,
            } => write!(
                f,
                "mapped target joint {joint} out of bounds for skeleton of len {skeleton_len}"
            ),
            Self::DuplicateTargetJoint(joint) => {
                write!(f, "multiple clip tracks mapped to target joint {joint}")
            }
            Self::InvalidCoverageMask { joint } => {
                write!(f, "invalid coverage mask at joint {joint}")
            }
            Self::TooManyJoints(len) => write!(f, "skeleton joint count {len} exceeds MAX_JOINTS"),
        }
    }
}

impl core::error::Error for BindError {}

/// Errors produced during wide-SIMD pose blending.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum BlendError {
    /// Two pose or accumulator buffers have different joint counts.
    JointCountMismatch {
        /// Expected joint count.
        expected: usize,
        /// Actual joint count.
        actual: usize,
    },
    /// Blend threshold was non-finite or `<= 0.0`.
    InvalidThreshold,
    /// Layer weight was non-finite.
    InvalidWeight,
    /// Joint weight mask length did not match the skeleton joint count.
    MaskLengthMismatch {
        /// Expected mask length.
        expected: usize,
        /// Actual mask length.
        actual: usize,
    },
    /// Subtractive scale denominator was too close to zero in strict checked mode.
    SingularSubtractiveScale {
        /// Offending joint index.
        joint: usize,
    },
    /// Output pose lacks scale storage when blended pose requires non-unit scales.
    MissingScaleStorage,
    /// Skeleton parent array violated topological parent-before-child ordering (`parent >= joint`).
    InvalidTopology {
        /// Offending joint index.
        joint: usize,
        /// Offending parent index.
        parent: u16,
    },
}

impl fmt::Display for BlendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::JointCountMismatch { expected, actual } => {
                write!(
                    f,
                    "pose joint count mismatch: expected {expected}, got {actual}"
                )
            }
            Self::InvalidThreshold => f.write_str("blend threshold must be finite and > 0"),
            Self::InvalidWeight => f.write_str("blend layer weight must be finite"),
            Self::MaskLengthMismatch { expected, actual } => {
                write!(
                    f,
                    "joint mask length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::SingularSubtractiveScale { joint } => {
                write!(f, "singular subtractive scale denominator at joint {joint}")
            }
            Self::MissingScaleStorage => {
                f.write_str("target pose lacks ScaleBlock8 storage for non-unit blended scales")
            }
            Self::InvalidTopology { joint, parent } => write!(
                f,
                "invalid skeleton topology at joint {joint}: parent {parent} must be < {joint} or u16::MAX"
            ),
        }
    }
}

impl core::error::Error for BlendError {}

/// Errors produced during fast-path forward kinematics or skinning export.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum FkError {
    /// Skeleton, pose, model, or skinning slice lengths did not match.
    LengthMismatch {
        /// Expected length.
        expected: usize,
        /// Actual length provided.
        actual: usize,
    },
    /// Skeleton parent array violated topological parent-before-child ordering (`parent[i] >= i`).
    InvalidTopology {
        /// Offending joint index.
        joint: usize,
        /// Offending parent value.
        parent: u16,
    },
    /// A palette bone index was out of bounds for the skeleton.
    PaletteBoneOutOfBounds {
        /// Offending bone index.
        bone: u16,
        /// Skeleton joint count.
        skeleton_len: usize,
    },
    /// Dual-quaternion skinning was requested on a pose with non-uniform or negative scale.
    UnsupportedScaleForDualQuat,
}

impl fmt::Display for FkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch { expected, actual } => {
                write!(
                    f,
                    "FK buffer length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::InvalidTopology { joint, parent } => {
                write!(
                    f,
                    "invalid skeleton topology at joint {joint}: parent {parent} must be < {joint} or u16::MAX"
                )
            }
            Self::PaletteBoneOutOfBounds { bone, skeleton_len } => {
                write!(
                    f,
                    "palette bone {bone} out of bounds for skeleton of len {skeleton_len}"
                )
            }
            Self::UnsupportedScaleForDualQuat => {
                f.write_str("dual-quaternion export requires rigid (unit-scale) transforms")
            }
        }
    }
}

impl core::error::Error for FkError {}
