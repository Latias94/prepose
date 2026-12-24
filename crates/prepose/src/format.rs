//! Normative `pclip` v0.1 wire-format constants, descriptors, bit helpers, and CRC32C.
//!
//! All multi-byte fields are explicitly serialized little-endian `u32` words (`total_words % 4 == 0`,
//! 16-byte aligned for WebGPU Mega-SSBO pooling). Rust struct memory layouts never define the wire ABI.

/// Four-byte little-endian magic (`*b"PCLP"`).
pub const MAGIC: u32 = 0x504C_4350;
/// Supported container major version (`0` for pre-1.0 `pclip` v0.1).
pub const VERSION_MAJOR: u16 = 0;
/// Supported container minor version (`1` for `pclip` v0.1).
pub const VERSION_MINOR: u16 = 1;

/// Fixed common header size in `u32` words (64 bytes).
pub const COMMON_HEADER_WORDS: usize = 16;
/// Number of fixed section directory entries.
pub const SECTION_COUNT: usize = 8;
/// Fixed front-matter size in `u32` words: 16 common header + 16 section directory = 32 words (128 bytes).
pub const FRONT_MATTER_WORDS: usize = COMMON_HEADER_WORDS + SECTION_COUNT * 2;
/// Fixed segment directory entry size in `u32` words (32 bytes).
pub const SEGMENT_DESC_WORDS: usize = 8;

/// Maximum joint count supported in `pclip` v0.1 (aligned with `afterpose::Skeleton`; `u16::MAX` is root sentinel).
pub const MAX_JOINTS: usize = 65_534;
/// Maximum scalar curve tracks supported in `pclip` v0.1.
pub const MAX_SCALAR_TRACKS: usize = 65_534;
/// Sentinel value for root bones (no parent).
pub const NO_PARENT: u16 = u16::MAX;

/// Valid `segment_shift` for 16-frame segments.
pub const SEGMENT_SHIFT_16: u8 = 4;
/// Valid `segment_shift` for 32-frame segments.
pub const SEGMENT_SHIFT_32: u8 = 5;

/// Sub-track format `width_code`: segment-constant (`UNORM16` in segment range slot, 0 animated bits).
pub const WIDTH_SEG_CONST: u8 = 0;
/// Sub-track format `width_code`: maximum quantized width (23 bits per kept component).
pub const WIDTH_MAX_QUANT: u8 = 23;
/// Sub-track format `width_code`: 128-bit raw XYZW quaternion escape hatch (rotations only).
pub const WIDTH_QUAT_F32: u8 = 30;
/// Sub-track format `width_code`: raw 32-bit `f32` per kept component (96 bits for R/T/3D-S, 32 bits for uniform S).
pub const WIDTH_RAW: u8 = 31;

/// Threshold `2^-120` (~7.523e-37): values strictly below this non-zero magnitude are treated as
/// subnormal / denormal-DoS hazards during untrusted clip validation.
pub const SUBNORMAL_CUTOFF: f32 = f32::from_bits(0x0380_0000); // exponent 7 => 2^(7 - 127) = 2^-120

/// Exact `f32` reciprocal of `255.0` (`RN32(1.0 / 255.0)`).
pub const INV_255: f32 = (1.0_f64 / 255.0_f64) as f32;
/// Exact `f32` reciprocal of `65535.0` (`RN32(1.0 / 65535.0)`).
pub const INV_65535: f32 = (1.0_f64 / 65_535.0_f64) as f32;
/// Exact `f32` reciprocal of `65536.0` (`2^-16`, lossless power of two).
pub const INV_65536: f32 = 1.0_f32 / 65_536.0_f32;

/// Segment range endpoints, rounded after multiplying by the binary32 reciprocal.
pub const INV_255_LUT: [f32; 256] = {
    let mut values = [0.0; 256];
    let mut i = 0;
    while i < values.len() {
        values[i] = (i as f32) * INV_255;
        i += 1;
    }
    values
};

// Validated three-component tracks only. Codes 24..=29 are reserved.
pub(crate) const BITS_PER_FMT_3: [u8; 32] = [
    0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48, 51, 54, 57, 60, 63, 66, 69, 0,
    0, 0, 0, 0, 0, 128, 96,
];

/// Precomputed reciprocal table `INV_MAX[n] = RN32(1.0 / ((1 << n) - 1))` for `n in 0..=23`.
///
/// Entry `0` is `0.0` (unused; `width == 0` uses [`INV_65535`]). For every `n in 1..=23`,
/// `(((1u32 << n) - 1) as f32) * INV_MAX[n] == 1.0_f32` bit-for-bit in IEEE-754 binary32.
pub const INV_MAX_TABLE: [f32; 24] = [
    0.0,
    (1.0_f64 / ((1_u64 << 1) - 1) as f64) as f32,
    (1.0_f64 / ((1_u64 << 2) - 1) as f64) as f32,
    (1.0_f64 / ((1_u64 << 3) - 1) as f64) as f32,
    (1.0_f64 / ((1_u64 << 4) - 1) as f64) as f32,
    (1.0_f64 / ((1_u64 << 5) - 1) as f64) as f32,
    (1.0_f64 / ((1_u64 << 6) - 1) as f64) as f32,
    (1.0_f64 / ((1_u64 << 7) - 1) as f64) as f32,
    (1.0_f64 / ((1_u64 << 8) - 1) as f64) as f32,
    (1.0_f64 / ((1_u64 << 9) - 1) as f64) as f32,
    (1.0_f64 / ((1_u64 << 10) - 1) as f64) as f32,
    (1.0_f64 / ((1_u64 << 11) - 1) as f64) as f32,
    (1.0_f64 / ((1_u64 << 12) - 1) as f64) as f32,
    (1.0_f64 / ((1_u64 << 13) - 1) as f64) as f32,
    (1.0_f64 / ((1_u64 << 14) - 1) as f64) as f32,
    (1.0_f64 / ((1_u64 << 15) - 1) as f64) as f32,
    (1.0_f64 / ((1_u64 << 16) - 1) as f64) as f32,
    (1.0_f64 / ((1_u64 << 17) - 1) as f64) as f32,
    (1.0_f64 / ((1_u64 << 18) - 1) as f64) as f32,
    (1.0_f64 / ((1_u64 << 19) - 1) as f64) as f32,
    (1.0_f64 / ((1_u64 << 20) - 1) as f64) as f32,
    (1.0_f64 / ((1_u64 << 21) - 1) as f64) as f32,
    (1.0_f64 / ((1_u64 << 22) - 1) as f64) as f32,
    (1.0_f64 / ((1_u64 << 23) - 1) as f64) as f32,
];

/// Fixed indices into the 8-entry Section Directory (`words 16..32`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(usize)]
pub enum SectionId {
    /// `[0]` Transform sub-track classes (R/T/S), static STEP flags, and O(1) rank checkpoints.
    TransformClassification = 0,
    /// `[1]` Transform constant pool (2-bit rotation tags + R/T/S constant floats).
    TransformConstants = 1,
    /// `[2]` Transform clip-level ranges (8 `f32` XYZW per anim R; 6 `f32` per anim T/3D-S; 2 `f32` per anim uniform S).
    TransformClipRanges = 2,
    /// `[3]` Transform segment directory (`segment_count × 8` words).
    TransformSegmentDir = 3,
    /// `[4]` Transform segment payload pool (format bytes, segment ranges, 8-track prefixes, animated bitstream).
    TransformSegmentPayload = 4,
    /// `[5]` Optional high-precision Root Motion section with cycle SE(3) transform.
    RootMotion = 5,
    /// `[6]` Optional self-contained Scalar / Morph / IK curves section.
    ScalarCurves = 6,
    /// `[7]` Optional TLV metadata/extension section (`BNDS`, `BFSL`, `LODG`, `MIRR`, `NAME`).
    Metadata = 7,
}

/// Bitmask constants for Header Word 3 (`required_features`).
/// Unknown non-zero bits MUST cause [`crate::error::ClipError::UnsupportedFeature`].
pub mod required_features {
    /// Bit 0: Clip loops via wrap-around from logical frame `N - 1` back to `0`.
    pub const LOOP_WRAP: u32 = 1 << 0;
    /// Bit 1: Clip has at least one animated scale sub-track.
    pub const HAS_ANIMATED_SCALE: u32 = 1 << 1;
    /// Bit 2: Scale tracks store 1 uniform component instead of 3 XYZ components.
    pub const UNIFORM_SCALE: u32 = 1 << 2;
    /// Bit 3: Section `[5]` Root Motion is present.
    pub const HAS_ROOT_MOTION: u32 = 1 << 3;
    /// Bit 4: Section `[6]` Scalar Curves is present.
    pub const HAS_SCALAR_CURVES: u32 = 1 << 4;
    /// Bit 5: One or more segments contain sparse `resident_mask` (stripped frames).
    pub const HAS_STRIPPED_FRAMES: u32 = 1 << 5;
    /// Mask of all feature bits recognized by `pclip` v0.1.
    pub const ALL_KNOWN_V01: u32 = LOOP_WRAP
        | HAS_ANIMATED_SCALE
        | UNIFORM_SCALE
        | HAS_ROOT_MOTION
        | HAS_SCALAR_CURVES
        | HAS_STRIPPED_FRAMES;
}

/// Bitmask constants for Header Word 4 (`optional_flags`).
pub mod optional_flags {
    /// Bit 0: Every constant and animated scale stored in the clip is exact `(1, 1, 1)`
    /// (still check `DefaultPoseSource` rest scales before skipping scale work!).
    pub const ALL_STORED_SCALES_UNIT: u32 = 1 << 0;
    /// Bit 1: Section `[7]` optional metadata TLV records are present.
    pub const HAS_METADATA: u32 = 1 << 1;
    /// Bit 2: Clip transforms have uniform scale only (no non-uniform shear).
    pub const UNIFORM_SCALE_ONLY: u32 = 1 << 2;
    /// Bit 3: One or more scale samples have negative determinant (`sx * sy * sz < 0`).
    pub const HAS_NEGATIVE_SCALE: u32 = 1 << 3;
    /// Bit 4: Clip was authored/certified with `ScaleInheritance::IgnoreParentScale`.
    pub const SCALE_COMPENSATE_NO_SHEAR: u32 = 1 << 4;
    /// Mask of all optional flags recognized by `pclip` v0.1.
    pub const ALL_KNOWN_V01: u32 = ALL_STORED_SCALES_UNIT
        | HAS_METADATA
        | UNIFORM_SCALE_ONLY
        | HAS_NEGATIVE_SCALE
        | SCALE_COMPENSATE_NO_SHEAR;
}

/// Source of values for `SubTrackClass::Default` sub-tracks (Header Word 10 byte 1).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum DefaultPoseSource {
    /// Neutral identity transform `(0,0,0) / (0,0,0,1) / (1,1,1)`.
    Identity = 0,
    /// Target skeleton bind/rest pose (validated against `skeleton_hash`).
    SkeletonBindPose = 1,
    /// Additive neutral delta `(0,0,0) / (0,0,0,1) / (1,1,1)`.
    AdditiveIdentity = 2,
}

impl DefaultPoseSource {
    /// Decode from wire discriminant byte.
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Identity),
            1 => Some(Self::SkeletonBindPose),
            2 => Some(Self::AdditiveIdentity),
            _ => None,
        }
    }
}

/// Additive composition convention encoded in Header Word 10 byte 2.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum AdditiveMode {
    /// Ordinary absolute local-space pose clip.
    None = 0,
    /// Local-space additive delta (`q_out = q_base * dq`, `s_out = s_base * lerp(1, ds, a)`).
    LocalRightMul = 1,
    /// Mesh/object-space additive rotation delta applied after local FK composition.
    MeshSpace = 2,
}

impl AdditiveMode {
    /// Decode from wire discriminant byte.
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::None),
            1 => Some(Self::LocalRightMul),
            2 => Some(Self::MeshSpace),
            _ => None,
        }
    }
}

/// Per-sub-track storage classification (2 bits in Section `[0]`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum SubTrackClass {
    /// Omitted from clip; resolved from [`DefaultPoseSource`].
    Default = 0,
    /// Single value stored in Section `[1]` constant pool.
    Constant = 1,
    /// Per-segment animated data stored in Section `[4]`.
    Animated = 2,
}

impl SubTrackClass {
    /// Decode from 2-bit wire code (`3` is reserved/invalid).
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Default),
            1 => Some(Self::Constant),
            2 => Some(Self::Animated),
            _ => None,
        }
    }
}

/// Interpolation mode for Section `[6]` scalar curves.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum ScalarInterpMode {
    /// Linear interpolation across all intervals.
    Linear = 0,
    /// Constant/STEP hold across all intervals (value of frame `i0`).
    Step = 1,
    /// Per-interval mode encoded in each segment's per-track `u32` `step_mask` (`1 = Step`).
    Mixed = 2,
}

impl ScalarInterpMode {
    /// Decode from 2-bit wire code (`3` is reserved/invalid).
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Linear),
            1 => Some(Self::Step),
            2 => Some(Self::Mixed),
            _ => None,
        }
    }
}

/// Dropped quaternion component index (2 bits: `0=W, 1=X, 2=Y, 3=Z`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum DroppedAxis {
    /// Dropped `W`, kept physical `(X, Y, Z)`.
    W = 0,
    /// Dropped `X`, kept physical `(Y, Z, W)`.
    X = 1,
    /// Dropped `Y`, kept physical `(X, Z, W)`.
    Y = 2,
    /// Dropped `Z`, kept physical `(X, Y, W)`.
    Z = 3,
}

impl DroppedAxis {
    /// Decode from 2-bit wire code.
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::W),
            1 => Some(Self::X),
            2 => Some(Self::Y),
            3 => Some(Self::Z),
            _ => None,
        }
    }

    /// Physical XYZW index (`0=X, 1=Y, 2=Z, 3=W`) of the dropped component.
    #[inline]
    pub const fn xyzw_index(self) -> usize {
        match self {
            Self::W => 3,
            Self::X => 0,
            Self::Y => 1,
            Self::Z => 2,
        }
    }

    /// Physical XYZW indices (`0=X, 1=Y, 2=Z, 3=W`) of the three kept components in canonical order.
    #[inline]
    pub const fn kept_xyzw_indices(self) -> [usize; 3] {
        match self {
            Self::W => [0, 1, 2],
            Self::X => [1, 2, 3],
            Self::Y => [0, 2, 3],
            Self::Z => [0, 1, 3],
        }
    }
}

/// Standard optional TLV tags in Section `[7]` (`Metadata`).
pub mod tlv_tag {
    /// Per-segment 16-byte object-space bounding spheres `(center: [f32; 3], radius: f32)`.
    pub const BNDS: u32 = u32::from_le_bytes(*b"BNDS");
    /// BFS depth-bucketed GPU FK schedule (`max_depth`, `level_offsets`, `bfs_joint_order`).
    pub const BFSL: u32 = u32::from_le_bytes(*b"BFSL");
    /// Bone-group LOD / cosmetic-joint tier metadata.
    pub const LODG: u32 = u32::from_le_bytes(*b"LODG");
    /// Optional mirroring / retarget reference metadata.
    pub const MIRR: u32 = u32::from_le_bytes(*b"MIRR");
    /// Optional 64-bit joint / scalar track name hashes (`u64` LE per track).
    pub const NAME: u32 = u32::from_le_bytes(*b"NAME");
}

/// Safety limits enforced by [`crate::wire::ClipView::parse_with_limits`] to prevent DoS / OOM bombs
/// on untrusted UGC or network clips.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ValidationLimits {
    /// Maximum allowed container byte length.
    pub max_bytes: usize,
    /// Maximum allowed joint count (`<= MAX_JOINTS`).
    pub max_joints: u16,
    /// Maximum allowed scalar curve count (`<= MAX_SCALAR_TRACKS`).
    pub max_scalars: u16,
    /// Maximum allowed logical frames.
    pub max_frames: u32,
    /// Maximum allowed segment count.
    pub max_segments: u32,
    /// Whether to verify header CRC32C checksum (default `true`).
    pub verify_checksum: bool,
}

impl Default for ValidationLimits {
    fn default() -> Self {
        Self {
            max_bytes: 256 * 1024 * 1024, // 256 MiB
            max_joints: MAX_JOINTS as u16,
            max_scalars: MAX_SCALAR_TRACKS as u16,
            max_frames: 1_000_000,
            max_segments: 65_536,
            verify_checksum: true,
        }
    }
}

/// Parsed 64-byte common header of a validated `pclip` v0.1 container.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ClipHeader {
    /// Container major version (`0`).
    pub major: u16,
    /// Container minor version (`1`).
    pub minor: u16,
    /// Exact container length in LE `u32` words (`% 4 == 0`).
    pub total_words: u32,
    /// Required feature bitmask (see [`required_features`]).
    pub required_features: u32,
    /// Optional informational flags (see [`optional_flags`]).
    pub optional_flags: u32,
    /// Number of skeletal joints (`<= MAX_JOINTS`).
    pub joint_count: u16,
    /// Number of scalar curves (`<= MAX_SCALAR_TRACKS`).
    pub scalar_track_count: u16,
    /// Number of logical uniform-grid frames.
    pub logical_frames: u32,
    /// Rational sample rate numerator (`> 0`).
    pub sample_rate_num: u32,
    /// Rational sample rate denominator (`> 0`).
    pub sample_rate_den: u32,
    /// Number of segments (`0` if empty, else `ceil(logical_frames / segment_capacity)`).
    pub segment_count: u32,
    /// Log2 segment capacity (`4` => 16, `5` => 32).
    pub segment_shift: u8,
    /// Source of values for `Default` sub-tracks.
    pub default_pose_source: DefaultPoseSource,
    /// Additive pose convention.
    pub additive_mode: AdditiveMode,
    /// Canonical 64-bit skeleton digest (`0` if unbound).
    pub skeleton_hash: u64,
    /// Number of animated rotation sub-tracks.
    pub anim_rot_count: u16,
    /// Number of animated translation sub-tracks.
    pub anim_trans_count: u16,
    /// Number of animated scale sub-tracks.
    pub anim_scale_count: u16,
    /// Number of constant rotation sub-tracks.
    pub const_rot_count: u16,
    /// Header CRC32C checksum.
    pub content_hash: u32,
}

impl ClipHeader {
    /// Maximum logical frames per segment (`16` or `32`).
    #[inline]
    pub const fn segment_capacity(&self) -> u32 {
        1_u32 << self.segment_shift
    }

    /// Whether the clip uses wrap-around looping.
    #[inline]
    pub const fn is_loop_wrap(&self) -> bool {
        (self.required_features & required_features::LOOP_WRAP) != 0
    }

    /// Whether scale tracks store 1 uniform component instead of 3 XYZ components.
    #[inline]
    pub const fn is_uniform_scale(&self) -> bool {
        (self.required_features & required_features::UNIFORM_SCALE) != 0
    }

    /// Number of scalar components per scale track (`1` for uniform, `3` for 3D).
    #[inline]
    pub const fn scale_components(&self) -> usize {
        if self.is_uniform_scale() { 1 } else { 3 }
    }

    /// Whether any animated scale sub-track exists.
    #[inline]
    pub const fn has_animated_scale(&self) -> bool {
        (self.required_features & required_features::HAS_ANIMATED_SCALE) != 0
    }

    /// Whether a root motion section is present.
    #[inline]
    pub const fn has_root_motion(&self) -> bool {
        (self.required_features & required_features::HAS_ROOT_MOTION) != 0
    }

    /// Whether a scalar curves section is present.
    #[inline]
    pub const fn has_scalar_curves(&self) -> bool {
        (self.required_features & required_features::HAS_SCALAR_CURVES) != 0
    }

    /// Whether any segment contains stripped frames.
    #[inline]
    pub const fn has_stripped_frames(&self) -> bool {
        (self.required_features & required_features::HAS_STRIPPED_FRAMES) != 0
    }

    /// Sample rate in `f64` Hz.
    #[inline]
    pub fn sample_rate_f64(&self) -> f64 {
        f64::from(self.sample_rate_num) / f64::from(self.sample_rate_den)
    }
}

/// Section directory entry `(offset_words, len_words)`.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct SectionEntry {
    /// Absolute offset in LE `u32` words from container start (`0` if absent).
    pub offset_words: u32,
    /// Section length in LE `u32` words (`0` if absent).
    pub len_words: u32,
}

impl SectionEntry {
    /// Whether the section is absent (`(0, 0)`).
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.offset_words == 0 && self.len_words == 0
    }
}

/// Parsed 32-byte transform segment descriptor (Section `[3]`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct SegmentDesc {
    /// Number of logical frames covered by this segment (`1..=segment_capacity`).
    pub frame_count: u8,
    /// Segment-local flags (`0` in v0.1).
    pub seg_flags: u8,
    /// LSB-first bitmask of resident frames stored in `animated_words`.
    pub resident_mask: u32,
    /// Total animated bits per stored frame across all R/T/S animated sub-tracks.
    pub bits_per_frame: u32,
    /// Absolute word offset of per-track format bytes.
    pub format_words_offset: u32,
    /// Absolute word offset of segment ranges (`0` for single-segment clips).
    pub range_words_offset: u32,
    /// Absolute word offset of per-channel-group 8-track prefix bit offsets.
    pub prefix_words_offset: u32,
    /// Absolute word offset of frame-major animated bitstream.
    pub animated_words_offset: u32,
    /// Exact logical animated bit count (`popcount(resident_mask) * bits_per_frame`).
    pub animated_logical_bits: u32,
}

/// Compute the exact bit count consumed per stored frame by a format byte.
///
/// Returns `None` if the format byte or component count is invalid for the given channel kind
/// (rotations require `components == 3`, non-rotations require `components == 1` or `3`,
/// `WIDTH_SEG_CONST` requires `multi_segment == true`, and `WIDTH_QUAT_F32` requires
/// `is_rotation == true` with `dropped == 0`).
#[inline]
pub const fn format_byte_bits(
    format_byte: u8,
    is_rotation: bool,
    components: u32,
    multi_segment: bool,
) -> Option<u32> {
    if (format_byte & 0x80) != 0 {
        return None;
    }
    if is_rotation {
        if components != 3 {
            return None;
        }
    } else if components != 1 && components != 3 {
        return None;
    }
    let width = format_byte & 0x1F;
    let dropped = (format_byte >> 5) & 3;
    if !is_rotation && dropped != 0 {
        return None;
    }
    match width {
        WIDTH_SEG_CONST => {
            if !multi_segment {
                return None;
            }
            Some(0)
        }
        1..=WIDTH_MAX_QUANT => components.checked_mul(width as u32),
        WIDTH_QUAT_F32 => {
            if !is_rotation || dropped != 0 {
                return None;
            }
            Some(128)
        }
        WIDTH_RAW => components.checked_mul(32),
        _ => None,
    }
}

/// Encode a valid format byte from `(width_code, dropped_axis_code)`.
#[inline]
pub const fn encode_format_byte(width_code: u8, dropped_code: u8) -> u8 {
    (width_code & 0x1F) | ((dropped_code & 3) << 5)
}

/// Read an arbitrary-alignment little-endian `u32` at `word_index`.
#[inline]
pub fn read_u32_le(bytes: &[u8], word_index: usize) -> Option<u32> {
    let start = word_index.checked_mul(4)?;
    let end = start.checked_add(4)?;
    let slice = bytes.get(start..end)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Read an arbitrary-alignment little-endian `f32` at `word_index`.
#[inline]
pub fn read_f32_le(bytes: &[u8], word_index: usize) -> Option<f32> {
    Some(f32::from_bits(read_u32_le(bytes, word_index)?))
}

/// Read a single byte at `byte_index`.
#[inline]
pub fn read_u8(bytes: &[u8], byte_index: usize) -> Option<u8> {
    bytes.get(byte_index).copied()
}

/// Read an arbitrary-alignment little-endian `u16` at `byte_index`.
#[inline]
pub fn read_u16_le(bytes: &[u8], byte_index: usize) -> Option<u16> {
    let end = byte_index.checked_add(2)?;
    let slice = bytes.get(byte_index..end)?;
    Some(u16::from_le_bytes([slice[0], slice[1]]))
}

/// Extract `width` (`1..=32`) LSB-first bits from a `u32` word stream starting at `base_word`.
///
/// Identical to the WebGPU WGSL dual-`u32` extraction kernel (no `u64`, zero guard bytes beyond
/// `u32` word padding, works on 1-byte-aligned `&[u8]` with `#![forbid(unsafe_code)]`).
#[inline]
pub fn read_lsb_bits(
    bytes: &[u8],
    base_word: u32,
    logical_bits: u32,
    bit_offset: u32,
    width: u32,
) -> Option<u32> {
    if width == 0 || width > 32 {
        return None;
    }
    if bit_offset.checked_add(width)? > logical_bits {
        return None;
    }
    let index = base_word.checked_add(bit_offset >> 5)? as usize;
    let shift = bit_offset & 31;
    let mut value = read_u32_le(bytes, index)? >> shift;
    if shift + width > 32 {
        let high = read_u32_le(bytes, index.checked_add(1)?)?;
        value |= high << (32 - shift);
    }
    if width == 32 {
        Some(value)
    } else {
        Some(value & ((1_u32 << width) - 1))
    }
}

/// Full resident mask for `frame_count` in `1..=32` (`(1u64 << frame_count) - 1`).
#[inline]
pub const fn full_resident_mask(frame_count: u8) -> u32 {
    if frame_count == 0 {
        0
    } else if frame_count >= 32 {
        u32::MAX
    } else {
        (1_u32 << frame_count) - 1
    }
}

/// Castagnoli CRC32C polynomial (`0x82F6_3B78`) nibble lookup table.
const CRC32C_NIBBLE: [u32; 16] = {
    let mut table = [0_u32; 16];
    let mut i = 0;
    while i < 16 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 4 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0x82F6_3B78
            } else {
                crc >> 1
            };
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// Feed one byte into a running CRC32C state.
#[inline]
const fn crc32c_byte(mut crc: u32, byte: u8) -> u32 {
    crc ^= byte as u32;
    crc = (crc >> 4) ^ CRC32C_NIBBLE[(crc & 0x0F) as usize];
    crc = (crc >> 4) ^ CRC32C_NIBBLE[(crc & 0x0F) as usize];
    crc
}

/// Compute the normative `pclip` v0.1 CRC32C over all container bytes, treating word 15
/// (`bytes[60..64]`, the `content_hash` field itself) as zero.
pub fn compute_content_hash(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for (idx, &b) in bytes.iter().enumerate() {
        let byte = if (60..64).contains(&idx) { 0 } else { b };
        crc = crc32c_byte(crc, byte);
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_byte_bits_rejects_invalid_component_counts_and_overflow() {
        assert_eq!(format_byte_bits(WIDTH_RAW, false, u32::MAX, true), None);
        assert_eq!(format_byte_bits(WIDTH_RAW, true, 1, true), None);
        assert_eq!(format_byte_bits(WIDTH_RAW, true, 4, true), None);
        assert_eq!(format_byte_bits(WIDTH_RAW, false, 2, true), None);
        assert_eq!(format_byte_bits(WIDTH_RAW, false, 1, true), Some(32));
        assert_eq!(format_byte_bits(WIDTH_RAW, false, 3, true), Some(96));
        assert_eq!(format_byte_bits(WIDTH_RAW, true, 3, true), Some(96));
        assert_eq!(format_byte_bits(WIDTH_QUAT_F32, true, 3, false), Some(128));
        assert_eq!(
            format_byte_bits(WIDTH_QUAT_F32 | (1 << 5), true, 3, false),
            None
        );
        assert_eq!(format_byte_bits(WIDTH_SEG_CONST, true, 3, false), None);
        assert_eq!(format_byte_bits(WIDTH_SEG_CONST, true, 3, true), Some(0));
    }
}
