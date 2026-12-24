//! Core public data types, `AoSoA<8>` storage blocks, time coordinates, and output sinks.

#[cfg(feature = "alloc")]
use alloc::boxed::Box;
use glam::{Quat, Vec3};

use crate::format::INV_65536;

/// Local-space TRS transform with deterministic 48-byte, 16-byte-aligned layout
/// (ABI-compatible with downstream pose solvers such as `afterpose::Transform`).
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
#[repr(C, align(16))]
pub struct Transform {
    /// Local translation in parent axes (meters recommended).
    pub translation: Vec3,
    /// Explicit zero padding lane.
    pub _pad0: f32,
    /// Unit local rotation quaternion mapping child directions into parent frame.
    pub rotation: Quat,
    /// Local scale factors applied before rotation.
    pub scale: Vec3,
    /// Explicit zero padding lane.
    pub _pad1: f32,
}

const _: () = {
    assert!(core::mem::size_of::<Transform>() == 48);
    assert!(core::mem::align_of::<Transform>() == 16);
    assert!(core::mem::offset_of!(Transform, translation) == 0);
    assert!(core::mem::offset_of!(Transform, _pad0) == 12);
    assert!(core::mem::offset_of!(Transform, rotation) == 16);
    assert!(core::mem::offset_of!(Transform, scale) == 32);
    assert!(core::mem::offset_of!(Transform, _pad1) == 44);
};

impl Transform {
    /// Neutral identity transform.
    pub const IDENTITY: Self = Self {
        translation: Vec3::ZERO,
        _pad0: 0.0,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        _pad1: 0.0,
    };

    /// Construct a transform with zeroed padding lanes.
    #[inline]
    pub const fn new(translation: Vec3, rotation: Quat, scale: Vec3) -> Self {
        Self {
            translation,
            _pad0: 0.0,
            rotation,
            scale,
            _pad1: 0.0,
        }
    }

    /// Returns `true` if all TRS components are finite.
    #[inline]
    pub fn is_finite(self) -> bool {
        self.translation.is_finite() && self.rotation.is_finite() && self.scale.is_finite()
    }
}

impl Default for Transform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// Parent-frame analytic joint velocity matching `afterpose::JointVelocity`.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct JointVelocity {
    /// Linear velocity of local translation (units/s).
    pub linear: Vec3,
    /// Parent-frame spatial angular velocity `omega` in rad/s (`q_dot = 0.5 * (0, omega) * q`).
    pub angular: Vec3,
}

impl JointVelocity {
    /// Zero linear and angular velocity.
    pub const ZERO: Self = Self {
        linear: Vec3::ZERO,
        angular: Vec3::ZERO,
    };
}

/// Exact clip playback position decoupled from float time-multiplication rounding bugs.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SampleTime {
    /// Zero-based logical frame index.
    pub frame: u32,
    /// Sub-frame fraction in `0..65536`, representing `alpha = fraction * 2^-16` exactly in `f32`.
    pub fraction: u16,
}

impl SampleTime {
    /// Zero time `(frame = 0, fraction = 0)`.
    pub const ZERO: Self = Self {
        frame: 0,
        fraction: 0,
    };

    /// Construct an exact `SampleTime`.
    #[inline]
    pub const fn new(frame: u32, fraction: u16) -> Self {
        Self { frame, fraction }
    }

    /// Exact `f32` interpolation factor in `[0.0, 1.0)`.
    #[inline]
    pub fn alpha_f32(self) -> f32 {
        (self.fraction as f32) * INV_65536
    }
}

/// Signed cycle-aware root motion time coordinate supporting multi-cycle forward/backward deltas.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RootTime {
    /// Signed loop cycle count (`0` for the primary cycle).
    pub cycle: i32,
    /// Position within the cycle.
    pub time: SampleTime,
}

impl RootTime {
    /// Origin time `(cycle = 0, frame = 0, fraction = 0)`.
    pub const ZERO: Self = Self {
        cycle: 0,
        time: SampleTime::ZERO,
    };

    /// Construct a [`RootTime`].
    #[inline]
    pub const fn new(cycle: i32, time: SampleTime) -> Self {
        Self { cycle, time }
    }
}

/// Rigid SE(3) root-motion displacement expressed in the starting pose's local frame
/// (`delta = X(t0)^-1 * X(t1)`).
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RootMotionDelta {
    /// Displacement in the starting root's local axes.
    pub translation: Vec3,
    /// Right-multiplied unit rotation delta (`Q' = Q * delta.rotation`).
    pub rotation: Quat,
}

impl RootMotionDelta {
    /// Zero displacement and identity rotation.
    pub const IDENTITY: Self = Self {
        translation: Vec3::ZERO,
        rotation: Quat::IDENTITY,
    };
}

impl Default for RootMotionDelta {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// 16-byte object-space bounding sphere stored per segment in optional TLV `BNDS`.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
#[repr(C, align(16))]
pub struct BoundingSphere {
    /// Center in character/object space.
    pub center: Vec3,
    /// Non-negative bounding radius.
    pub radius: f32,
}

const _: () = {
    assert!(core::mem::size_of::<BoundingSphere>() == 16);
    assert!(core::mem::align_of::<BoundingSphere>() == 16);
};

/// 32-byte unit dual quaternion for rigid dual-quaternion skinning (DQS).
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
#[repr(C, align(16))]
pub struct DualQuat {
    /// Real part (unit rotation quaternion).
    pub real: Quat,
    /// Dual part (`0.5 * (t, 0) * real`).
    pub dual: Quat,
}

const _: () = {
    assert!(core::mem::size_of::<DualQuat>() == 32);
    assert!(core::mem::align_of::<DualQuat>() == 16);
};

impl DualQuat {
    /// Identity rigid transform dual quaternion.
    pub const IDENTITY: Self = Self {
        real: Quat::IDENTITY,
        dual: Quat::from_xyzw(0.0, 0.0, 0.0, 0.0),
    };
}

impl Default for DualQuat {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// 32-byte-aligned 8-joint `AoSoA<8>` translation + rotation block (224 bytes = 7 × 32 B).
///
/// One contiguous memory stream per pose for the ~98.6% scale-free skeletal clips, matching
/// 1× AVX2 (8-wide) and 2× SSE2/NEON/Wasm128 (4-wide naturally unrolled).
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
#[repr(C, align(32))]
pub struct TrBlock8 {
    /// Translation X across 8 joints.
    pub tx: [f32; 8],
    /// Translation Y across 8 joints.
    pub ty: [f32; 8],
    /// Translation Z across 8 joints.
    pub tz: [f32; 8],
    /// Rotation X across 8 joints.
    pub rx: [f32; 8],
    /// Rotation Y across 8 joints.
    pub ry: [f32; 8],
    /// Rotation Z across 8 joints.
    pub rz: [f32; 8],
    /// Rotation W across 8 joints.
    pub rw: [f32; 8],
}

const _: () = {
    assert!(core::mem::size_of::<TrBlock8>() == 224);
    assert!(core::mem::align_of::<TrBlock8>() == 32);
};

impl TrBlock8 {
    /// Neutral identity block (`t = 0`, `q = (0, 0, 0, 1)`).
    pub const IDENTITY: Self = Self {
        tx: [0.0; 8],
        ty: [0.0; 8],
        tz: [0.0; 8],
        rx: [0.0; 8],
        ry: [0.0; 8],
        rz: [0.0; 8],
        rw: [1.0; 8],
    };

    /// Zero accumulator block (`t = 0`, `q = (0, 0, 0, 0)`).
    pub const ZERO: Self = Self {
        tx: [0.0; 8],
        ty: [0.0; 8],
        tz: [0.0; 8],
        rx: [0.0; 8],
        ry: [0.0; 8],
        rz: [0.0; 8],
        rw: [0.0; 8],
    };
}

impl Default for TrBlock8 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// 32-byte-aligned 8-joint `AoSoA<8>` scale block (96 bytes = 3 × 32 B).
///
/// Allocated/touched only when non-unit scale is present.
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
#[repr(C, align(32))]
pub struct ScaleBlock8 {
    /// Scale X across 8 joints.
    pub sx: [f32; 8],
    /// Scale Y across 8 joints.
    pub sy: [f32; 8],
    /// Scale Z across 8 joints.
    pub sz: [f32; 8],
}

const _: () = {
    assert!(core::mem::size_of::<ScaleBlock8>() == 96);
    assert!(core::mem::align_of::<ScaleBlock8>() == 32);
};

impl ScaleBlock8 {
    /// Neutral unit-scale block (`s = (1, 1, 1)`).
    pub const IDENTITY: Self = Self {
        sx: [1.0; 8],
        sy: [1.0; 8],
        sz: [1.0; 8],
    };

    /// Zero accumulator block (`s = (0, 0, 0)`).
    pub const ZERO: Self = Self {
        sx: [0.0; 8],
        sy: [0.0; 8],
        sz: [0.0; 8],
    };
}

impl Default for ScaleBlock8 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// Number of 8-joint blocks required for `joint_count` joints (`ceil(joint_count / 8)`).
#[inline]
pub const fn blocks_for_joints(joint_count: usize) -> usize {
    joint_count.div_ceil(8)
}

/// Policy for joints present in a target skeleton but absent from a mapped clip.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub enum MissingJointPolicy {
    /// Fill unmapped joints from skeleton rest pose with full coverage weight `1.0`.
    #[default]
    FillRest,
    /// Mark unmapped joints with coverage weight `0.0` so partial overlays never dilute base layers.
    ZeroWeightMask,
    /// Fill unmapped joints with additive identity delta `(0, id, 1)` and coverage weight `0.0`.
    IdentityAdditive,
    /// Leave unmapped joints untouched in the destination pose buffer.
    Preserve,
}

/// Parent-to-child scale inheritance rule for fast-path FK.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub enum ScaleInheritance {
    /// Standard full `Affine3A` composition (`model[child] = model[parent] * local[child]`),
    /// preserving non-uniform scale shear (matches `afterpose::Pose` and glTF).
    #[default]
    FullAffine,
    /// Compensates parent non-uniform scale (Maya `segmentScaleCompensate` / Kinemation style)
    /// so rotated children do not inherit parent shear.
    IgnoreParentScale,
}

/// Translation blending policy for multi-layer root motion deltas.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum RootTranslationBlend {
    /// Standard weighted vector average.
    Linear,
    /// Blend travel direction and scalar speed separately (ozz `MotionBlendingJob` style),
    /// falling back deterministically to [`Self::Linear`] when the weighted direction sum satisfies
    /// `dir_len <= cancel_eps * total`, where `total` is the sum of weights.
    DirectionAndLength {
        /// Cancellation fallback threshold in `[0.0, 1.0)` (recommended `1.0e-4`).
        cancel_eps: f32,
    },
}

impl Default for RootTranslationBlend {
    fn default() -> Self {
        Self::DirectionAndLength { cancel_eps: 1.0e-4 }
    }
}

/// Compile-time monomorphized per-joint output sink (ACL `OutputWriter` pattern).
///
/// Enables direct AoS, ECS component, or single-bone output without intermediate buffers.
pub trait PoseWriter {
    /// Optional exact joint count validated before sampling begins.
    #[inline]
    fn expected_len(&self) -> Option<usize> {
        None
    }

    /// Write rotation for target joint index `joint`.
    fn write_rotation(&mut self, joint: usize, rotation: Quat);
    /// Write translation for target joint index `joint`.
    fn write_translation(&mut self, joint: usize, translation: Vec3);
    /// Write scale for target joint index `joint`.
    fn write_scale(&mut self, joint: usize, scale: Vec3);

    /// Write full transform for target joint index `joint`.
    #[inline]
    fn write_transform(&mut self, joint: usize, transform: Transform) {
        self.write_translation(joint, transform.translation);
        self.write_rotation(joint, transform.rotation);
        self.write_scale(joint, transform.scale);
    }

    /// Fallible transform write used by sampling entry points to propagate
    /// bounds or storage errors (such as missing scale storage on [`LocalPoseMut`]).
    #[inline]
    fn try_write_transform(
        &mut self,
        joint: usize,
        transform: Transform,
    ) -> Result<(), crate::SampleError> {
        self.write_transform(joint, transform);
        Ok(())
    }
}

impl PoseWriter for [Transform] {
    #[inline]
    fn expected_len(&self) -> Option<usize> {
        Some(self.len())
    }

    #[inline]
    fn write_rotation(&mut self, joint: usize, rotation: Quat) {
        if let Some(slot) = self.get_mut(joint) {
            slot.rotation = rotation;
        }
    }

    #[inline]
    fn write_translation(&mut self, joint: usize, translation: Vec3) {
        if let Some(slot) = self.get_mut(joint) {
            slot.translation = translation;
        }
    }

    #[inline]
    fn write_scale(&mut self, joint: usize, scale: Vec3) {
        if let Some(slot) = self.get_mut(joint) {
            slot.scale = scale;
        }
    }

    #[inline]
    fn write_transform(&mut self, joint: usize, transform: Transform) {
        if let Some(slot) = self.get_mut(joint) {
            *slot = transform;
        }
    }

    #[inline]
    fn try_write_transform(
        &mut self,
        joint: usize,
        transform: Transform,
    ) -> Result<(), crate::SampleError> {
        let len = self.len();
        let Some(slot) = self.get_mut(joint) else {
            return Err(crate::SampleError::LengthMismatch {
                expected: joint + 1,
                actual: len,
            });
        };
        *slot = transform;
        Ok(())
    }
}

/// Output sink for per-joint analytic velocities produced by `sample_with_velocity`.
pub trait VelocityWriter {
    /// Optional exact slice length checked before writing velocities.
    #[inline]
    fn expected_len(&self) -> Option<usize> {
        None
    }

    /// Write parent-frame linear and spatial angular velocity for `joint`.
    fn write_velocity(&mut self, joint: usize, velocity: JointVelocity);
}

impl VelocityWriter for [JointVelocity] {
    #[inline]
    fn expected_len(&self) -> Option<usize> {
        Some(self.len())
    }

    #[inline]
    fn write_velocity(&mut self, joint: usize, velocity: JointVelocity) {
        if let Some(slot) = self.get_mut(joint) {
            *slot = velocity;
        }
    }
}

/// Borrowed read-only `AoSoA<8>` local pose view (`#![no_std]` and `no_alloc` compatible).
#[derive(Copy, Clone, Debug)]
pub struct LocalPoseRef<'a> {
    pub(crate) joint_count: usize,
    pub(crate) tr: &'a [TrBlock8],
    pub(crate) scale: Option<&'a [ScaleBlock8]>,
    pub(crate) all_scales_unit: bool,
}

#[derive(Debug)]
pub(crate) enum ScaleFlag<'a> {
    Owned(bool),
    Borrowed(&'a mut bool),
}

impl ScaleFlag<'_> {
    #[inline]
    pub(crate) fn get(&self) -> bool {
        match self {
            Self::Owned(v) => *v,
            Self::Borrowed(v) => **v,
        }
    }

    #[inline]
    pub(crate) fn set(&mut self, value: bool) {
        match self {
            Self::Owned(v) => *v = value,
            Self::Borrowed(v) => **v = value,
        }
    }
}

/// Borrowed mutable `AoSoA<8>` local pose view (`#![no_std]` and `no_alloc` compatible).
#[derive(Debug)]
pub struct LocalPoseMut<'a> {
    pub(crate) joint_count: usize,
    pub(crate) tr: &'a mut [TrBlock8],
    pub(crate) scale: Option<&'a mut [ScaleBlock8]>,
    pub(crate) all_scales_unit: ScaleFlag<'a>,
}

/// Owned `AoSoA<8>` local pose buffer (`alloc` feature).
#[cfg(feature = "alloc")]
#[derive(Clone, Debug, PartialEq)]
pub struct LocalPose {
    pub(crate) joint_count: usize,
    pub(crate) tr: Box<[TrBlock8]>,
    pub(crate) scale: Option<Box<[ScaleBlock8]>>,
    pub(crate) all_scales_unit: bool,
}

/// Borrowed read-only `AoSoA<8>` additive delta pose view (neutral = `(0, id, 1)`).
#[derive(Copy, Clone, Debug)]
pub struct AdditivePoseRef<'a> {
    pub(crate) pose: LocalPoseRef<'a>,
}

/// Owned `AoSoA<8>` additive delta pose buffer (`alloc` feature).
#[cfg(feature = "alloc")]
#[derive(Clone, Debug, PartialEq)]
pub struct AdditivePose {
    pub(crate) pose: LocalPose,
}

/// Scalar tracking state for a pose blend accumulator.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct AccumulatorMeta {
    /// Accumulated global weight across active normal layers.
    pub global_weight: f32,
    /// Number of active normal layers accumulated so far.
    pub num_passes: u32,
    /// Whether any accumulated layer had per-joint or coverage masking.
    pub has_partial_pass: bool,
    /// Whether any accumulated layer carried non-unit scale.
    pub has_non_unit_scale: bool,
}

/// Borrowed mutable unnormalized pose blend accumulator (`no_alloc` compatible).
///
/// Kept strictly separate from [`LocalPoseMut`] so unnormalized sums (`Q = 0, S = 0, W = 0`)
/// never violate [`LocalPoseRef`]'s neutral-identity padding invariants.
#[derive(Debug)]
pub struct PoseAccumulatorMut<'a> {
    pub(crate) joint_count: usize,
    pub(crate) tr: &'a mut [TrBlock8],
    pub(crate) scale: Option<&'a mut [ScaleBlock8]>,
    pub(crate) weights: &'a mut [[f32; 8]],
    pub(crate) meta: &'a mut AccumulatorMeta,
}

/// Owned unnormalized pose blend accumulator (`alloc` feature).
#[cfg(feature = "alloc")]
#[derive(Clone, Debug)]
pub struct PoseAccumulator {
    pub(crate) joint_count: usize,
    pub(crate) tr: Box<[TrBlock8]>,
    pub(crate) scale: Option<Box<[ScaleBlock8]>>,
    pub(crate) weights: Box<[[f32; 8]]>,
    pub(crate) meta: AccumulatorMeta,
}

/// Minimal read-only topological skeleton view (`#![no_std]` / `no_alloc` compatible).
///
/// Parents must satisfy topological parent-before-child ordering (`parents[i] < i` or [`crate::format::NO_PARENT`]).
#[derive(Copy, Clone, Debug)]
pub struct SkeletonView<'a> {
    /// Parent index per joint (`u16::MAX` for roots).
    pub parents: &'a [u16],
    /// Bind/rest pose in the same joint ordering.
    pub rest_pose: LocalPoseRef<'a>,
    /// Canonical 64-bit skeleton digest (`0` if unspecified).
    pub skeleton_hash: u64,
}

/// Borrowed zero-allocation clip-to-skeleton track binding view used by stateless samplers.
#[derive(Copy, Clone, Debug)]
pub enum ClipBindingRef<'a> {
    /// Fast 1:1 identity binding (`track i == target joint i`).
    Identity {
        /// Number of joints (`== clip.joint_count()`).
        joint_count: usize,
    },
    /// Pre-validated partial or reordered track mapping.
    Mapped {
        /// Target skeleton joint count.
        target_joint_count: usize,
        /// `track_to_joint[track]` = target skeleton DFS joint index (`len == clip.joint_count()`).
        track_to_joint: &'a [u16],
        /// Policy applied to target joints NOT present in `track_to_joint`.
        missing_policy: MissingJointPolicy,
        /// Optional precomputed per-joint coverage mask (`1.0` if mapped or `FillRest`, `0.0` otherwise).
        coverage_mask: Option<&'a [f32]>,
    },
}

impl<'a> LocalPoseRef<'a> {
    /// Construct a borrowed read-only `AoSoA<8>` pose view.
    ///
    /// Returns `None` if `tr.len() < blocks_for_joints(joint_count)` or if `scale` is `Some` and
    /// shorter than `blocks_for_joints(joint_count)`.
    #[inline]
    pub fn try_new(
        joint_count: usize,
        tr: &'a [TrBlock8],
        scale: Option<&'a [ScaleBlock8]>,
        all_scales_unit: bool,
    ) -> Option<Self> {
        let blocks = blocks_for_joints(joint_count);
        if tr.len() < blocks {
            return None;
        }
        if let Some(s) = scale {
            if s.len() < blocks {
                return None;
            }
        }
        Some(Self {
            joint_count,
            tr: &tr[..blocks],
            scale: scale.map(|s| &s[..blocks]),
            all_scales_unit: all_scales_unit || scale.is_none(),
        })
    }

    /// Number of valid logical joints.
    #[inline]
    pub const fn joint_count(&self) -> usize {
        self.joint_count
    }

    /// Number of 8-joint `AoSoA<8>` blocks (`ceil(joint_count / 8)`).
    #[inline]
    pub const fn block_count(&self) -> usize {
        self.tr.len()
    }

    /// Underlying `TrBlock8` slice.
    #[inline]
    pub const fn tr_blocks(&self) -> &'a [TrBlock8] {
        self.tr
    }

    /// Optional underlying `ScaleBlock8` slice.
    #[inline]
    pub const fn scale_blocks(&self) -> Option<&'a [ScaleBlock8]> {
        self.scale
    }

    /// Conservative flag: `true` only when every joint is guaranteed to have unit scale `(1, 1, 1)`.
    #[inline]
    pub const fn all_scales_unit(&self) -> bool {
        self.all_scales_unit
    }

    /// Read translation for joint `i` (`i < self.joint_count()`).
    #[inline]
    pub fn translation(&self, i: usize) -> Vec3 {
        let b = &self.tr[i >> 3];
        let l = i & 7;
        Vec3::new(b.tx[l], b.ty[l], b.tz[l])
    }

    /// Read rotation for joint `i` (`i < self.joint_count()`).
    #[inline]
    pub fn rotation(&self, i: usize) -> Quat {
        let b = &self.tr[i >> 3];
        let l = i & 7;
        Quat::from_xyzw(b.rx[l], b.ry[l], b.rz[l], b.rw[l])
    }

    /// Read scale for joint `i` (`i < self.joint_count()`).
    #[inline]
    pub fn scale(&self, i: usize) -> Vec3 {
        if self.all_scales_unit {
            return Vec3::ONE;
        }
        match self.scale {
            Some(blocks) => {
                let b = &blocks[i >> 3];
                let l = i & 7;
                Vec3::new(b.sx[l], b.sy[l], b.sz[l])
            }
            None => Vec3::ONE,
        }
    }

    /// Read full local [`Transform`] for joint `i` (`i < self.joint_count()`).
    #[inline]
    pub fn transform(&self, i: usize) -> Transform {
        Transform::new(self.translation(i), self.rotation(i), self.scale(i))
    }
}

impl<'a> LocalPoseMut<'a> {
    /// Construct a borrowed mutable `AoSoA<8>` pose view.
    #[inline]
    pub fn try_new(
        joint_count: usize,
        tr: &'a mut [TrBlock8],
        scale: Option<&'a mut [ScaleBlock8]>,
    ) -> Option<Self> {
        let blocks = blocks_for_joints(joint_count);
        if tr.len() < blocks {
            return None;
        }
        if let Some(ref s) = scale {
            if s.len() < blocks {
                return None;
            }
        }
        let all_unit = scale.is_none();
        Some(Self {
            joint_count,
            tr: &mut tr[..blocks],
            scale: scale.map(|s| &mut s[..blocks]),
            all_scales_unit: ScaleFlag::Owned(all_unit),
        })
    }

    /// Construct a borrowed mutable `AoSoA<8>` pose view that propagates `all_scales_unit`
    /// mutations directly back to the caller-owned flag (`no_alloc` safe).
    #[inline]
    pub fn try_new_tracked(
        joint_count: usize,
        tr: &'a mut [TrBlock8],
        scale: Option<&'a mut [ScaleBlock8]>,
        all_scales_unit: &'a mut bool,
    ) -> Option<Self> {
        let blocks = blocks_for_joints(joint_count);
        if tr.len() < blocks {
            return None;
        }
        if let Some(ref s) = scale {
            if s.len() < blocks {
                return None;
            }
        }
        if scale.is_none() {
            *all_scales_unit = true;
        }
        Some(Self {
            joint_count,
            tr: &mut tr[..blocks],
            scale: scale.map(|s| &mut s[..blocks]),
            all_scales_unit: ScaleFlag::Borrowed(all_scales_unit),
        })
    }

    /// Number of valid logical joints.
    #[inline]
    pub const fn joint_count(&self) -> usize {
        self.joint_count
    }

    /// Number of 8-joint `AoSoA<8>` blocks.
    #[inline]
    pub const fn block_count(&self) -> usize {
        self.tr.len()
    }

    /// Borrow as an immutable [`LocalPoseRef`].
    #[inline]
    pub fn as_ref(&self) -> LocalPoseRef<'_> {
        LocalPoseRef {
            joint_count: self.joint_count,
            tr: self.tr,
            scale: self.scale.as_deref(),
            all_scales_unit: self.all_scales_unit.get(),
        }
    }

    /// Mutable access to underlying `TrBlock8` slice.
    #[inline]
    pub fn tr_blocks_mut(&mut self) -> &mut [TrBlock8] {
        self.tr
    }

    /// Materialize implicit unit scales before allowing direct edits.
    #[inline]
    pub fn scale_blocks_mut(&mut self) -> Option<&mut [ScaleBlock8]> {
        let blocks = self.scale.as_deref_mut()?;
        if self.all_scales_unit.get() {
            blocks.fill(ScaleBlock8::IDENTITY);
            self.all_scales_unit.set(false);
        }
        Some(blocks)
    }

    // Only for full overwrites that explicitly maintain the scale flag.
    #[inline]
    pub(crate) fn scale_blocks_mut_raw(&mut self) -> Option<&mut [ScaleBlock8]> {
        self.scale.as_deref_mut()
    }

    /// Whether optional scale storage is present.
    #[inline]
    pub const fn has_scale_storage(&self) -> bool {
        self.scale.is_some()
    }

    /// Conservative flag: `true` only when all joints are guaranteed to hold exact unit scale.
    #[inline]
    pub fn all_scales_unit(&self) -> bool {
        self.all_scales_unit.get()
    }

    /// Update the conservative `all_scales_unit` flag.
    #[inline]
    pub fn set_all_scales_unit(&mut self, all_unit: bool) {
        // An untracked view loses its flag on drop. Its backing storage must stand alone.
        if all_unit && matches!(self.all_scales_unit, ScaleFlag::Owned(_)) {
            if let Some(blocks) = self.scale.as_deref_mut() {
                blocks.fill(ScaleBlock8::IDENTITY);
            }
        }
        self.all_scales_unit.set(all_unit || self.scale.is_none());
    }

    /// Write translation for joint `i`.
    #[inline]
    pub fn set_translation(&mut self, i: usize, t: Vec3) {
        let b = &mut self.tr[i >> 3];
        let l = i & 7;
        b.tx[l] = t.x;
        b.ty[l] = t.y;
        b.tz[l] = t.z;
    }

    /// Write rotation for joint `i`.
    #[inline]
    pub fn set_rotation(&mut self, i: usize, q: Quat) {
        let b = &mut self.tr[i >> 3];
        let l = i & 7;
        b.rx[l] = q.x;
        b.ry[l] = q.y;
        b.rz[l] = q.z;
        b.rw[l] = q.w;
    }

    /// Write scale for joint `i`. Returns `false` if non-unit scale is requested without scale storage.
    #[inline]
    pub fn set_scale(&mut self, i: usize, s: Vec3) -> bool {
        if s == Vec3::ONE && self.all_scales_unit.get() {
            return true;
        }
        if let Some(blocks) = self.scale_blocks_mut() {
            let b = &mut blocks[i >> 3];
            let l = i & 7;
            b.sx[l] = s.x;
            b.sy[l] = s.y;
            b.sz[l] = s.z;
            true
        } else {
            s == Vec3::ONE
        }
    }

    /// Write full local transform for joint `i`. Returns `false` if non-unit scale lacked storage.
    #[inline]
    pub fn set_transform(&mut self, i: usize, t: Transform) -> bool {
        if t.scale != Vec3::ONE && !self.has_scale_storage() {
            return false;
        }
        self.set_translation(i, t.translation);
        self.set_rotation(i, t.rotation);
        self.set_scale(i, t.scale)
    }

    /// Restore padding lanes `[joint_count .. block_count * 8)` to exact neutral identity.
    #[inline]
    pub fn restore_padding_lanes(&mut self) {
        let rem = self.joint_count & 7;
        if rem == 0 || self.tr.is_empty() {
            return;
        }
        let last = self.tr.len() - 1;
        let b = &mut self.tr[last];
        for l in rem..8 {
            b.tx[l] = 0.0;
            b.ty[l] = 0.0;
            b.tz[l] = 0.0;
            b.rx[l] = 0.0;
            b.ry[l] = 0.0;
            b.rz[l] = 0.0;
            b.rw[l] = 1.0;
        }
        if let Some(s_blocks) = self.scale.as_deref_mut() {
            let sb = &mut s_blocks[last];
            for l in rem..8 {
                sb.sx[l] = 1.0;
                sb.sy[l] = 1.0;
                sb.sz[l] = 1.0;
            }
        }
    }
}

impl<'a> PoseWriter for LocalPoseMut<'a> {
    #[inline]
    fn expected_len(&self) -> Option<usize> {
        Some(self.joint_count)
    }

    #[inline]
    fn write_rotation(&mut self, joint: usize, rotation: Quat) {
        if joint < self.joint_count {
            self.set_rotation(joint, rotation);
        }
    }

    #[inline]
    fn write_translation(&mut self, joint: usize, translation: Vec3) {
        if joint < self.joint_count {
            self.set_translation(joint, translation);
        }
    }

    #[inline]
    fn write_scale(&mut self, joint: usize, scale: Vec3) {
        if joint < self.joint_count {
            let _ = self.set_scale(joint, scale);
        }
    }

    #[inline]
    fn try_write_transform(
        &mut self,
        joint: usize,
        transform: Transform,
    ) -> Result<(), crate::SampleError> {
        if joint >= self.joint_count {
            return Err(crate::SampleError::LengthMismatch {
                expected: joint + 1,
                actual: self.joint_count,
            });
        }
        if !self.set_transform(joint, transform) {
            return Err(crate::SampleError::MissingScaleStorage);
        }
        Ok(())
    }
}

impl<'a> AdditivePoseRef<'a> {
    /// Wrap a read-only local pose view as an additive delta pose (neutral `(0, id, 1)`).
    #[inline]
    pub const fn from_local_ref(pose: LocalPoseRef<'a>) -> Self {
        Self { pose }
    }

    /// Underlying read-only pose view.
    #[inline]
    pub const fn as_local_ref(self) -> LocalPoseRef<'a> {
        self.pose
    }
}

#[cfg(feature = "alloc")]
impl LocalPose {
    /// Borrow as an immutable [`LocalPoseRef`].
    #[inline]
    pub fn as_ref(&self) -> LocalPoseRef<'_> {
        LocalPoseRef {
            joint_count: self.joint_count,
            tr: &self.tr,
            scale: self.scale.as_deref(),
            all_scales_unit: self.all_scales_unit,
        }
    }

    /// Borrow as a mutable [`LocalPoseMut`], propagating `all_scales_unit` updates back in place.
    #[inline]
    pub fn as_mut(&mut self) -> LocalPoseMut<'_> {
        LocalPoseMut {
            joint_count: self.joint_count,
            tr: &mut self.tr,
            scale: self.scale.as_deref_mut(),
            all_scales_unit: ScaleFlag::Borrowed(&mut self.all_scales_unit),
        }
    }
}

#[cfg(feature = "alloc")]
impl AdditivePose {
    /// Borrow as a read-only [`AdditivePoseRef`].
    #[inline]
    pub fn as_ref(&self) -> AdditivePoseRef<'_> {
        AdditivePoseRef {
            pose: self.pose.as_ref(),
        }
    }
}

impl<'a> PoseAccumulatorMut<'a> {
    /// Validate buffer sizes and clear all sums and metadata for a new blend.
    pub fn try_new_zeroed(
        joint_count: usize,
        tr: &'a mut [TrBlock8],
        scale: Option<&'a mut [ScaleBlock8]>,
        weights: &'a mut [[f32; 8]],
        meta: &'a mut AccumulatorMeta,
    ) -> Option<Self> {
        let mut acc = Self::try_new(joint_count, tr, scale, weights, meta)?;
        acc.reset();
        Some(acc)
    }

    /// Construct a borrowed pose accumulator over caller-owned buffers (`no_alloc` safe).
    #[inline]
    pub fn try_new(
        joint_count: usize,
        tr: &'a mut [TrBlock8],
        scale: Option<&'a mut [ScaleBlock8]>,
        weights: &'a mut [[f32; 8]],
        meta: &'a mut AccumulatorMeta,
    ) -> Option<Self> {
        let blocks = blocks_for_joints(joint_count);
        if tr.len() < blocks || weights.len() < blocks {
            return None;
        }
        if let Some(ref s) = scale {
            if s.len() < blocks {
                return None;
            }
        }
        Some(Self {
            joint_count,
            tr: &mut tr[..blocks],
            scale: scale.map(|s| &mut s[..blocks]),
            weights: &mut weights[..blocks],
            meta,
        })
    }

    /// Number of valid logical joints.
    #[inline]
    pub const fn joint_count(&self) -> usize {
        self.joint_count
    }

    /// Number of active normal layers accumulated so far.
    #[inline]
    pub const fn num_passes(&self) -> u32 {
        self.meta.num_passes
    }

    /// Accumulated global weight across active layers.
    #[inline]
    pub const fn global_weight(&self) -> f32 {
        self.meta.global_weight
    }

    /// Whether any accumulated layer had per-joint or coverage masking.
    #[inline]
    pub const fn has_partial_pass(&self) -> bool {
        self.meta.has_partial_pass
    }

    /// Whether any accumulated layer carried non-unit scale.
    #[inline]
    pub const fn has_non_unit_scale(&self) -> bool {
        self.meta.has_non_unit_scale
    }

    /// Read-only view of accumulated `TrBlock8` blocks.
    #[inline]
    pub const fn tr_blocks(&self) -> &[TrBlock8] {
        self.tr
    }

    /// Optional read-only view of accumulated `ScaleBlock8` blocks.
    #[inline]
    pub fn scale_blocks(&self) -> Option<&[ScaleBlock8]> {
        self.scale.as_deref()
    }

    /// Read-only view of accumulated per-joint weight blocks.
    #[inline]
    pub const fn weight_blocks(&self) -> &[[f32; 8]] {
        self.weights
    }
}

#[cfg(feature = "alloc")]
impl PoseAccumulator {
    /// Borrow as a mutable [`PoseAccumulatorMut`] updating internal state in place.
    #[inline]
    pub fn as_mut(&mut self) -> PoseAccumulatorMut<'_> {
        PoseAccumulatorMut {
            joint_count: self.joint_count,
            tr: &mut self.tr,
            scale: self.scale.as_deref_mut(),
            weights: &mut self.weights,
            meta: &mut self.meta,
        }
    }
}
