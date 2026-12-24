//! Pure-Rust, `#![no_std]`, `#![forbid(unsafe_code)]`, cross-ISA bit-exact skeletal animation
//! decompression, wide-SIMD `AoSoA<8>` blending, root motion, scalar curves, and fast-path FK.

#![no_std]
#![forbid(unsafe_code)]
#![cfg_attr(docsrs, feature(doc_cfg))]

#[cfg(feature = "alloc")]
extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

pub mod binding;
pub mod blend;
pub mod database;
pub mod decode;
pub mod error;
pub mod fk;
pub mod format;
pub mod math;
pub mod pose;
pub mod root_motion;
pub mod scalar_curves;
pub mod shaders;
pub mod time;
pub mod types;
pub mod wire;

pub use binding::{ClipBinding, validate_binding_ref};
pub use blend::{BlendLayer, BlendModeConfig, PoseBlender, blend_root_motion};
pub use database::{
    BulkChunkView, BulkTier, ChunkProvider, DatabaseError, DatabaseLimits, DatabaseView, SampleTier,
};
pub use error::{BindError, BlendError, ClipError, FkError, SampleError};
pub use fk::{
    CompiledLodMask, local_to_dual_quats, local_to_model, local_to_model_lod,
    local_to_skinning_affines_mapped, local_to_skinning_matrices,
    local_to_skinning_matrices_mapped,
};
pub use format::{
    AdditiveMode, ClipHeader, DefaultPoseSource, DroppedAxis, MAX_JOINTS, MAX_SCALAR_TRACKS,
    NO_PARENT, ScalarInterpMode, SectionId, SegmentDesc, SubTrackClass, ValidationLimits,
    optional_flags, required_features, tlv_tag,
};
pub use math::{DeterministicFpGuard, SimdLevel, SimdMode};
pub use time::{
    ResolvedSamplePair, root_time_from_seconds_f64, root_time_from_ticks,
    sample_time_from_seconds_f64, sample_time_from_ticks,
};
pub use types::{
    AccumulatorMeta, AdditivePoseRef, BoundingSphere, ClipBindingRef, DualQuat, JointVelocity,
    LocalPoseMut, LocalPoseRef, MissingJointPolicy, PoseAccumulatorMut, PoseWriter,
    RootMotionDelta, RootTime, RootTranslationBlend, SampleTime, ScaleBlock8, ScaleInheritance,
    SkeletonView, TrBlock8, Transform, VelocityWriter, blocks_for_joints,
};
#[cfg(feature = "alloc")]
pub use types::{AdditivePose, LocalPose, PoseAccumulator};
pub use wire::{BfsScheduleView, ClipView};
