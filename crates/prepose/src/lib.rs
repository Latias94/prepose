//! Pure-Rust, `#![no_std]`, `#![forbid(unsafe_code)]`, cross-ISA bit-exact deterministic
//! skeletal animation decompression, wide-SIMD `AoSoA<8>` pose blending, streaming
//! databases (`PDB0`/`PBCK`), root motion, scalar curves, WebGPU compute shaders, and
//! fast-path LOD forward kinematics.
//!
//! [Documentation](https://latias94.github.io/prepose/) ·
//! [Live WASM sandbox](https://latias94.github.io/prepose/sandbox/) ·
//! [C++ Shootout](https://latias94.github.io/prepose/benchmarks/cpp-shootout/) ·
//! [Repository](https://github.com/Latias94/prepose)
//!
//! `prepose` sits upstream of downstream pose post-processing solvers such as
//! [`afterpose`](https://github.com/Latias94/afterpose) (IK, inertialization, foot-planting,
//! spring bone, motion matching, and humanoid retargeting). Offline clips are compressed
//! into the `pclip` v0.1 format by [`prepose-cook`](https://docs.rs/prepose-cook) and
//! mounted zero-copy from arbitrary 1-byte-aligned slices with [`ClipView::parse`].
//!
//! # Pipeline overview
//!
//! ```text
//!   DCC / glTF / FBX / BVH (host importer)
//!                  │  RawSkeleton + RawClip
//!                  ▼
//!            prepose-cook  (std, optional rayon)
//!                  │  pclip v0.1 / PDB0 + PBCK (16 B aligned, CRC32C)
//!                  ▼
//!              prepose     (#![no_std], zero-alloc hot path, #![forbid(unsafe_code)])
//!                  ├── Near-field hero rigs ──▶ PoseWriter / Transform ──▶ afterpose
//!                  ├── Far-LOD CPU crowds   ──▶ local_to_model_lod / skinning / DQS
//!                  └── GPU crowd compute    ──▶ prepose::shaders (WGSL Mega-SSBO + BFSL)
//! ```
//!
//! # Quick start
//!
//! Every runtime kernel works directly on caller-owned stack or arena buffers (`no_alloc`).
//! With the `alloc` (or default `std`) feature enabled, `LocalPose` and `PoseAccumulator`
//! provide convenient owned `AoSoA<8>` buffers:
//!
//! ```
//! # #[cfg(feature = "alloc")] {
//! use glam::{Affine3A, Mat4, Quat, Vec3};
//! use prepose::{
//!     BlendLayer, BlendModeConfig, LocalPose, NO_PARENT, PoseAccumulator, PoseBlender,
//!     ScaleInheritance, SkeletonView, Transform, local_to_skinning_matrices,
//! };
//!
//! let parents = [NO_PARENT, 0];
//! let rest_transforms = [
//!     Transform::IDENTITY,
//!     Transform::new(Vec3::Y, Quat::IDENTITY, Vec3::ONE),
//! ];
//! let rest = LocalPose::from_transforms(&rest_transforms);
//! let sk = SkeletonView {
//!     parents: &parents,
//!     rest_pose: rest.as_ref(),
//!     skeleton_hash: 0,
//! };
//!
//! let mut pose_a = rest.clone();
//! pose_a.as_mut().set_rotation(1, Quat::from_rotation_z(0.4));
//! let mut pose_b = rest.clone();
//! pose_b.as_mut().set_rotation(1, Quat::from_rotation_z(-0.2));
//!
//! let mut acc = PoseAccumulator::new(2, false);
//! let mut blended = LocalPose::identity(2, false);
//! PoseBlender::blend_layers(
//!     &[
//!         BlendLayer { pose: pose_a.as_ref(), weight: 0.5, joint_mask: None, coverage_mask: None },
//!         BlendLayer { pose: pose_b.as_ref(), weight: 0.5, joint_mask: None, coverage_mask: None },
//!     ],
//!     rest.as_ref(),
//!     &BlendModeConfig::default(),
//!     &mut acc.as_mut(),
//!     &mut blended.as_mut(),
//! )?;
//!
//! let inv_bind = [Affine3A::IDENTITY, Affine3A::from_translation(-Vec3::Y)];
//! let mut models = [Affine3A::IDENTITY; 2];
//! let mut skin = [Mat4::IDENTITY; 2];
//! local_to_skinning_matrices(
//!     &sk,
//!     blended.as_ref(),
//!     Affine3A::IDENTITY,
//!     Affine3A::IDENTITY,
//!     ScaleInheritance::FullAffine,
//!     &inv_bind,
//!     &mut models,
//!     &mut skin,
//! )?;
//! assert!(skin.iter().all(|m| m.is_finite()));
//! # }
//! # Ok::<(), Box<dyn core::error::Error>>(())
//! ```
//!
//! # Module guide
//!
//! | Module | Role |
//! | --- | --- |
//! | [`wire`] | Zero-copy `pclip` v0.1 validation (`ClipView`), bounding spheres, and `BFSL` views |
//! | [`database`] | Cold/hot tiered streaming directories (`PDB0`) and bulk transform pages (`PBCK`) |
//! | [`decode`] | Stateless `O(1)` time seeking & single-joint queries, `O(joints)` full-pose/[`PoseWriter`]/velocity decompression |
//! | [`blend`] | 5-backend bit-exact `AoSoA<8>` streaming/batch blending, additive layers, and root blending |
//! | [`binding`] | Clip-to-skeleton track bindings (`Identity` / `Mapped`) and coverage masks |
//! | [`pose`] | Owned and borrowed `AoSoA<8>` pose and accumulator operations |
//! | [`fk`] | Full FK, `CompiledLodMask` far-LOD FK, mapped GPU skinning palettes, and DQS export |
//! | [`root_motion`] | Cycle-aware `f64`-precision SE(3) root motion extraction |
//! | [`scalar_curves`] | Synchronized Section `[6]` morph target and IK weight curves |
//! | [`time`] | Exact rational `SampleTime` / `RootTime` clock conversions and sparse frame lookup |
//! | [`math`] | Canonical cross-ISA arithmetic, `SimdMode`, and [`DeterministicFpGuard`] |
//! | [`shaders`] | Embedded normative WebGPU WGSL compute kernels (`pclip_decode`, `pclip_fk_bfsl`) |
//! | [`format`] | Normative `pclip` v0.1 wire constants, descriptors, and CRC32C helpers |
//! | [`types`] | Core value types (`Transform`, `TrBlock8`, `ScaleBlock8`, `DualQuat`, writers) |
//! | [`error`] | Structured `#![no_std]` error types for parsing, binding, sampling, blending, and FK |
//!
//! # Determinism and `no_std`
//!
//! All hot-path math uses zero transcendentals, zero FMA, exact IEEE-754 `div`/`sqrt`,
//! fixed dot-product reduction trees `((xx + yy) + (zz + ww))`, and canonical `dot < 0.0`
//! hemisphere alignment via `verim`. This guarantees **0-bit deviation** across
//! `Scalar4 == SSE2 == AVX2 == NEON == Wasm128`. Call [`DeterministicFpGuard::enter`]
//! once per simulation worker tick to normalize host FTZ/DAZ and rounding state.
//!
//! Core runtime APIs (`ClipView::parse`, `DatabaseView`, `sample_*`, `PoseBlender`,
//! `validate_binding_ref`, and `local_to_*`) compile under `#![no_std]` without `alloc`
//! and perform zero heap allocations on every hot path.
//!
//! # Feature flags
//!
//! | Feature | Default | Effect |
//! | --- | :---: | --- |
//! | `std` | Yes | Enables `alloc`, `glam/std`, and `verim/std`. |
//! | `alloc` | via `std` | Enables owning heap buffers (`LocalPose`, `AdditivePose`, `PoseAccumulator`, `ClipBinding::Mapped`, `CompiledLodMask`). |
//! | `bytemuck` | No | Derives `Pod`/`Zeroable` on [`Transform`], [`TrBlock8`], [`ScaleBlock8`], [`BoundingSphere`], and [`DualQuat`]. |
//! | `serde` | No | Derives `Serialize`/`Deserialize` on value and configuration types (`ClipView` and `DatabaseView` always borrow raw bytes zero-copy). |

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
#[cfg(feature = "alloc")]
#[cfg_attr(docsrs, doc(cfg(feature = "alloc")))]
pub use fk::CompiledLodMask;
pub use fk::{
    local_to_dual_quats, local_to_model, local_to_model_lod, local_to_skinning_affines_mapped,
    local_to_skinning_matrices, local_to_skinning_matrices_mapped,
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
#[cfg_attr(docsrs, doc(cfg(feature = "alloc")))]
pub use types::{AdditivePose, LocalPose, PoseAccumulator};
pub use wire::{BfsScheduleView, ClipView};
