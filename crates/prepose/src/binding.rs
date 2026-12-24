//! Validated clip-to-skeleton track bindings (`Identity` / `Mapped` + coverage masks) (Track B).

#[cfg(feature = "alloc")]
use alloc::boxed::Box;

use crate::types::ClipBindingRef;
#[cfg(feature = "alloc")]
use crate::types::MissingJointPolicy;

/// Validated clip-to-skeleton binding (`alloc` owning form; borrow via [`Self::as_ref`]).
#[derive(Clone, Debug)]
pub enum ClipBinding {
    /// Fast 1:1 identity mapping.
    Identity {
        /// Number of joints.
        joint_count: usize,
    },
    /// Validated partial or reordered track mapping.
    #[cfg(feature = "alloc")]
    Mapped {
        /// Target skeleton joint count.
        target_joint_count: usize,
        /// `track_to_joint[track]` = target skeleton DFS joint index.
        track_to_joint: Box<[u16]>,
        /// Missing target joint policy.
        missing_policy: MissingJointPolicy,
        /// Precomputed per-joint coverage mask (`1.0` if mapped or `FillRest`, `0.0` otherwise).
        coverage_mask: Box<[f32]>,
    },
}

impl ClipBinding {
    /// Borrow as an allocation-free [`ClipBindingRef`].
    #[inline]
    pub fn as_ref(&self) -> ClipBindingRef<'_> {
        match self {
            Self::Identity { joint_count } => ClipBindingRef::Identity {
                joint_count: *joint_count,
            },
            #[cfg(feature = "alloc")]
            Self::Mapped {
                target_joint_count,
                track_to_joint,
                missing_policy,
                coverage_mask,
            } => ClipBindingRef::Mapped {
                target_joint_count: *target_joint_count,
                track_to_joint,
                missing_policy: *missing_policy,
                coverage_mask: Some(coverage_mask),
            },
        }
    }
}
