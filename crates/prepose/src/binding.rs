//! Validated clip-to-skeleton track bindings (`Identity` / `Mapped`) and coverage masks.
//!
//! Bindings resolve how a clip's joint tracks map onto a target skeleton once at load time,
//! allowing zero-allocation validation ([`validate_binding_ref`]) and partial-rig playback
//! with explicit [`MissingJointPolicy`] handling.

#[cfg(feature = "alloc")]
use alloc::boxed::Box;

use crate::types::MissingJointPolicy;
use crate::{BindError, ClipBindingRef, ClipView, DefaultPoseSource, MAX_JOINTS, SkeletonView};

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

    /// Validate a one-to-one clip binding without allocating.
    pub fn try_identity(
        clip: &ClipView<'_>,
        skeleton: &SkeletonView<'_>,
    ) -> Result<Self, BindError> {
        let binding = Self::Identity {
            joint_count: skeleton.parents.len(),
        };
        validate_binding_ref(clip, skeleton, binding.as_ref())?;
        Ok(binding)
    }

    /// Validate a unique target for every track and precompute joint coverage.
    #[cfg(feature = "alloc")]
    pub fn try_mapped(
        clip: &ClipView<'_>,
        skeleton: &SkeletonView<'_>,
        track_to_joint: &[u16],
        missing_policy: MissingJointPolicy,
    ) -> Result<Self, BindError> {
        let target_joint_count = skeleton.parents.len();
        validate_binding_ref(
            clip,
            skeleton,
            ClipBindingRef::Mapped {
                target_joint_count,
                track_to_joint,
                missing_policy,
                coverage_mask: None,
            },
        )?;
        let default = if missing_policy == MissingJointPolicy::FillRest {
            1.0
        } else {
            0.0
        };
        let mut coverage_mask = alloc::vec![default; target_joint_count].into_boxed_slice();
        for &j in track_to_joint {
            coverage_mask[j as usize] = 1.0;
        }
        Ok(Self::Mapped {
            target_joint_count,
            track_to_joint: track_to_joint.into(),
            missing_policy,
            coverage_mask,
        })
    }
}

fn check_len(expected: usize, actual: usize) -> Result<(), BindError> {
    if actual != expected {
        return Err(BindError::TrackCountMismatch { expected, actual });
    }
    Ok(())
}

/// Validate track and target counts, bind-pose compatibility, mapping uniqueness
/// and optional coverage weights, including the missing-joint policy.
pub fn validate_binding_ref(
    clip: &ClipView<'_>,
    skeleton: &SkeletonView<'_>,
    binding: ClipBindingRef<'_>,
) -> Result<(), BindError> {
    let skeleton_len = skeleton.parents.len();
    if skeleton_len > MAX_JOINTS {
        return Err(BindError::TooManyJoints(skeleton_len));
    }
    check_len(skeleton_len, skeleton.rest_pose.joint_count())?;
    let header = clip.header();
    let tracks = header.joint_count as usize;
    match binding {
        ClipBindingRef::Identity { joint_count } => {
            check_len(tracks, skeleton_len)?;
            check_len(tracks, joint_count)?;
        }
        ClipBindingRef::Mapped {
            target_joint_count,
            track_to_joint,
            coverage_mask,
            ..
        } => {
            check_len(tracks, track_to_joint.len())?;
            check_len(skeleton_len, target_joint_count)?;
            if let Some(mask) = coverage_mask {
                check_len(skeleton_len, mask.len())?;
            }
        }
    }
    if header.default_pose_source == DefaultPoseSource::SkeletonBindPose
        && header.skeleton_hash != 0
        && header.skeleton_hash != skeleton.skeleton_hash
    {
        return Err(BindError::SkeletonHashMismatch {
            clip_hash: header.skeleton_hash,
            skeleton_hash: skeleton.skeleton_hash,
        });
    }
    if let ClipBindingRef::Mapped {
        track_to_joint,
        missing_policy,
        coverage_mask,
        ..
    } = binding
    {
        with_joint_bitmap(skeleton_len, |seen| {
            check_mapping(track_to_joint, skeleton_len, seen)?;
            if let Some(mask) = coverage_mask {
                for (j, &weight) in mask.iter().enumerate() {
                    let mapped = seen[j / 64] & (1 << (j % 64)) != 0;
                    if !weight.is_finite()
                        || weight < 0.0
                        || (!mapped
                            && missing_policy != MissingJointPolicy::FillRest
                            && weight != 0.0)
                    {
                        return Err(BindError::InvalidCoverageMask { joint: j });
                    }
                }
            }
            Ok(())
        })?;
    }
    Ok(())
}

// Keep the large stack frame out of the common small-rig path.
pub(crate) fn with_joint_bitmap<T>(joints: usize, visit: impl FnOnce(&mut [u64]) -> T) -> T {
    #[inline(never)]
    fn large<const WORDS: usize, T>(visit: impl FnOnce(&mut [u64]) -> T) -> T {
        visit(&mut [0; WORDS])
    }
    match joints {
        0..=256 => visit(&mut [0; 4]),
        257..=1024 => large::<16, _>(visit),
        _ => large::<1024, _>(visit),
    }
}

pub(crate) fn check_mapping(
    mapping: &[u16],
    skeleton_len: usize,
    seen: &mut [u64],
) -> Result<(), BindError> {
    for &joint in mapping {
        if joint as usize >= skeleton_len {
            return Err(BindError::JointOutOfBounds {
                joint,
                skeleton_len,
            });
        }
        let word = &mut seen[joint as usize / 64];
        let bit = 1u64 << (joint % 64);
        if *word & bit != 0 {
            return Err(BindError::DuplicateTargetJoint(joint));
        }
        *word |= bit;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AdditiveMode, ClipHeader, LocalPoseRef, MissingJointPolicy, NO_PARENT, TrBlock8, format,
    };

    fn clip() -> ClipView<'static> {
        ClipView {
            bytes: &[],
            sections: [format::SectionEntry::default(); format::SECTION_COUNT],
            const_trans_count: 0,
            const_scale_count: 0,
            header: ClipHeader {
                major: 0,
                minor: 1,
                total_words: 32,
                required_features: 0,
                optional_flags: 0,
                joint_count: 2,
                scalar_track_count: 0,
                logical_frames: 0,
                sample_rate_num: 30,
                sample_rate_den: 1,
                segment_count: 0,
                segment_shift: 4,
                default_pose_source: DefaultPoseSource::SkeletonBindPose,
                additive_mode: AdditiveMode::None,
                skeleton_hash: 1,
                anim_rot_count: 0,
                anim_trans_count: 0,
                anim_scale_count: 0,
                const_rot_count: 0,
                content_hash: 0,
            },
        }
    }

    fn skeleton(parents: &[u16]) -> SkeletonView<'_> {
        SkeletonView {
            parents,
            rest_pose: LocalPoseRef::try_new(parents.len(), &[TrBlock8::IDENTITY], None, true)
                .unwrap(),
            skeleton_hash: 1,
        }
    }

    #[test]
    fn identity_counts_and_hash() {
        let mut c = clip();
        let sk = skeleton(&[NO_PARENT, 0]);
        ClipBinding::try_identity(&c, &sk).unwrap();
        assert!(matches!(
            ClipBinding::try_identity(&c, &skeleton(&[NO_PARENT])),
            Err(BindError::TrackCountMismatch {
                expected: 2,
                actual: 1
            })
        ));
        c.header.skeleton_hash = 2;
        assert!(matches!(
            ClipBinding::try_identity(&c, &sk),
            Err(BindError::SkeletonHashMismatch {
                clip_hash: 2,
                skeleton_hash: 1
            })
        ));
        c.header.default_pose_source = DefaultPoseSource::Identity;
        ClipBinding::try_identity(&c, &sk).unwrap();
        c.header.default_pose_source = DefaultPoseSource::SkeletonBindPose;
        c.header.skeleton_hash = 0;
        ClipBinding::try_identity(&c, &sk).unwrap();
    }

    #[test]
    fn borrowed_mapping_checks() {
        let sk = skeleton(&[NO_PARENT, 0, 1]);
        let validate = |track_to_joint: &[u16]| {
            validate_binding_ref(
                &clip(),
                &sk,
                ClipBindingRef::Mapped {
                    target_joint_count: 3,
                    track_to_joint,
                    missing_policy: MissingJointPolicy::Preserve,
                    coverage_mask: None,
                },
            )
        };
        validate(&[2, 0]).unwrap();
        assert_eq!(validate(&[2, 2]), Err(BindError::DuplicateTargetJoint(2)));
        assert_eq!(
            validate(&[1, 3]),
            Err(BindError::JointOutOfBounds {
                joint: 3,
                skeleton_len: 3
            })
        );
        assert_eq!(
            validate(&[0]),
            Err(BindError::TrackCountMismatch {
                expected: 2,
                actual: 1
            })
        );
        assert_eq!(
            check_mapping(&[0, 64, 65533, 65533], MAX_JOINTS, &mut [0; 1024]),
            Err(BindError::DuplicateTargetJoint(65533))
        );
    }

    #[test]
    fn rest_pose_length_and_policy_specific_coverage() {
        use MissingJointPolicy::*;
        let sk = skeleton(&[NO_PARENT, 0, 1]);
        let short = SkeletonView {
            parents: &[NO_PARENT, 0],
            ..sk
        };
        assert_eq!(
            validate_binding_ref(&clip(), &short, ClipBindingRef::Identity { joint_count: 2 }),
            Err(BindError::TrackCountMismatch {
                expected: 2,
                actual: 3
            })
        );
        for policy in [FillRest, ZeroWeightMask, IdentityAdditive, Preserve] {
            let validate = |mask: &[f32]| {
                validate_binding_ref(
                    &clip(),
                    &sk,
                    ClipBindingRef::Mapped {
                        target_joint_count: 3,
                        track_to_joint: &[2, 0],
                        missing_policy: policy,
                        coverage_mask: Some(mask),
                    },
                )
            };
            assert_eq!(validate(&[1.0, 0.0, 1.0]), Ok(()));
            if policy == FillRest {
                assert_eq!(validate(&[1.0; 3]), Ok(()));
            } else {
                assert_eq!(
                    validate(&[1.0; 3]),
                    Err(BindError::InvalidCoverageMask { joint: 1 })
                );
            }
            for w in [-1.0, f32::INFINITY, f32::NAN] {
                assert_eq!(
                    validate(&[w, 0.0, 1.0]),
                    Err(BindError::InvalidCoverageMask { joint: 0 })
                );
            }
        }
    }

    #[test]
    fn bitmap_tiers_cover_the_last_joint() {
        for n in [256, 257, 1024, 1025, MAX_JOINTS] {
            let last = (n - 1) as u16;
            with_joint_bitmap(n, |seen| {
                assert_eq!(
                    check_mapping(&[0, last, last], n, seen),
                    Err(BindError::DuplicateTargetJoint(last))
                );
            });
        }
    }

    #[test]
    fn borrowed_target_limits_and_coverage_length() {
        let sk = skeleton(&[NO_PARENT, 0]);
        let large = SkeletonView {
            parents: &[NO_PARENT; MAX_JOINTS + 1],
            ..sk
        };
        assert!(
            matches!(ClipBinding::try_identity(&clip(),&large), Err(BindError::TooManyJoints(n)) if n == MAX_JOINTS+1)
        );
        for (target_joint_count, coverage_mask) in [(1, None), (2, Some(&[1.0][..]))] {
            let binding = ClipBindingRef::Mapped {
                target_joint_count,
                track_to_joint: &[0, 1],
                missing_policy: MissingJointPolicy::FillRest,
                coverage_mask,
            };
            assert_eq!(
                validate_binding_ref(&clip(), &sk, binding),
                Err(BindError::TrackCountMismatch {
                    expected: 2,
                    actual: 1
                })
            );
        }
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn mapped_coverage() {
        use MissingJointPolicy::*;
        let sk = skeleton(&[NO_PARENT, 0, 1]);
        for policy in [FillRest, ZeroWeightMask, IdentityAdditive, Preserve] {
            let b = ClipBinding::try_mapped(&clip(), &sk, &[2, 0], policy).unwrap();
            validate_binding_ref(&clip(), &sk, b.as_ref()).unwrap();
            let ClipBindingRef::Mapped {
                coverage_mask: Some(mask),
                ..
            } = b.as_ref()
            else {
                panic!()
            };
            assert_eq!(
                mask,
                &[1.0, if policy == FillRest { 1.0 } else { 0.0 }, 1.0]
            );
        }
        assert!(matches!(
            ClipBinding::try_mapped(&clip(), &sk, &[1, 1], Preserve),
            Err(BindError::DuplicateTargetJoint(1))
        ));
    }
}
