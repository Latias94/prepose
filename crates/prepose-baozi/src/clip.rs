use std::collections::BTreeSet;

use baozi::Scene;
use baozi::scene::{
    AnimationChannel, AnimationClip, AnimationExtrapolation, AnimationInterpolation,
    AnimationMarker, AnimationTarget, AnimationValues, MeshInstanceId, NodeId,
};
use glam::{Quat, Vec3};
use prepose::math::sqrt_f64;
use prepose::{AdditiveMode, DefaultPoseSource};
use prepose_cook::{
    RawClip, RawInterpolation, RawJointTrack, RawKeyframeTrack, RawRootMotion, RawScalarTrack,
};

use crate::{BridgeError, ExtractedSkeleton};

/// Unit-quaternion tolerance matching `prepose-cook` / `afterpose` diagnostics.
const UNIT_QUAT_TOL: f64 = 1e-4;

/// Policy for handling channel extrapolation modes outside `[first_key, last_key]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExtrapolationPolicy {
    /// Accept `Clamp` always, and accept other extrapolation modes only when the channel's
    /// keyed interval already covers `[0.0, clip.duration]` so extrapolation is never invoked.
    #[default]
    StrictActiveRange,
    /// Reject any channel whose `extrapolation != AnimationExtrapolation::Clamp`, even if its
    /// keys cover the entire clip duration.
    ClampOnly,
}

/// Policy for handling `AnimationTarget::Pointer` channels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PointerPolicy {
    /// Reject pointer channels with [`BridgeError::UnsupportedTarget`] (default).
    #[default]
    Error,
    /// Skip pointer channels and record a [`ClipDiagnosticKind::IgnoredPointerChannel`].
    Ignore,
}

/// Policy for non-cubic `NodeRotation` unit-length and hemisphere verification.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QuaternionPolicy {
    /// Normalize finite nonzero non-cubic quaternions in `f64`, enforce consecutive hemisphere
    /// continuity (`dot >= 0`), and emit diagnostics if any sample required repair.
    #[default]
    RenormalizeAndAlign,
    /// Reject non-cubic quaternions whose squared norm deviates from `1.0` by more than `1e-4`.
    StrictUnit,
}

/// Final target-clock strictly-increasing timestamp verification.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ClockCheck {
    /// Verify strictly increasing `f64` timestamps (matches `prepose-cook`'s exact `f64` grid).
    #[default]
    F64Strict,
    /// Also verify strictly increasing timestamps after narrowing to `f32` seconds.
    F32Strict {
        /// When `true`, collapse keys that collide in `f32` seconds (retaining the last key
        /// in each colliding cluster and emitting a diagnostic); when `false`, return an error.
        collapse_collisions: bool,
    },
    /// Also verify strictly increasing timestamps quantized to integer nanoseconds.
    NanosecondStrict {
        /// When `true`, collapse keys colliding at nanosecond resolution; otherwise error.
        collapse_collisions: bool,
    },
}

/// Identifies which joint supplies root motion when [`RootMotionPolicy::ExtractFromJoint`] is used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootJointSelector {
    /// Explicit DFS joint index in [`ExtractedSkeleton::raw`].
    JointIndex(u16),
    /// Explicit scene [`NodeId`].
    Node(NodeId),
    /// Automatically resolve the VRM `"hips"` humanoid bone via `scene.vrm.human_bone("hips")`.
    VrmHips,
}

/// Pure `prepose`-side root-motion extraction strategy (decoupled from `baozi`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum RootMotionPolicy {
    /// Do not extract independent root motion (`RawClip::root_motion = None`).
    #[default]
    None,
    /// Extract translation and/or yaw about `up_axis` (expressed in the selected joint's parent
    /// frame) from the selected joint into [`RawClip::root_motion`] on the uniform sample grid,
    /// leaving the exact residual motion on the source joint so `root_motion * residual == original`.
    ExtractFromJoint {
        /// Joint from which root motion is extracted.
        joint: RootJointSelector,
        /// Unit up-axis in the scene's target space (for example `Vec3::Y` in Y-up spaces).
        up_axis: Vec3,
        /// Extract displacement perpendicular to `up_axis`.
        extract_horizontal_translation: bool,
        /// Extract displacement along `up_axis`.
        extract_vertical_translation: bool,
        /// Extract twist (yaw) rotation about `up_axis`.
        extract_yaw: bool,
        /// Strip extracted root motion from the joint's local tracks (usually `true`).
        strip_from_joint: bool,
    },
}

/// Configuration for [`extract_clip`] and [`extract_clips`].
#[derive(Clone, Debug)]
pub struct ClipExtractConfig {
    /// Output sample rate numerator in frames per second (default `30`).
    pub sample_rate_num: u32,
    /// Output sample rate denominator (default `1`).
    pub sample_rate_den: u32,
    /// Whether the extracted clip should loop (`RawClip::looping`). Defaults to `false`.
    ///
    /// Note: when cooking a closed-loop clip whose final frame matches frame `0` (such as a
    /// 1.0 s clip at 30 Hz with 31 frames), pass `CookConfig { deduplicate_loop_end_frame: true,
    /// .. }` so the cooked runtime loop period matches [`ExtractedClip::duration_sec`] and
    /// preserved [`ExtractedClip::markers`] stay synchronized across repeated cycles.
    pub looping: bool,
    /// Default source for joints/components without animation channels.
    /// Defaults to [`DefaultPoseSource::SkeletonBindPose`].
    pub default_pose_source: DefaultPoseSource,
    /// Extrapolation acceptance policy.
    pub extrapolation: ExtrapolationPolicy,
    /// Pointer target handling policy.
    pub pointer_policy: PointerPolicy,
    /// Non-cubic quaternion normalization & hemisphere policy.
    pub quaternion_policy: QuaternionPolicy,
    /// Target-clock timestamp strictness check.
    pub clock_check: ClockCheck,
    /// Maximum angle (radians) allowed between consecutive `Slerp` quaternion keys before
    /// subdividing the span with exact `f64` Slerp samples so `prepose-cook`'s NLerp resampler
    /// matches `baozi-eval` Slerp accuracy. Set to `None` to disable subdivision.
    /// Defaults to `Some(0.15)` (~8.6°).
    pub max_slerp_subdivision_angle_rad: Option<f64>,
    /// Optional root-motion extraction strategy.
    pub root_motion: RootMotionPolicy,
}

impl Default for ClipExtractConfig {
    fn default() -> Self {
        Self {
            sample_rate_num: 30,
            sample_rate_den: 1,
            looping: false,
            default_pose_source: DefaultPoseSource::SkeletonBindPose,
            extrapolation: ExtrapolationPolicy::StrictActiveRange,
            pointer_policy: PointerPolicy::Error,
            quaternion_policy: QuaternionPolicy::RenormalizeAndAlign,
            clock_check: ClockCheck::F64Strict,
            max_slerp_subdivision_angle_rad: Some(0.15),
            root_motion: RootMotionPolicy::None,
        }
    }
}

/// Binding describing what authored scene property each [`RawClip::scalars`] lane drives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ScalarChannelBinding {
    /// A single morph target weight on a specific [`MeshInstanceId`].
    MorphWeight {
        /// Target mesh instance.
        instance: MeshInstanceId,
        /// Zero-based morph target index on that instance's mesh.
        target_index: u32,
    },
}

/// Kind of nonfatal diagnostic emitted during clip translation.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum ClipDiagnosticKind {
    /// A non-cubic quaternion key required unit-length renormalization before encoding.
    QuaternionRenormalized {
        /// Channel index.
        channel: usize,
        /// Number of keys normalized.
        count: usize,
    },
    /// Consecutive non-cubic quaternion keys required hemisphere sign alignment (`dot < 0`).
    HemisphereAligned {
        /// Channel index.
        channel: usize,
        /// Number of keys negated.
        count: usize,
    },
    /// Keys collided after target-clock quantization and were collapsed.
    ClockCollisionsCollapsed {
        /// Channel index.
        channel: usize,
        /// Number of keys removed.
        removed: usize,
    },
    /// A `Pointer` channel was skipped under [`PointerPolicy::Ignore`].
    IgnoredPointerChannel {
        /// Channel index.
        channel: usize,
        /// Pointer path string.
        path: String,
    },
    /// A `Slerp` channel was subdivided for faithful NLerp resampling accuracy.
    SlerpSubdivided {
        /// Channel index.
        channel: usize,
        /// Number of intermediate Slerp keys inserted.
        inserted_keys: usize,
    },
}

/// Nonfatal diagnostic emitted while extracting a clip.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipDiagnostic {
    /// Index of the source clip in `scene.animations`.
    pub clip: usize,
    /// Diagnostic payload.
    pub kind: ClipDiagnosticKind,
}

/// Converted animation clip plus preserved source metadata, scalar bindings, and markers.
#[derive(Clone, Debug)]
pub struct ExtractedClip {
    /// Index of the clip in `scene.animations`.
    pub clip_index: usize,
    /// Optional display name from `AnimationClip::name`.
    pub name: Option<String>,
    /// Declared duration in seconds.
    pub duration_sec: f64,
    /// Zero-based glTF animation ordinal, when retained.
    pub source_index: Option<u32>,
    /// Unique glTF animation name, when retained.
    pub unique_source_name: Option<Box<str>>,
    /// `prepose-cook` clip ready for `diagnose_clip` and `cook`.
    pub raw: RawClip,
    /// One entry per lane in `raw.scalars`, mapping runtime scalar track index -> scene property.
    pub scalar_bindings: Vec<ScalarChannelBinding>,
    /// Preserved timeline event and phase markers from `AnimationClip::markers`.
    pub markers: Vec<AnimationMarker>,
    /// Nonfatal diagnostics emitted during translation.
    pub diagnostics: Vec<ClipDiagnostic>,
}

/// Extracts all animation clips from `scene` against `skeleton`.
pub fn extract_clips(
    scene: &Scene,
    skeleton: &ExtractedSkeleton,
    config: &ClipExtractConfig,
) -> Result<Vec<ExtractedClip>, BridgeError> {
    let mut out = Vec::with_capacity(scene.animations.len());
    for clip_index in 0..scene.animations.len() {
        out.push(extract_clip(scene, skeleton, clip_index, config)?);
    }
    Ok(out)
}

/// Extracts a single animation clip (`scene.animations[clip_index]`) into a [`RawClip`].
pub fn extract_clip(
    scene: &Scene,
    skeleton: &ExtractedSkeleton,
    clip_index: usize,
    config: &ClipExtractConfig,
) -> Result<ExtractedClip, BridgeError> {
    if config.sample_rate_num == 0 || config.sample_rate_den == 0 {
        return Err(BridgeError::InvalidSampleRate {
            num: config.sample_rate_num,
            den: config.sample_rate_den,
        });
    }
    let clip = scene
        .animations
        .get(clip_index)
        .ok_or(BridgeError::ClipOutOfBounds {
            clip: clip_index,
            len: scene.animations.len(),
        })?;
    if !clip.duration.is_finite() || clip.duration < 0.0 {
        return Err(BridgeError::InvalidClipDuration {
            clip: clip_index,
            duration: clip.duration,
        });
    }

    let mut joints = vec![RawJointTrack::default(); skeleton.len()];
    let mut scalars = Vec::new();
    let mut scalar_bindings = Vec::new();
    let mut seen_morphs: BTreeSet<(usize, u32)> = BTreeSet::new();
    let mut diagnostics = Vec::new();

    for (ch_idx, channel) in clip.channels.iter().enumerate() {
        // Explicit check for unlowered Euler / Bezier first so callers always see the root cause.
        if let AnimationTarget::NodeEulerRotation { node, order } = channel.target {
            return Err(BridgeError::UnloweredEulerChannel {
                clip: clip_index,
                channel: ch_idx,
                node,
                order,
            });
        }
        if channel.interpolation == AnimationInterpolation::Bezier {
            return Err(BridgeError::UnloweredBezierChannel {
                clip: clip_index,
                channel: ch_idx,
            });
        }

        if let AnimationTarget::Pointer(path) = &channel.target {
            match config.pointer_policy {
                PointerPolicy::Error => {
                    return Err(BridgeError::UnsupportedTarget {
                        clip: clip_index,
                        channel: ch_idx,
                        target: format!("Pointer({path:?})"),
                    });
                }
                PointerPolicy::Ignore => {
                    diagnostics.push(ClipDiagnostic {
                        clip: clip_index,
                        kind: ClipDiagnosticKind::IgnoredPointerChannel {
                            channel: ch_idx,
                            path: path.clone(),
                        },
                    });
                    continue;
                }
            }
        }

        validate_timestamps_f64(clip_index, ch_idx, clip.duration, &channel.timestamps)?;
        let last_grid_time = cooked_last_grid_time(clip_index, clip.duration, config)?;
        check_extrapolation(
            clip_index,
            ch_idx,
            clip,
            last_grid_time,
            channel,
            config.extrapolation,
        )?;

        let is_rotation = matches!(channel.target, AnimationTarget::NodeRotation(_));
        let raw_interp = map_interpolation(clip_index, ch_idx, channel.interpolation, is_rotation)?;
        let is_cubic = raw_interp == RawInterpolation::CubicSpline;
        let stride = if is_cubic { 3 } else { 1 };
        let expected_rows = channel.timestamps.len().checked_mul(stride).ok_or(
            BridgeError::TargetValueMismatch {
                clip: clip_index,
                channel: ch_idx,
                detail: "sample count overflow",
            },
        )?;

        match (&channel.target, &channel.values) {
            (AnimationTarget::NodeTranslation(node), AnimationValues::Vec3(rows)) => {
                let joint = lookup_joint(skeleton, clip_index, ch_idx, *node)?;
                if joints[joint as usize].translation.is_some() {
                    return Err(BridgeError::DuplicateJointChannel {
                        clip: clip_index,
                        joint,
                        component: "translation",
                    });
                }
                let track = build_vec3_track(
                    clip_index,
                    ch_idx,
                    &channel.timestamps,
                    rows,
                    expected_rows,
                    skeleton.unit_scale_to_meters,
                    raw_interp,
                    config.clock_check,
                    &mut diagnostics,
                )?;
                joints[joint as usize].translation = Some(track);
            }
            (AnimationTarget::NodeScale(node), AnimationValues::Vec3(rows)) => {
                let joint = lookup_joint(skeleton, clip_index, ch_idx, *node)?;
                if joints[joint as usize].scale.is_some() {
                    return Err(BridgeError::DuplicateJointChannel {
                        clip: clip_index,
                        joint,
                        component: "scale",
                    });
                }
                let track = build_vec3_track(
                    clip_index,
                    ch_idx,
                    &channel.timestamps,
                    rows,
                    expected_rows,
                    1.0,
                    raw_interp,
                    config.clock_check,
                    &mut diagnostics,
                )?;
                joints[joint as usize].scale = Some(track);
            }
            (AnimationTarget::NodeRotation(node), AnimationValues::Quat(rows)) => {
                let joint = lookup_joint(skeleton, clip_index, ch_idx, *node)?;
                if joints[joint as usize].rotation.is_some() {
                    return Err(BridgeError::DuplicateJointChannel {
                        clip: clip_index,
                        joint,
                        component: "rotation",
                    });
                }
                let track = build_quat_track(
                    clip_index,
                    ch_idx,
                    &channel.timestamps,
                    rows,
                    expected_rows,
                    channel.interpolation,
                    raw_interp,
                    config,
                    &mut diagnostics,
                )?;
                joints[joint as usize].rotation = Some(track);
            }
            (
                AnimationTarget::SparseMorphWeight {
                    instance,
                    target_index,
                },
                AnimationValues::Scalar(rows),
            ) => {
                let morph_count = validate_morph_instance(scene, clip_index, ch_idx, *instance)?;
                if (*target_index as usize) >= morph_count {
                    return Err(BridgeError::InvalidMorphBinding {
                        clip: clip_index,
                        channel: ch_idx,
                        instance: *instance,
                        detail: "sparse morph target_index out of bounds for mesh morph targets",
                    });
                }
                if !seen_morphs.insert((instance.index(), *target_index)) {
                    return Err(BridgeError::DuplicateMorphTarget {
                        clip: clip_index,
                        instance: *instance,
                        target_index: *target_index,
                    });
                }
                if scalars.len() + 1 > prepose::format::MAX_SCALAR_TRACKS {
                    return Err(BridgeError::TooManyScalarTracks {
                        clip: clip_index,
                        count: scalars.len() + 1,
                        max: prepose::format::MAX_SCALAR_TRACKS,
                    });
                }
                let track = build_scalar_track(
                    clip_index,
                    ch_idx,
                    &channel.timestamps,
                    rows,
                    expected_rows,
                    raw_interp,
                    config.clock_check,
                    &mut diagnostics,
                )?;
                scalars.push(RawScalarTrack {
                    values: track,
                    error_tolerance: None,
                    per_interval_step: None,
                });
                scalar_bindings.push(ScalarChannelBinding::MorphWeight {
                    instance: *instance,
                    target_index: *target_index,
                });
            }
            (
                AnimationTarget::MeshInstanceMorphWeights(instance),
                AnimationValues::MorphWeights {
                    target_count,
                    values,
                },
            ) => {
                let morph_count = validate_morph_instance(scene, clip_index, ch_idx, *instance)?;
                if *target_count == 0
                    || *target_count != morph_count
                    || expected_rows.checked_mul(*target_count) != Some(values.len())
                {
                    return Err(BridgeError::TargetValueMismatch {
                        clip: clip_index,
                        channel: ch_idx,
                        detail: "morph weight target_count or payload length disagrees with mesh morph targets",
                    });
                }
                if scalars.len().saturating_add(*target_count) > prepose::format::MAX_SCALAR_TRACKS
                {
                    return Err(BridgeError::TooManyScalarTracks {
                        clip: clip_index,
                        count: scalars.len().saturating_add(*target_count),
                        max: prepose::format::MAX_SCALAR_TRACKS,
                    });
                }
                for lane in 0..*target_count {
                    let target_index =
                        u32::try_from(lane).map_err(|_| BridgeError::TargetValueMismatch {
                            clip: clip_index,
                            channel: ch_idx,
                            detail: "morph target index exceeds u32",
                        })?;
                    if !seen_morphs.insert((instance.index(), target_index)) {
                        return Err(BridgeError::DuplicateMorphTarget {
                            clip: clip_index,
                            instance: *instance,
                            target_index,
                        });
                    }
                    let lane_rows: Vec<f32> = (0..expected_rows)
                        .map(|row| values[row * target_count + lane])
                        .collect();
                    let track = build_scalar_track(
                        clip_index,
                        ch_idx,
                        &channel.timestamps,
                        &lane_rows,
                        expected_rows,
                        raw_interp,
                        config.clock_check,
                        &mut diagnostics,
                    )?;
                    scalars.push(RawScalarTrack {
                        values: track,
                        error_tolerance: None,
                        per_interval_step: None,
                    });
                    scalar_bindings.push(ScalarChannelBinding::MorphWeight {
                        instance: *instance,
                        target_index,
                    });
                }
            }
            (
                AnimationTarget::NodeTranslation(_)
                | AnimationTarget::NodeRotation(_)
                | AnimationTarget::NodeScale(_)
                | AnimationTarget::MeshInstanceMorphWeights(_)
                | AnimationTarget::SparseMorphWeight { .. },
                _,
            ) => {
                return Err(BridgeError::TargetValueMismatch {
                    clip: clip_index,
                    channel: ch_idx,
                    detail: "channel value payload variant does not match target",
                });
            }
            (target, _) => {
                return Err(BridgeError::UnsupportedTarget {
                    clip: clip_index,
                    channel: ch_idx,
                    target: format!("{target:?}"),
                });
            }
        }
    }

    let mut raw = RawClip {
        sample_rate_num: config.sample_rate_num,
        sample_rate_den: config.sample_rate_den,
        duration_sec: Some(clip.duration),
        looping: config.looping,
        default_pose_source: config.default_pose_source,
        additive_mode: AdditiveMode::None,
        additive_base: None,
        joints,
        root_motion: None,
        scalars,
    };

    apply_root_motion_policy(scene, skeleton, clip_index, clip.duration, config, &mut raw)?;

    Ok(ExtractedClip {
        clip_index,
        name: clip.name.clone(),
        duration_sec: clip.duration,
        source_index: clip.source_index,
        unique_source_name: clip.unique_source_name.clone(),
        raw,
        scalar_bindings,
        markers: clip.markers.clone(),
        diagnostics,
    })
}

fn lookup_joint(
    skeleton: &ExtractedSkeleton,
    clip: usize,
    channel: usize,
    node: NodeId,
) -> Result<u16, BridgeError> {
    skeleton.joint_of(node).ok_or(BridgeError::UnmappedNode {
        clip,
        channel,
        node,
    })
}

fn validate_morph_instance(
    scene: &Scene,
    clip: usize,
    channel: usize,
    instance: MeshInstanceId,
) -> Result<usize, BridgeError> {
    let mesh_inst =
        scene
            .mesh_instances
            .get(instance.index())
            .ok_or(BridgeError::InvalidMorphBinding {
                clip,
                channel,
                instance,
                detail: "mesh instance ID out of bounds",
            })?;
    let mesh =
        scene
            .meshes
            .get(mesh_inst.mesh.index())
            .ok_or(BridgeError::InvalidMorphBinding {
                clip,
                channel,
                instance,
                detail: "mesh instance references missing logical mesh",
            })?;
    Ok(mesh.morph_targets.len())
}

fn cooked_last_grid_time(
    clip: usize,
    duration_sec: f64,
    config: &ClipExtractConfig,
) -> Result<f64, BridgeError> {
    let last_frame = (duration_sec * f64::from(config.sample_rate_num)
        / f64::from(config.sample_rate_den))
    .round();
    let max_frames = prepose::ValidationLimits::default().max_frames;
    if !last_frame.is_finite() || last_frame < 0.0 || last_frame >= max_frames as f64 {
        return Err(BridgeError::InvalidClipDuration {
            clip,
            duration: duration_sec,
        });
    }
    Ok((last_frame * f64::from(config.sample_rate_den)) / f64::from(config.sample_rate_num))
}

fn validate_timestamps_f64(
    clip: usize,
    channel: usize,
    clip_duration: f64,
    timestamps: &[f64],
) -> Result<(), BridgeError> {
    if timestamps.is_empty() {
        return Err(BridgeError::InvalidTimestamps {
            clip,
            channel,
            detail: "channel has no timestamps",
        });
    }
    for &t in timestamps {
        if !t.is_finite() || t < 0.0 {
            return Err(BridgeError::InvalidTimestamps {
                clip,
                channel,
                detail: "timestamp must be finite and nonnegative",
            });
        }
        if t > clip_duration {
            return Err(BridgeError::InvalidTimestamps {
                clip,
                channel,
                detail: "timestamp exceeds declared clip duration",
            });
        }
    }
    if timestamps.windows(2).any(|w| w[0] >= w[1]) {
        return Err(BridgeError::InvalidTimestamps {
            clip,
            channel,
            detail: "timestamps are not strictly increasing in f64",
        });
    }
    Ok(())
}

fn check_extrapolation(
    clip_index: usize,
    channel_index: usize,
    clip: &AnimationClip,
    last_grid_time: f64,
    channel: &AnimationChannel,
    policy: ExtrapolationPolicy,
) -> Result<(), BridgeError> {
    if channel.extrapolation == AnimationExtrapolation::Clamp {
        return Ok(());
    }
    match policy {
        ExtrapolationPolicy::ClampOnly => Err(BridgeError::UnsupportedExtrapolation {
            clip: clip_index,
            channel: channel_index,
            extrapolation: channel.extrapolation,
        }),
        ExtrapolationPolicy::StrictActiveRange => {
            let first = channel.timestamps[0];
            let last = *channel.timestamps.last().expect("nonempty timestamps");
            // Require keys to span both `[0, clip.duration]` and the actual cooked sample grid end.
            let required_end = clip.duration.max(last_grid_time);
            if first == 0.0 && last >= required_end {
                Ok(())
            } else {
                Err(BridgeError::UnsupportedExtrapolation {
                    clip: clip_index,
                    channel: channel_index,
                    extrapolation: channel.extrapolation,
                })
            }
        }
    }
}

fn map_interpolation(
    clip: usize,
    channel: usize,
    interp: AnimationInterpolation,
    is_rotation: bool,
) -> Result<RawInterpolation, BridgeError> {
    match interp {
        AnimationInterpolation::Step => Ok(RawInterpolation::Step),
        AnimationInterpolation::Linear => Ok(RawInterpolation::Linear),
        AnimationInterpolation::Slerp => {
            if is_rotation {
                Ok(RawInterpolation::Linear)
            } else {
                Err(BridgeError::UnsupportedInterpolation {
                    clip,
                    channel,
                    interpolation: interp,
                })
            }
        }
        AnimationInterpolation::CubicSpline => Ok(RawInterpolation::CubicSpline),
        AnimationInterpolation::Bezier => {
            Err(BridgeError::UnloweredBezierChannel { clip, channel })
        }
        other => Err(BridgeError::UnsupportedInterpolation {
            clip,
            channel,
            interpolation: other,
        }),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_vec3_track(
    clip: usize,
    channel: usize,
    timestamps: &[f64],
    rows: &[[f32; 3]],
    expected_rows: usize,
    scale_factor: f64,
    interpolation: RawInterpolation,
    clock_check: ClockCheck,
    diagnostics: &mut Vec<ClipDiagnostic>,
) -> Result<RawKeyframeTrack<Vec3>, BridgeError> {
    if rows.len() != expected_rows {
        return Err(BridgeError::TargetValueMismatch {
            clip,
            channel,
            detail: "vec3 sample count does not match timestamps * stride",
        });
    }
    let scale_row = |idx: usize, row: &[f32; 3]| -> Result<Vec3, BridgeError> {
        if !row.iter().all(|v| v.is_finite()) {
            return Err(BridgeError::NonFiniteSample {
                clip,
                channel,
                sample: idx,
            });
        }
        let v = if scale_factor == 1.0 {
            Vec3::from_array(*row)
        } else {
            Vec3::from_array(row.map(|c| (f64::from(c) * scale_factor) as f32))
        };
        if !v.is_finite() {
            return Err(BridgeError::NonFiniteSample {
                clip,
                channel,
                sample: idx,
            });
        }
        Ok(v)
    };
    if interpolation == RawInterpolation::CubicSpline {
        let mut in_t = Vec::with_capacity(timestamps.len());
        let mut vals = Vec::with_capacity(timestamps.len());
        let mut out_t = Vec::with_capacity(timestamps.len());
        for (key_idx, chunk) in rows.as_chunks::<3>().0.iter().enumerate() {
            let base = key_idx * 3;
            in_t.push(scale_row(base, &chunk[0])?);
            vals.push(scale_row(base + 1, &chunk[1])?);
            out_t.push(scale_row(base + 2, &chunk[2])?);
        }
        let (times_sec, values, in_tangents, out_tangents) = filter_clock_cubic(
            clip,
            channel,
            timestamps,
            vals,
            in_t,
            out_t,
            clock_check,
            diagnostics,
        )?;
        Ok(RawKeyframeTrack::Sparse {
            times_sec,
            values,
            in_tangents: Some(in_tangents),
            out_tangents: Some(out_tangents),
            interpolation,
        })
    } else {
        let mut vals = Vec::with_capacity(rows.len());
        for (idx, row) in rows.iter().enumerate() {
            vals.push(scale_row(idx, row)?);
        }
        let (times_sec, values) =
            filter_clock_linear(clip, channel, timestamps, vals, clock_check, diagnostics)?;
        Ok(RawKeyframeTrack::Sparse {
            times_sec,
            values,
            in_tangents: None,
            out_tangents: None,
            interpolation,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn build_scalar_track(
    clip: usize,
    channel: usize,
    timestamps: &[f64],
    rows: &[f32],
    expected_rows: usize,
    interpolation: RawInterpolation,
    clock_check: ClockCheck,
    diagnostics: &mut Vec<ClipDiagnostic>,
) -> Result<RawKeyframeTrack<f32>, BridgeError> {
    if rows.len() != expected_rows {
        return Err(BridgeError::TargetValueMismatch {
            clip,
            channel,
            detail: "scalar sample count does not match timestamps * stride",
        });
    }
    for (idx, &v) in rows.iter().enumerate() {
        if !v.is_finite() {
            return Err(BridgeError::NonFiniteSample {
                clip,
                channel,
                sample: idx,
            });
        }
    }
    if interpolation == RawInterpolation::CubicSpline {
        let mut in_t = Vec::with_capacity(timestamps.len());
        let mut vals = Vec::with_capacity(timestamps.len());
        let mut out_t = Vec::with_capacity(timestamps.len());
        for chunk in rows.as_chunks::<3>().0 {
            in_t.push(chunk[0]);
            vals.push(chunk[1]);
            out_t.push(chunk[2]);
        }
        let (times_sec, values, in_tangents, out_tangents) = filter_clock_cubic(
            clip,
            channel,
            timestamps,
            vals,
            in_t,
            out_t,
            clock_check,
            diagnostics,
        )?;
        Ok(RawKeyframeTrack::Sparse {
            times_sec,
            values,
            in_tangents: Some(in_tangents),
            out_tangents: Some(out_tangents),
            interpolation,
        })
    } else {
        let (times_sec, values) = filter_clock_linear(
            clip,
            channel,
            timestamps,
            rows.to_vec(),
            clock_check,
            diagnostics,
        )?;
        Ok(RawKeyframeTrack::Sparse {
            times_sec,
            values,
            in_tangents: None,
            out_tangents: None,
            interpolation,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn build_quat_track(
    clip: usize,
    channel: usize,
    timestamps: &[f64],
    rows: &[[f32; 4]],
    expected_rows: usize,
    source_interp: AnimationInterpolation,
    raw_interp: RawInterpolation,
    config: &ClipExtractConfig,
    diagnostics: &mut Vec<ClipDiagnostic>,
) -> Result<RawKeyframeTrack<Quat>, BridgeError> {
    if rows.len() != expected_rows {
        return Err(BridgeError::TargetValueMismatch {
            clip,
            channel,
            detail: "quaternion sample count does not match timestamps * stride",
        });
    }
    if raw_interp == RawInterpolation::CubicSpline {
        for (idx, row) in rows.iter().enumerate() {
            if !row.iter().all(|v| v.is_finite()) {
                return Err(BridgeError::NonFiniteSample {
                    clip,
                    channel,
                    sample: idx,
                });
            }
        }
        let mut in_t = Vec::with_capacity(timestamps.len());
        let mut vals = Vec::with_capacity(timestamps.len());
        let mut out_t = Vec::with_capacity(timestamps.len());
        for (key_idx, chunk) in rows.as_chunks::<3>().0.iter().enumerate() {
            let v = chunk[1];
            let len_sq = v.iter().map(|&c| f64::from(c) * f64::from(c)).sum::<f64>();
            if len_sq == 0.0 || !len_sq.is_finite() {
                return Err(BridgeError::InvalidQuaternion {
                    clip,
                    channel,
                    key: key_idx,
                });
            }
            in_t.push(Quat::from_array(chunk[0]));
            vals.push(Quat::from_array(v));
            out_t.push(Quat::from_array(chunk[2]));
        }
        let (times_sec, values, in_tangents, out_tangents) = filter_clock_cubic(
            clip,
            channel,
            timestamps,
            vals,
            in_t,
            out_t,
            config.clock_check,
            diagnostics,
        )?;
        return Ok(RawKeyframeTrack::Sparse {
            times_sec,
            values,
            in_tangents: Some(in_tangents),
            out_tangents: Some(out_tangents),
            interpolation: raw_interp,
        });
    }

    // Non-cubic rotation: match `baozi-eval`'s max-component-scaled normalization and sequential
    // dot product order so exact 180-degree arcs pick the exact same hemisphere, and propagate
    // cumulative sign flips across exact-orthogonal (`dot == 0`) keys.
    let mut quats64: Vec<[f64; 4]> = Vec::with_capacity(rows.len());
    let mut prev_raw_unit: Option<[f64; 4]> = None;
    let mut cumulative_flip = 1.0_f64;
    let mut renorm_count = 0usize;
    let mut flip_count = 0usize;

    for (key_idx, row) in rows.iter().enumerate() {
        if !row.iter().all(|v| v.is_finite()) {
            return Err(BridgeError::InvalidQuaternion {
                clip,
                channel,
                key: key_idx,
            });
        }
        let q = row.map(f64::from);
        let len_sq = quat_dot_seq(q, q);
        if len_sq == 0.0 || !len_sq.is_finite() {
            return Err(BridgeError::InvalidQuaternion {
                clip,
                channel,
                key: key_idx,
            });
        }
        if (len_sq - 1.0).abs() > UNIT_QUAT_TOL {
            match config.quaternion_policy {
                QuaternionPolicy::StrictUnit => {
                    return Err(BridgeError::NonUnitQuaternion {
                        clip,
                        channel,
                        key: key_idx,
                        length_sq: len_sq,
                    });
                }
                QuaternionPolicy::RenormalizeAndAlign => {
                    renorm_count += 1;
                }
            }
        }
        let raw_unit = unit_quat_baozi_eval(q).ok_or(BridgeError::InvalidQuaternion {
            clip,
            channel,
            key: key_idx,
        })?;
        if let Some(prev_raw) = prev_raw_unit
            && quat_dot_seq(prev_raw, raw_unit) < 0.0
        {
            cumulative_flip = -cumulative_flip;
        }
        let aligned = if cumulative_flip < 0.0 {
            flip_count += 1;
            raw_unit.map(|c| -c)
        } else {
            raw_unit
        };
        prev_raw_unit = Some(raw_unit);
        quats64.push(aligned);
    }

    if renorm_count > 0 {
        diagnostics.push(ClipDiagnostic {
            clip,
            kind: ClipDiagnosticKind::QuaternionRenormalized {
                channel,
                count: renorm_count,
            },
        });
    }
    if flip_count > 0 {
        diagnostics.push(ClipDiagnostic {
            clip,
            kind: ClipDiagnosticKind::HemisphereAligned {
                channel,
                count: flip_count,
            },
        });
    }

    // Apply target-clock filtering to the ORIGINAL source keys FIRST so SLERP subdivision helper
    // keys can never collide with or overwrite authored endpoints.
    let (src_times, mut src_quats) = filter_clock_linear(
        clip,
        channel,
        timestamps,
        quats64,
        config.clock_check,
        diagnostics,
    )?;
    if src_times.len() < timestamps.len() {
        for i in 1..src_quats.len() {
            if quat_dot_seq(src_quats[i - 1], src_quats[i]) < 0.0 {
                src_quats[i] = src_quats[i].map(|c| -c);
            }
        }
    }

    // For Linear/Slerp tracks (both use shortest spherical arc in glTF / baozi-eval), subdivide
    // large rotation arcs in f64 along the already-selected hemisphere, inserting helper keys
    // strictly inside free target-clock buckets between source endpoints.
    let (out_times, mut out_quats) = if matches!(
        source_interp,
        AnimationInterpolation::Linear | AnimationInterpolation::Slerp
    ) {
        if let Some(max_angle) = config
            .max_slerp_subdivision_angle_rad
            .filter(|a| a.is_finite() && *a > 0.0)
        {
            let mut times = Vec::with_capacity(src_times.len());
            let mut qs = Vec::with_capacity(src_quats.len());
            let mut inserted = 0usize;
            for i in 0..src_times.len() {
                times.push(src_times[i]);
                qs.push(Quat::from_array(src_quats[i].map(|c| c as f32)));
                if i + 1 < src_times.len() {
                    let a = src_quats[i];
                    let b = src_quats[i + 1];
                    let delta = core::array::from_fn(|k| b[k] - a[k]);
                    let chord_sq = quat_dot_seq(delta, delta);
                    let angle = 2.0 * (0.5 * sqrt_f64(chord_sq)).min(1.0).asin();
                    if angle > max_angle {
                        let steps = ((angle / max_angle).ceil() as usize).clamp(2, 256);
                        let t0 = src_times[i];
                        let t1 = src_times[i + 1];
                        let mut prev_bucket = clock_bucket(clip, channel, t0, config.clock_check)?;
                        let end_bucket = clock_bucket(clip, channel, t1, config.clock_check)?;
                        for s in 1..steps {
                            let u = s as f64 / steps as f64;
                            let tm = t0 + (t1 - t0) * u;
                            if tm <= *times.last().unwrap() || tm >= t1 {
                                continue;
                            }
                            if let (Some(pb), Some(eb)) = (prev_bucket, end_bucket) {
                                let mb = clock_bucket(clip, channel, tm, config.clock_check)?
                                    .expect("clock bucket");
                                if mb <= pb || mb >= eb {
                                    continue;
                                }
                                prev_bucket = Some(mb);
                            }
                            let qm = slerp_aligned_f64(a, b, u);
                            times.push(tm);
                            qs.push(Quat::from_array(qm.map(|c| c as f32)));
                            inserted += 1;
                        }
                    }
                }
            }
            if inserted > 0 {
                diagnostics.push(ClipDiagnostic {
                    clip,
                    kind: ClipDiagnosticKind::SlerpSubdivided {
                        channel,
                        inserted_keys: inserted,
                    },
                });
            }
            (times, qs)
        } else {
            (
                src_times,
                src_quats
                    .iter()
                    .map(|q| Quat::from_array(q.map(|c| c as f32)))
                    .collect(),
            )
        }
    } else {
        (
            src_times,
            src_quats
                .iter()
                .map(|q| Quat::from_array(q.map(|c| c as f32)))
                .collect(),
        )
    };

    // Final post-narrowing dot check on narrowed f32 quaternions.
    for i in 1..out_quats.len() {
        let prev = out_quats[i - 1].to_array().map(f64::from);
        let cur = out_quats[i].to_array().map(f64::from);
        if quat_dot_seq(prev, cur) < 0.0 {
            out_quats[i] = -out_quats[i];
        }
    }

    Ok(RawKeyframeTrack::Sparse {
        times_sec: out_times,
        values: out_quats,
        in_tangents: None,
        out_tangents: None,
        interpolation: raw_interp,
    })
}

fn clock_bucket(
    clip: usize,
    channel: usize,
    t: f64,
    check: ClockCheck,
) -> Result<Option<u64>, BridgeError> {
    match check {
        ClockCheck::F64Strict => Ok(None),
        ClockCheck::F32Strict { .. } => {
            let narrowed = t as f32;
            if !narrowed.is_finite() {
                return Err(BridgeError::InvalidTimestamps {
                    clip,
                    channel,
                    detail: "timestamp overflows f32 seconds",
                });
            }
            // Canonicalize `-0.0` to `+0.0` so negative zero does not get bit pattern 0x8000_0000.
            let canonical = if narrowed == 0.0 { 0.0_f32 } else { narrowed };
            Ok(Some(u64::from(canonical.to_bits())))
        }
        ClockCheck::NanosecondStrict { .. } => {
            let ns = (t * 1e9).round();
            if !ns.is_finite() || ns < 0.0 || ns >= u64::MAX as f64 {
                return Err(BridgeError::InvalidTimestamps {
                    clip,
                    channel,
                    detail: "timestamp overflows nanosecond clock",
                });
            }
            Ok(Some(ns as u64))
        }
    }
}

fn collapse_enabled(check: ClockCheck) -> bool {
    match check {
        ClockCheck::F64Strict => false,
        ClockCheck::F32Strict {
            collapse_collisions,
        }
        | ClockCheck::NanosecondStrict {
            collapse_collisions,
        } => collapse_collisions,
    }
}

fn filter_clock_linear<T>(
    clip: usize,
    channel: usize,
    times: &[f64],
    values: Vec<T>,
    check: ClockCheck,
    diagnostics: &mut Vec<ClipDiagnostic>,
) -> Result<(Vec<f64>, Vec<T>), BridgeError> {
    if matches!(check, ClockCheck::F64Strict) {
        return Ok((times.to_vec(), values));
    }
    let collapse = collapse_enabled(check);
    let mut out_t: Vec<f64> = Vec::with_capacity(times.len());
    let mut out_v: Vec<T> = Vec::with_capacity(values.len());
    let mut last_bucket: Option<u64> = None;
    let mut removed = 0usize;

    for (&t, v) in times.iter().zip(values) {
        let bucket = clock_bucket(clip, channel, t, check)?.expect("clock bucket");
        if let Some(prev) = last_bucket
            && bucket <= prev
        {
            if !collapse {
                return Err(BridgeError::InvalidTimestamps {
                    clip,
                    channel,
                    detail: "timestamps collide under target clock resolution",
                });
            }
            *out_t.last_mut().expect("nonempty") = t;
            *out_v.last_mut().expect("nonempty") = v;
            removed += 1;
            continue;
        }
        last_bucket = Some(bucket);
        out_t.push(t);
        out_v.push(v);
    }

    if removed > 0 {
        diagnostics.push(ClipDiagnostic {
            clip,
            kind: ClipDiagnosticKind::ClockCollisionsCollapsed { channel, removed },
        });
    }
    Ok((out_t, out_v))
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn filter_clock_cubic<T>(
    clip: usize,
    channel: usize,
    times: &[f64],
    values: Vec<T>,
    in_tangents: Vec<T>,
    out_tangents: Vec<T>,
    check: ClockCheck,
    diagnostics: &mut Vec<ClipDiagnostic>,
) -> Result<(Vec<f64>, Vec<T>, Vec<T>, Vec<T>), BridgeError> {
    if matches!(check, ClockCheck::F64Strict) {
        return Ok((times.to_vec(), values, in_tangents, out_tangents));
    }
    let collapse = collapse_enabled(check);
    let mut out_t = Vec::with_capacity(times.len());
    let mut out_v = Vec::with_capacity(values.len());
    let mut out_in = Vec::with_capacity(in_tangents.len());
    let mut out_out = Vec::with_capacity(out_tangents.len());
    let mut last_bucket: Option<u64> = None;
    let mut removed = 0usize;

    for (((&t, v), it), ot) in times.iter().zip(values).zip(in_tangents).zip(out_tangents) {
        let bucket = clock_bucket(clip, channel, t, check)?.expect("clock bucket");
        if let Some(prev) = last_bucket
            && bucket <= prev
        {
            if !collapse {
                return Err(BridgeError::InvalidTimestamps {
                    clip,
                    channel,
                    detail: "cubic timestamps collide under target clock resolution",
                });
            }
            *out_t.last_mut().expect("nonempty") = t;
            *out_v.last_mut().expect("nonempty") = v;
            *out_in.last_mut().expect("nonempty") = it;
            *out_out.last_mut().expect("nonempty") = ot;
            removed += 1;
            continue;
        }
        last_bucket = Some(bucket);
        out_t.push(t);
        out_v.push(v);
        out_in.push(it);
        out_out.push(ot);
    }

    if removed > 0 {
        diagnostics.push(ClipDiagnostic {
            clip,
            kind: ClipDiagnosticKind::ClockCollisionsCollapsed { channel, removed },
        });
    }
    Ok((out_t, out_v, out_in, out_out))
}

fn apply_root_motion_policy(
    scene: &Scene,
    skeleton: &ExtractedSkeleton,
    clip_index: usize,
    duration_sec: f64,
    config: &ClipExtractConfig,
    raw: &mut RawClip,
) -> Result<(), BridgeError> {
    let RootMotionPolicy::ExtractFromJoint {
        joint: selector,
        up_axis,
        extract_horizontal_translation,
        extract_vertical_translation,
        extract_yaw,
        strip_from_joint,
    } = config.root_motion
    else {
        return Ok(());
    };

    let up64 = up_axis.to_array().map(f64::from);
    let up_len = sqrt_f64(up64[0] * up64[0] + up64[1] * up64[1] + up64[2] * up64[2]);
    if !up_len.is_finite() || up_len < 1e-6 {
        return Err(BridgeError::InvalidRootMotionConfig {
            clip: clip_index,
            detail: "up_axis must be finite and nonzero",
        });
    }
    let up = up64.map(|c| c / up_len);

    let joint =
        match selector {
            RootJointSelector::JointIndex(idx) => {
                if (idx as usize) >= skeleton.len() {
                    return Err(BridgeError::InvalidRootMotionConfig {
                        clip: clip_index,
                        detail: "root motion joint index out of bounds",
                    });
                }
                idx
            }
            RootJointSelector::Node(node) => {
                skeleton
                    .joint_of(node)
                    .ok_or(BridgeError::InvalidRootMotionConfig {
                        clip: clip_index,
                        detail: "root motion node not found in skeleton",
                    })?
            }
            RootJointSelector::VrmHips => skeleton.humanoid_joint(scene, "hips").ok_or(
                BridgeError::InvalidRootMotionConfig {
                    clip: clip_index,
                    detail: "VRM hips bone not found for root motion extraction",
                },
            )?,
        };

    let last_frame_f64 = (duration_sec * f64::from(config.sample_rate_num)
        / f64::from(config.sample_rate_den))
    .round();
    let max_frames = prepose::ValidationLimits::default().max_frames;
    if !last_frame_f64.is_finite() || last_frame_f64 < 0.0 || last_frame_f64 >= max_frames as f64 {
        return Err(BridgeError::InvalidClipDuration {
            clip: clip_index,
            duration: duration_sec,
        });
    }
    let num_frames = last_frame_f64 as usize + 1;
    let fallback_pose = match raw.default_pose_source {
        DefaultPoseSource::SkeletonBindPose => skeleton.raw.rest_pose[joint as usize],
        _ => prepose::Transform::IDENTITY,
    };
    let joint_track = &raw.joints[joint as usize];

    let is_step_track = |is_step: bool| is_step;
    let trans_step = joint_track.translation.as_ref().map(|tr| {
        matches!(
            tr,
            RawKeyframeTrack::Sparse {
                interpolation: RawInterpolation::Step,
                ..
            }
        )
    });
    let rot_step = joint_track.rotation.as_ref().map(|rt| {
        matches!(
            rt,
            RawKeyframeTrack::Sparse {
                interpolation: RawInterpolation::Step,
                ..
            }
        )
    });
    let extract_any_trans = extract_horizontal_translation || extract_vertical_translation;
    let active_trans_step = extract_any_trans.then_some(trans_step).flatten();
    let active_rot_step = extract_yaw.then_some(rot_step).flatten();
    let step = match (active_trans_step, active_rot_step) {
        (Some(ts), Some(rs)) if ts != rs => {
            return Err(BridgeError::MixedRootMotionInterpolation {
                clip: clip_index,
                joint,
            });
        }
        (Some(ts), _) => is_step_track(ts),
        (None, Some(rs)) => is_step_track(rs),
        (None, None) => false,
    };

    let mut grid_times = Vec::with_capacity(num_frames);
    let mut rm_trans = Vec::with_capacity(num_frames);
    let mut rm_rots = Vec::with_capacity(num_frames);
    let mut res_trans = Vec::with_capacity(num_frames);
    let mut res_rots = Vec::with_capacity(num_frames);
    let mut prev_rm_rot: Option<[f64; 4]> = None;
    let mut prev_res_rot: Option<[f64; 4]> = None;

    for frame in 0..num_frames {
        let time =
            (frame as f64 * f64::from(config.sample_rate_den)) / f64::from(config.sample_rate_num);
        grid_times.push(time);
        let t_orig = match &joint_track.translation {
            Some(tr) => sample_vec3_track(tr, frame, time),
            None => fallback_pose.translation.to_array().map(f64::from),
        };
        let r_orig = match &joint_track.rotation {
            Some(rt) => sample_quat_track(rt, clip_index, joint, frame, time)?,
            None => fallback_pose.rotation.to_array().map(f64::from),
        };

        let vertical_proj = t_orig[0] * up[0] + t_orig[1] * up[1] + t_orig[2] * up[2];
        let t_vert = up.map(|u| u * vertical_proj);
        let t_horiz = [
            t_orig[0] - t_vert[0],
            t_orig[1] - t_vert[1],
            t_orig[2] - t_vert[2],
        ];
        let mut t_rm = [0.0_f64; 3];
        if extract_horizontal_translation {
            for k in 0..3 {
                t_rm[k] += t_horiz[k];
            }
        }
        if extract_vertical_translation {
            for k in 0..3 {
                t_rm[k] += t_vert[k];
            }
        }

        let mut r_rm = if extract_yaw {
            extract_twist_around_axis(r_orig, up)
        } else {
            [0.0, 0.0, 0.0, 1.0]
        };
        if let Some(prev) = prev_rm_rot
            && quat_dot_seq(prev, r_rm) < 0.0
        {
            r_rm = r_rm.map(|c| -c);
        }
        prev_rm_rot = Some(r_rm);

        // Residual so (t_rm, r_rm) * (t_res, r_res) == (t_orig, r_orig).
        let r_rm_inv = [-r_rm[0], -r_rm[1], -r_rm[2], r_rm[3]];
        let mut r_res = quat_mul_f64(r_rm_inv, r_orig);
        r_res = unit_quat_baozi_eval(r_res).ok_or(BridgeError::DegenerateRootMotionSample {
            clip: clip_index,
            joint,
            frame,
            detail: "residual rotation became degenerate",
        })?;
        if let Some(prev) = prev_res_rot
            && quat_dot_seq(prev, r_res) < 0.0
        {
            r_res = r_res.map(|c| -c);
        }
        prev_res_rot = Some(r_res);

        let diff = [
            t_orig[0] - t_rm[0],
            t_orig[1] - t_rm[1],
            t_orig[2] - t_rm[2],
        ];
        let t_res = quat_rotate_vec3_f64(r_rm_inv, diff);

        let rm_t_f32 = Vec3::from_array(t_rm.map(|c| c as f32));
        let res_t_f32 = Vec3::from_array(t_res.map(|c| c as f32));
        if !rm_t_f32.is_finite() || !res_t_f32.is_finite() {
            return Err(BridgeError::DegenerateRootMotionSample {
                clip: clip_index,
                joint,
                frame,
                detail: "root or residual translation overflowed finite f32",
            });
        }
        rm_trans.push(rm_t_f32);
        rm_rots.push(Quat::from_array(r_rm.map(|c| c as f32)));
        res_trans.push(res_t_f32);
        res_rots.push(Quat::from_array(r_res.map(|c| c as f32)));
    }

    raw.root_motion = Some(RawRootMotion {
        translations: RawKeyframeTrack::Uniform(rm_trans),
        rotations: RawKeyframeTrack::Uniform(rm_rots),
        step,
        cycle_override: None,
    });

    if strip_from_joint {
        let jt = &mut raw.joints[joint as usize];
        if extract_any_trans || extract_yaw {
            let res_trans_step =
                trans_step == Some(true) && (!extract_yaw || rot_step != Some(false));
            jt.translation = Some(if res_trans_step {
                RawKeyframeTrack::Sparse {
                    times_sec: grid_times.clone(),
                    values: res_trans,
                    in_tangents: None,
                    out_tangents: None,
                    interpolation: RawInterpolation::Step,
                }
            } else {
                RawKeyframeTrack::Uniform(res_trans)
            });
        }
        if extract_yaw {
            let res_rot_step = rot_step == Some(true);
            jt.rotation = Some(if res_rot_step {
                RawKeyframeTrack::Sparse {
                    times_sec: grid_times,
                    values: res_rots,
                    in_tangents: None,
                    out_tangents: None,
                    interpolation: RawInterpolation::Step,
                }
            } else {
                RawKeyframeTrack::Uniform(res_rots)
            });
        }
    }

    Ok(())
}

fn sample_vec3_track(track: &RawKeyframeTrack<Vec3>, frame: usize, time: f64) -> [f64; 3] {
    match track {
        RawKeyframeTrack::Uniform(v) => v
            .get(frame)
            .or_else(|| v.last())
            .copied()
            .unwrap_or(Vec3::ZERO)
            .to_array()
            .map(f64::from),
        RawKeyframeTrack::Sparse {
            times_sec,
            values,
            in_tangents,
            out_tangents,
            interpolation,
        } => {
            let i = times_sec.partition_point(|&t| t <= time).saturating_sub(1);
            let a = values[i].to_array().map(f64::from);
            if time <= times_sec[i]
                || i + 1 == values.len()
                || *interpolation == RawInterpolation::Step
            {
                return a;
            }
            let b = values[i + 1].to_array().map(f64::from);
            let dt = times_sec[i + 1] - times_sec[i];
            let u = (time - times_sec[i]) / dt;
            if *interpolation == RawInterpolation::CubicSpline {
                let left = out_tangents.as_ref().unwrap()[i].to_array().map(f64::from);
                let right = in_tangents.as_ref().unwrap()[i + 1]
                    .to_array()
                    .map(f64::from);
                let u2 = u * u;
                let u3 = u2 * u;
                core::array::from_fn(|k| {
                    (2.0 * u3 - 3.0 * u2 + 1.0) * a[k]
                        + (u3 - 2.0 * u2 + u) * dt * left[k]
                        + (-2.0 * u3 + 3.0 * u2) * b[k]
                        + (u3 - u2) * dt * right[k]
                })
            } else {
                core::array::from_fn(|k| (1.0 - u) * a[k] + u * b[k])
            }
        }
    }
}

fn sample_quat_track(
    track: &RawKeyframeTrack<Quat>,
    clip: usize,
    joint: u16,
    frame: usize,
    time: f64,
) -> Result<[f64; 4], BridgeError> {
    let raw = match track {
        RawKeyframeTrack::Uniform(v) => v
            .get(frame)
            .or_else(|| v.last())
            .copied()
            .unwrap_or(Quat::IDENTITY)
            .to_array()
            .map(f64::from),
        RawKeyframeTrack::Sparse {
            times_sec,
            values,
            in_tangents,
            out_tangents,
            interpolation,
        } => {
            let i = times_sec.partition_point(|&t| t <= time).saturating_sub(1);
            let a = values[i].to_array().map(f64::from);
            if time <= times_sec[i]
                || i + 1 == values.len()
                || *interpolation == RawInterpolation::Step
            {
                a
            } else {
                let b = values[i + 1].to_array().map(f64::from);
                let dt = times_sec[i + 1] - times_sec[i];
                let u = (time - times_sec[i]) / dt;
                if *interpolation == RawInterpolation::CubicSpline {
                    let left = out_tangents.as_ref().unwrap()[i].to_array().map(f64::from);
                    let right = in_tangents.as_ref().unwrap()[i + 1]
                        .to_array()
                        .map(f64::from);
                    let u2 = u * u;
                    let u3 = u2 * u;
                    core::array::from_fn(|k| {
                        (2.0 * u3 - 3.0 * u2 + 1.0) * a[k]
                            + (u3 - 2.0 * u2 + u) * dt * left[k]
                            + (-2.0 * u3 + 3.0 * u2) * b[k]
                            + (u3 - u2) * dt * right[k]
                    })
                } else {
                    let ua =
                        unit_quat_baozi_eval(a).ok_or(BridgeError::DegenerateRootMotionSample {
                            clip,
                            joint,
                            frame,
                            detail: "zero or non-finite rotation key",
                        })?;
                    let mut ub =
                        unit_quat_baozi_eval(b).ok_or(BridgeError::DegenerateRootMotionSample {
                            clip,
                            joint,
                            frame,
                            detail: "zero or non-finite rotation key",
                        })?;
                    if quat_dot_seq(ua, ub) < 0.0 {
                        ub = ub.map(|c| -c);
                    }
                    slerp_aligned_f64(ua, ub, u)
                }
            }
        }
    };
    unit_quat_baozi_eval(raw).ok_or(BridgeError::DegenerateRootMotionSample {
        clip,
        joint,
        frame,
        detail: "interpolated rotation is zero or non-finite",
    })
}

/// Sequential left-to-right 4D dot product matching `baozi-eval`'s exact rounding order.
fn quat_dot_seq(a: [f64; 4], b: [f64; 4]) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Max-component-scaled quaternion normalization matching `baozi-eval::animation::unit_quaternion`.
fn unit_quat_baozi_eval(parts: [f64; 4]) -> Option<[f64; 4]> {
    if !parts.into_iter().all(f64::is_finite) {
        return None;
    }
    let largest = parts.into_iter().map(f64::abs).fold(0.0_f64, f64::max);
    if largest == 0.0 || !largest.is_finite() {
        return None;
    }
    let scaled = parts.map(|p| p / largest);
    let len = sqrt_f64(quat_dot_seq(scaled, scaled));
    if len == 0.0 || !len.is_finite() {
        return None;
    }
    Some(scaled.map(|p| p / len))
}

/// Chord-based `f64` SLERP along the already-selected hemisphere `(a, b)` matching `baozi-eval`.
fn slerp_aligned_f64(a: [f64; 4], b: [f64; 4], u: f64) -> [f64; 4] {
    let delta = core::array::from_fn(|k| b[k] - a[k]);
    let chord_sq = quat_dot_seq(delta, delta);
    if chord_sq == 0.0 {
        return a;
    }
    let angle = 2.0 * (0.5 * sqrt_f64(chord_sq)).min(1.0).asin();
    let sin_angle = angle.sin();
    if sin_angle.abs() < 1e-12 {
        let q = core::array::from_fn(|k| (1.0 - u) * a[k] + u * b[k]);
        return unit_quat_baozi_eval(q).unwrap_or(a);
    }
    let (sin_u, cos_u) = (u * angle).sin_cos();
    let sine_ratio = sin_u / sin_angle;
    let q =
        core::array::from_fn(|k| a[k] * cos_u + (delta[k] + a[k] * (0.5 * chord_sq)) * sine_ratio);
    unit_quat_baozi_eval(q).unwrap_or(a)
}

fn extract_twist_around_axis(q: [f64; 4], axis: [f64; 3]) -> [f64; 4] {
    let proj = q[0] * axis[0] + q[1] * axis[1] + q[2] * axis[2];
    let twist = [axis[0] * proj, axis[1] * proj, axis[2] * proj, q[3]];
    let len = sqrt_f64(quat_dot_seq(twist, twist));
    if len < 1e-12 || !len.is_finite() {
        [0.0, 0.0, 0.0, 1.0]
    } else {
        twist.map(|c| c / len)
    }
}

fn quat_mul_f64(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

fn quat_rotate_vec3_f64(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let qv = quat_mul_f64(q, [v[0], v[1], v[2], 0.0]);
    let res = quat_mul_f64(qv, [-q[0], -q[1], -q[2], q[3]]);
    [res[0], res[1], res[2]]
}
