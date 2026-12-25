//! Read-only inspection of authored assets before normalization or compression.
use super::*;
use error_metric::Point;
use prepose::NO_PARENT;

/// A potential authoring issue reported independently of cook errors.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum AssetDiagnosticKind {
    /// Successive uniform or linear rotation keys have negative dot product.
    HemisphereFlip,
    /// At least one scale axis is negative, even if two reflections cancel.
    NegativeScale,
    /// A non-root bind offset is at most one micrometer long.
    DegenerateBone,
    /// More than a quarter of the sampled clip repeats the final pose and curves.
    StaticTail {
        /// Number of redundant frames, excluding the first occurrence.
        frames: usize,
    },
    /// A root translation step exceeds the configured multiple of median speed.
    RootVelocitySpike {
        /// Speed over the authored interval ending at this key, in meters per second.
        speed: f64,
        /// Median speed over all valid intervals of this trajectory.
        median: f64,
    },
    /// Squared quaternion length differs from one by more than 0.0001 or is non-finite.
    NonUnitQuaternion,
}

/// One issue located in the original asset, before any cooker repairs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AssetDiagnostic {
    /// What was detected.
    pub kind: AssetDiagnosticKind,
    /// Zero-based joint, or `None` for independent root motion and clip-wide findings.
    pub joint: Option<usize>,
    /// Zero-based authored key, or `None` for bind transforms and clip-wide findings.
    pub key: Option<usize>,
}

/// Stable, input-ordered inspection results. No source values are modified.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AssetReport {
    /// Bind findings, joint tracks, independent trajectory, then clip-wide findings.
    pub diagnostics: Vec<AssetDiagnostic>,
}

fn keys<T>(track: &RawKeyframeTrack<T>) -> &[T] {
    match track {
        RawKeyframeTrack::Uniform(v) | RawKeyframeTrack::Sparse { values: v, .. } => v,
    }
}

impl AssetReport {
    fn push(&mut self, joint: Option<usize>, key: Option<usize>, kind: AssetDiagnosticKind) {
        self.diagnostics.push(AssetDiagnostic { kind, joint, key });
    }
    fn rotation(&mut self, joint: Option<usize>, key: Option<usize>, q: Quat) {
        let length_sq = math::quat_dot(q, q);
        if !length_sq.is_finite() || (length_sq - 1.0).abs() > 1e-4 {
            self.push(joint, key, AssetDiagnosticKind::NonUnitQuaternion);
        }
    }
    fn rotations(&mut self, joint: Option<usize>, track: &RawKeyframeTrack<Quat>, step: bool) {
        let linear = !step
            && matches!(
                track,
                RawKeyframeTrack::Uniform(_)
                    | RawKeyframeTrack::Sparse {
                        interpolation: RawInterpolation::Linear,
                        ..
                    }
            );
        let values = keys(track);
        for (i, &q) in values.iter().enumerate() {
            self.rotation(joint, Some(i), q);
            if linear && i > 0 && math::quat_dot(values[i - 1], q) < 0.0 {
                self.push(joint, Some(i), AssetDiagnosticKind::HemisphereFlip);
            }
        }
    }
    fn scale(&mut self, joint: usize, key: Option<usize>, scale: Vec3) {
        if scale.to_array().iter().any(|&v| v < 0.0) {
            self.push(Some(joint), key, AssetDiagnosticKind::NegativeScale);
        }
    }
    fn trajectory(
        &mut self,
        joint: Option<usize>,
        track: &RawKeyframeTrack<Vec3>,
        dt: f64,
        multiple: f64,
    ) {
        let mut steps = Vec::new();
        for (i, pair) in keys(track).windows(2).enumerate() {
            let seconds = match track {
                RawKeyframeTrack::Uniform(_) => dt,
                RawKeyframeTrack::Sparse { times_sec, .. } => {
                    let Some(&end) = times_sec.get(i + 1) else {
                        break;
                    };
                    end - times_sec[i]
                }
            };
            if !pair[0].is_finite()
                || !pair[1].is_finite()
                || !seconds.is_finite()
                || seconds <= 0.0
            {
                continue;
            }
            let speed = (Point::from(pair[1]) - Point::from(pair[0])).norm() / seconds;
            if speed.is_finite() {
                steps.push((i + 1, speed));
            }
        }
        if steps.is_empty() {
            return;
        }
        let mut speeds: Vec<_> = steps.iter().map(|&(_, s)| s).collect();
        speeds.sort_unstable_by(f64::total_cmp);
        let mid = speeds.len() / 2;
        let median = if speeds.len() % 2 == 0 {
            speeds[mid - 1] * 0.5 + speeds[mid] * 0.5
        } else {
            speeds[mid]
        };
        for (key, speed) in steps {
            if speed > median * multiple {
                self.push(
                    joint,
                    Some(key),
                    AssetDiagnosticKind::RootVelocitySpike { speed, median },
                );
            }
        }
    }
}

/// Inspect bind transforms and authored channels using a six-times-median spike threshold.
///
/// This is a best-effort health check, independent of [`cook`]. Invalid grids skip
/// the static-tail check. All other findings remain available even on malformed input.
/// Use [`diagnose_clip_with_velocity_threshold`] to tune the spike threshold.
pub fn diagnose_clip(skeleton: &RawSkeleton, clip: &RawClip) -> AssetReport {
    diagnose_clip_with_velocity_threshold(skeleton, clip, 6.0)
}

/// Inspect an asset with a custom root-speed multiplier. A nonpositive or non-finite
/// multiplier disables speed checks. Sparse steps use authored timestamps. When
/// median speed is zero, every nonzero step qualifies. Without an independent
/// trajectory, each skeleton root's translation is inspected separately.
///
/// The static tail counts redundant frames on the uniform playback grid across
/// all transforms, independent root motion and scalar curves at `f32` precision.
/// Antipodal rotations compare equal except for additive joint half-turns, where
/// the authored hemisphere determines the direction at partial weight. Cubic and
/// STEP tracks preserve their authored signs during sampling.
pub fn diagnose_clip_with_velocity_threshold(
    skeleton: &RawSkeleton,
    clip: &RawClip,
    multiple: f64,
) -> AssetReport {
    let mut report = AssetReport::default();
    let root_joint = |j| skeleton.parents.get(j) == Some(&NO_PARENT);
    for (j, t) in skeleton.rest_pose.iter().enumerate() {
        report.rotation(Some(j), None, t.rotation);
        report.scale(j, None, t.scale);
        if skeleton.parents.get(j).is_some_and(|&p| p != NO_PARENT)
            && t.translation.is_finite()
            && math::vec3_length(t.translation) <= 1e-6
        {
            report.push(Some(j), None, AssetDiagnosticKind::DegenerateBone);
        }
    }
    let dt = f64::from(clip.sample_rate_den) / f64::from(clip.sample_rate_num);
    let check_speed = multiple > 0.0 && multiple.is_finite();
    for (j, track) in clip.joints.iter().enumerate() {
        if let Some(q) = &track.rotation {
            report.rotations(Some(j), q, false);
        }
        if let Some(s) = &track.scale {
            for (i, &v) in keys(s).iter().enumerate() {
                report.scale(j, Some(i), v);
            }
        }
        if check_speed && clip.root_motion.is_none() && root_joint(j) {
            if let Some(t) = &track.translation {
                report.trajectory(Some(j), t, dt, multiple);
            }
        }
    }
    if let Some(root) = &clip.root_motion {
        report.rotations(None, &root.rotations, root.step);
        if check_speed {
            report.trajectory(None, &root.translations, dt, multiple);
        }
    }
    if let Ok((n, frames)) = preprocess::static_tail(clip) {
        if frames > n / 4 {
            report.push(None, None, AssetDiagnosticKind::StaticTail { frames });
        }
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use AssetDiagnosticKind::*;
    use RawKeyframeTrack::{Sparse, Uniform};

    #[test]
    fn constant_sparse_rotation_repeats_at_playback_precision() {
        let clip = RawClip {
            joints: vec![RawJointTrack {
                rotation: Some(Sparse {
                    times_sec: vec![0., 1.],
                    values: vec![Quat::from_xyzw(0., 0., 0.6, 0.8); 2],
                    in_tangents: None,
                    out_tangents: None,
                    interpolation: RawInterpolation::Linear,
                }),
                ..Default::default()
            }],
            ..Default::default()
        };
        assert_eq!(preprocess::static_tail(&clip).unwrap(), (31, 30));
    }

    #[test]
    fn only_additive_half_turns_distinguish_antipodes() {
        for additive_mode in [
            AdditiveMode::None,
            AdditiveMode::LocalRightMul,
            AdditiveMode::MeshSpace,
        ] {
            for q in [Quat::from_xyzw(1., 0., 0., 0.), Quat::IDENTITY] {
                let clip = RawClip {
                    additive_mode,
                    joints: vec![RawJointTrack {
                        rotation: Some(Uniform(vec![q, -q])),
                        ..Default::default()
                    }],
                    ..Default::default()
                };
                let repeats = additive_mode == AdditiveMode::None || q.w != 0.;
                assert_eq!(
                    preprocess::static_tail(&clip).unwrap(),
                    (2, usize::from(repeats))
                );
            }
        }
    }

    #[test]
    fn signed_zero_changes_floored_scale_but_not_translation() {
        for axis in 0..3 {
            let mut negative = Vec3::ZERO;
            negative[axis] = -0.;
            let track = Uniform(vec![Vec3::ZERO, negative, Vec3::ZERO, negative]);
            let mut clip = RawClip {
                joints: vec![RawJointTrack {
                    translation: Some(track.clone()),
                    scale: Some(track),
                    ..Default::default()
                }],
                ..Default::default()
            };
            assert_eq!(preprocess::static_tail(&clip).unwrap(), (4, 0));
            clip.joints[0].scale = None;
            assert_eq!(preprocess::static_tail(&clip).unwrap(), (4, 3));
        }
    }

    #[test]
    fn extreme_finite_root_step_survives_subtraction_and_norm() {
        let mut report = AssetReport::default();
        let p = Vec3::X * f32::MAX;
        report.trajectory(None, &Uniform(vec![-p, -p, p, p]), 0.5, 6.);
        assert_eq!(
            report.diagnostics,
            [AssetDiagnostic {
                joint: None,
                key: Some(2),
                kind: RootVelocitySpike {
                    speed: 4. * f64::from(f32::MAX),
                    median: 0.
                },
            }]
        );
    }

    #[test]
    fn invalid_root_endpoints_do_not_lower_the_median() {
        for axis in 0..3 {
            let mut invalid = Vec3::ZERO;
            invalid[axis] = f32::NAN;
            let mut report = AssetReport::default();
            report.trajectory(
                None,
                &Uniform(vec![Vec3::ZERO, invalid, Vec3::ZERO, Vec3::X]),
                1.,
                6.,
            );
            assert!(report.diagnostics.is_empty());
        }
    }

    #[test]
    fn nan_axis_neither_hides_negative_scale_nor_implies_a_short_bone() {
        for axis in 0..3 {
            let mut offset = Vec3::ZERO;
            offset[axis] = f32::NAN;
            let mut scale = Vec3::ONE;
            scale[axis] = f32::NAN;
            scale[(axis + 1) % 3] = -1.;
            let sk = RawSkeleton {
                parents: vec![NO_PARENT, 0],
                rest_pose: vec![
                    Transform::IDENTITY,
                    Transform::new(offset, Quat::IDENTITY, scale),
                ],
                ..Default::default()
            };
            assert_eq!(
                diagnose_clip(&sk, &RawClip::default()).diagnostics,
                [AssetDiagnostic {
                    joint: Some(1),
                    key: None,
                    kind: NegativeScale,
                }]
            );
        }
    }

    #[test]
    fn locations_and_severity_use_unmodified_source_keys() {
        let q = Quat::from_xyzw(0., 0., 0., 2.);
        let sk = RawSkeleton {
            parents: vec![NO_PARENT, 0],
            rest_pose: vec![
                Transform::IDENTITY,
                Transform::new(Vec3::ZERO, q, -Vec3::ONE),
            ],
            ..Default::default()
        };
        let clip = RawClip {
            joints: vec![
                RawJointTrack::default(),
                RawJointTrack {
                    rotation: Some(Uniform(vec![Quat::IDENTITY, -q])),
                    scale: Some(Uniform(vec![Vec3::new(-1., -1., 1.)])),
                    ..Default::default()
                },
            ],
            root_motion: Some(RawRootMotion {
                rotations: Uniform(vec![Quat::IDENTITY]),
                translations: Uniform(
                    [0., 1., 2., 12., 13., 13., 13., 13.]
                        .map(|x| Vec3::X * x)
                        .to_vec(),
                ),
                step: false,
                cycle_override: None,
            }),
            ..Default::default()
        };
        let report = diagnose_clip(&sk, &clip);
        assert_eq!(
            report
                .diagnostics
                .iter()
                .map(|d| (d.joint, d.key, d.kind))
                .collect::<Vec<_>>(),
            vec![
                (Some(1), None, NonUnitQuaternion),
                (Some(1), None, NegativeScale),
                (Some(1), None, DegenerateBone),
                (Some(1), Some(1), NonUnitQuaternion),
                (Some(1), Some(1), HemisphereFlip),
                (Some(1), Some(0), NegativeScale),
                (
                    None,
                    Some(3),
                    RootVelocitySpike {
                        speed: 300.,
                        median: 30.
                    }
                ),
                (None, None, StaticTail { frames: 3 })
            ]
        );
        assert_eq!(
            diagnose_clip_with_velocity_threshold(&sk, &clip, 10.)
                .diagnostics
                .len(),
            7
        );
        assert_eq!(keys(clip.joints[1].rotation.as_ref().unwrap())[1], -q);
    }

    #[test]
    fn zero_median_and_exact_quarter_tail_on_skeleton_root() {
        let sk = RawSkeleton {
            parents: vec![NO_PARENT],
            rest_pose: vec![Transform::IDENTITY],
            ..Default::default()
        };
        let clip = RawClip {
            joints: vec![RawJointTrack {
                translation: Some(Uniform(vec![Vec3::ZERO, Vec3::ZERO, Vec3::X, Vec3::X])),
                ..Default::default()
            }],
            ..Default::default()
        };
        assert_eq!(
            diagnose_clip(&sk, &clip).diagnostics,
            [AssetDiagnostic {
                joint: Some(0),
                key: Some(2),
                kind: RootVelocitySpike {
                    speed: 30.,
                    median: 0.
                }
            }]
        );
        assert!(
            diagnose_clip_with_velocity_threshold(&sk, &clip, 0.)
                .diagnostics
                .is_empty()
        );
    }

    #[test]
    fn sparse_timing_step_cubic_signs_and_moving_scalars() {
        for interpolation in [
            RawInterpolation::Step,
            RawInterpolation::CubicSpline,
            RawInterpolation::Linear,
        ] {
            let tangents = (interpolation == RawInterpolation::CubicSpline)
                .then(|| vec![Quat::from_xyzw(0., 0., 0., 0.); 2]);
            let clip = RawClip {
                sample_rate_num: 1,
                root_motion: Some(RawRootMotion {
                    translations: Sparse {
                        times_sec: vec![0., 1., 11., 12.],
                        values: vec![Vec3::ZERO, Vec3::X, Vec3::X * 11., Vec3::X * 12.],
                        in_tangents: None,
                        out_tangents: None,
                        interpolation: RawInterpolation::Linear,
                    },
                    rotations: Sparse {
                        times_sec: vec![0., 1.],
                        values: vec![Quat::IDENTITY, -Quat::IDENTITY],
                        in_tangents: tangents.clone(),
                        out_tangents: tangents,
                        interpolation,
                    },
                    step: false,
                    cycle_override: None,
                }),
                scalars: vec![RawScalarTrack {
                    values: Uniform((0..24).map(|i| i as f32).collect()),
                    error_tolerance: None,
                    per_interval_step: None,
                }],
                ..Default::default()
            };
            let report = diagnose_clip(&RawSkeleton::default(), &clip);
            assert_eq!(
                report.diagnostics.len(),
                usize::from(interpolation == RawInterpolation::Linear)
            );
            if let Some(d) = report.diagnostics.first() {
                assert_eq!(d.kind, HemisphereFlip);
            }
        }
    }
}
