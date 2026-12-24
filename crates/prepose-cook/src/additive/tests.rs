use super::*;
use RawKeyframeTrack::Sparse;
use prepose::{AdditivePose, LocalPose, NO_PARENT, PoseBlender, SkeletonView};

const MODES: [AdditiveMode; 2] = [AdditiveMode::LocalRightMul, AdditiveMode::MeshSpace];

fn rig(parents: Vec<u16>) -> RawSkeleton {
    RawSkeleton {
        rest_pose: vec![Transform::IDENTITY; parents.len()],
        parents,
        ..Default::default()
    }
}

fn uniform<T: Copy>(channel: &Option<RawKeyframeTrack<T>>, f: usize) -> T {
    let Some(Uniform(keys)) = channel else {
        panic!("expected a uniform channel")
    };
    keys[f]
}

#[test]
fn authoring_inverts_runtime_on_rotated_scaled_hierarchies() {
    let mut sk = rig(vec![NO_PARENT, 0, 1, 0]);
    sk.rest_pose[1].translation = Vec3::Y;
    sk.rest_pose[2].rotation = Quat::from_rotation_y(0.4);
    let base = vec![
        Transform::new(
            Vec3::X,
            Quat::from_rotation_y(-0.8),
            Vec3::new(1.1, 0.7, 2.),
        ),
        Transform::new(Vec3::Z, Quat::from_rotation_x(1.2), Vec3::splat(1.2)),
        Transform::new(
            -Vec3::X,
            Quat::from_rotation_z(-0.5),
            Vec3::new(-1., 1., 1.),
        ),
        Transform::IDENTITY,
    ];
    let mut target = RawClip {
        default_pose_source: DefaultPoseSource::SkeletonBindPose,
        joints: vec![RawJointTrack::default(); 4],
        ..Default::default()
    };
    target.joints[0].rotation = Some(Uniform(vec![
        Quat::from_rotation_x(0.1),
        Quat::from_rotation_z(0.7),
    ]));
    target.joints[1].scale = Some(Uniform(vec![Vec3::new(0.4, 1., 1.2)]));
    target.joints[2].translation = Some(Uniform(vec![Vec3::new(0.3, -0.7, 0.1)]));
    let rest = LocalPose::from_transforms(&sk.rest_pose);
    let skeleton = SkeletonView {
        parents: &sk.parents,
        rest_pose: rest.as_ref(),
        skeleton_hash: 0,
    };
    for mode in MODES {
        let clip = compute_additive_clip(&sk, &RawAdditiveBase::Pose(base.clone()), &target, mode)
            .unwrap();
        assert_eq!(clip.additive_mode, mode);
        assert_eq!(clip.default_pose_source, DefaultPoseSource::Identity);
        assert!(matches!(clip.additive_base, Some(RawAdditiveBase::Pose(_))));
        for f in 0..2 {
            let deltas: Vec<_> = clip
                .joints
                .iter()
                .map(|j| {
                    Transform::new(
                        uniform(&j.translation, f),
                        uniform(&j.rotation, f),
                        uniform(&j.scale, f),
                    )
                })
                .collect();
            let delta = AdditivePose::from_local(LocalPose::from_transforms(&deltas));
            let mut result = LocalPose::from_transforms(&base);
            let cfg = Default::default();
            match mode {
                AdditiveMode::LocalRightMul => PoseBlender::apply_additive_local(
                    &mut result.as_mut(),
                    delta.as_ref(),
                    1.,
                    None,
                    None,
                    &cfg,
                ),
                AdditiveMode::MeshSpace => PoseBlender::apply_additive_mesh_space(
                    &skeleton,
                    &mut result.as_mut(),
                    delta.as_ref(),
                    1.,
                    None,
                    None,
                    &cfg,
                    &mut [Quat::IDENTITY; 4],
                ),
                _ => unreachable!(),
            }
            .unwrap();
            let mut expected = sk.rest_pose.clone();
            expected[0].rotation = uniform(&target.joints[0].rotation, f);
            expected[1].scale = uniform(&target.joints[1].scale, 0);
            expected[2].translation = uniform(&target.joints[2].translation, 0);
            for (j, x) in expected.iter().enumerate() {
                let y = result.as_ref().transform(j);
                assert!(math::vec3_length(x.translation - y.translation) < 1e-5);
                assert!(math::vec3_length(x.scale - y.scale) < 1e-5);
                let q = if math::quat_dot(x.rotation, y.rotation) < 0. {
                    -y.rotation
                } else {
                    y.rotation
                };
                let diff = x.rotation - q;
                assert!(math::quat_dot(diff, diff) < 1e-10);
            }
        }
        let report = cook(&sk, &clip, &CookConfig::default()).unwrap();
        assert_eq!(report.precision_outcome, PrecisionOutcome::Certified);
    }
}

fn humanoid(count: usize, animated: bool) -> (RawSkeleton, RawClip) {
    // Pelvis, spine, head, two arms, two legs and hand attachments.
    let mut parents = vec![
        NO_PARENT, 0, 1, 2, 3, 2, 5, 6, 7, 2, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19,
    ];
    parents.extend((parents.len()..count).map(|i| if i % 2 == 0 { 8 } else { 12 }));
    let mut sk = rig(parents);
    for (j, x) in sk.rest_pose.iter_mut().enumerate() {
        x.translation = match j {
            0 => Vec3::Y,
            1..=4 => Vec3::Y * 0.16,
            5..=8 => Vec3::X * 0.18,
            9..=12 => -Vec3::X * 0.18,
            13..=20 => -Vec3::Y * 0.25,
            _ => Vec3::Z * 0.05,
        };
    }
    let mut pose = sk.rest_pose.clone();
    pose[0].scale = Vec3::new(1.8, 1.5, 1.6);
    pose[1].rotation = Quat::from_rotation_y(0.23);
    pose[2].scale = Vec3::new(1.1, 0.95, 1.05);
    pose[5].translation = Vec3::X * 2.4;
    let base = if animated {
        let mut tracks: Vec<_> = pose
            .iter()
            .map(|x| RawJointTrack {
                translation: Some(Uniform(vec![x.translation])),
                rotation: Some(Uniform(vec![x.rotation])),
                scale: Some(Uniform(vec![x.scale])),
            })
            .collect();
        tracks[0].translation = Some(Sparse {
            times_sec: vec![0., 1.],
            values: vec![Vec3::Y, Vec3::Y + Vec3::Z],
            in_tangents: None,
            out_tangents: None,
            interpolation: RawInterpolation::Linear,
        });
        tracks[0].rotation = Some(Uniform(
            (0..33)
                .map(|i| Quat::from_rotation_y(0.02 * i as f32))
                .collect(),
        ));
        tracks[5].translation = Some(Uniform(
            (0..33).map(|i| Vec3::X * (1. + 0.05 * i as f32)).collect(),
        ));
        RawAdditiveBase::Tracks(tracks)
    } else {
        RawAdditiveBase::Pose(pose)
    };
    let mut clip = RawClip {
        additive_base: Some(base),
        joints: vec![RawJointTrack::default(); count],
        ..Default::default()
    };
    clip.joints[2].rotation = Some(Uniform(
        (0..33)
            .map(|i| Quat::from_rotation_z(0.17 * (i as f32 * 0.31).sin()))
            .collect(),
    ));
    (sk, clip)
}

#[test]
fn composed_humanoid_precision_and_parallel_parity() {
    #[cfg(feature = "rayon")]
    let pools = [1, 4].map(|threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    });
    for count in [24, 65] {
        for animated in [false, true] {
            let (sk, mut clip) = humanoid(count, animated);
            for mode in MODES {
                clip.additive_mode = mode;
                let config = CookConfig {
                    enable_frame_stripping: true,
                    ..Default::default()
                };
                let run = || cook(&sk, &clip, &config).unwrap();
                #[cfg(feature = "rayon")]
                let aware = {
                    let serial = pools[0].install(run);
                    let parallel = pools[1].install(run);
                    assert_eq!(serial.bytes, parallel.bytes);
                    assert_eq!(serial.max_bone_error_m, parallel.max_bone_error_m);
                    serial
                };
                #[cfg(not(feature = "rayon"))]
                let aware = run();
                assert_eq!(aware.precision_outcome, PrecisionOutcome::Certified);
                assert!(aware.max_normalized_error_ratio <= 1.);
                let mut naive = clip.clone();
                naive.additive_base = None;
                let without = cook(&sk, &naive, &config).unwrap();
                // Re-evaluate the same packed deltas on the same external base,
                // including inter-segment midpoints and both layer weights.
                let source = preprocess::prepare(&sk, &clip, &config).unwrap();
                let (composed, failures, _) = verify::certify(&source, without.bytes).unwrap();
                eprintln!(
                    "{count} {animated} {mode:?}: {} -> {} mm",
                    composed.max_bone_error_mm(),
                    aware.max_bone_error_mm()
                );
                assert!(composed.max_bone_error_m > 2. * aware.max_bone_error_m);
                assert!(failures.iter().any(|joints| joints.contains(&5)));
            }
        }
    }
}

#[test]
fn moving_base_matches_target_grid_and_retains_the_closing_probe() {
    let mut sk = rig(vec![NO_PARENT, 0]);
    sk.rest_pose[1].translation = Vec3::X;
    let base = RawAdditiveBase::Tracks(vec![
        RawJointTrack {
            translation: Some(Sparse {
                times_sec: vec![0., 1.],
                values: vec![Vec3::ZERO, Vec3::Z],
                in_tangents: None,
                out_tangents: None,
                interpolation: RawInterpolation::Linear,
            }),
            rotation: Some(Uniform(vec![Quat::IDENTITY, Quat::from_rotation_x(0.2)])),
            scale: Some(Sparse {
                times_sec: vec![0., 0.25],
                values: vec![Vec3::ONE, Vec3::splat(2.)],
                in_tangents: None,
                out_tangents: None,
                interpolation: RawInterpolation::Step,
            }),
        },
        RawJointTrack::default(),
    ]);
    let mut target = RawClip {
        sample_rate_num: 4,
        duration_sec: Some(0.5),
        looping: true,
        default_pose_source: DefaultPoseSource::SkeletonBindPose,
        joints: vec![RawJointTrack::default(); 2],
        ..Default::default()
    };
    target.joints[0].translation = Some(Uniform(vec![Vec3::ZERO, Vec3::X, Vec3::Z * 0.5]));
    target.joints[0].scale = Some(Uniform(vec![Vec3::ONE, Vec3::splat(2.)]));
    target.joints[0].rotation = Some(Uniform(vec![Quat::IDENTITY, Quat::from_rotation_x(0.2)]));
    let config = CookConfig {
        deduplicate_loop_end_frame: true,
        scale_inheritance: ScaleInheritance::IgnoreParentScale,
        ..Default::default()
    };
    for mode in MODES {
        let clip = compute_additive_clip(&sk, &base, &target, mode).unwrap();
        assert_eq!(
            uniform(&clip.joints[0].translation, 1),
            Vec3::X - Vec3::Z * 0.25
        );
        assert_eq!(uniform(&clip.joints[1].translation, 2), Vec3::ZERO);
        let src = preprocess::prepare(&sk, &clip, &config).unwrap();
        assert_eq!(src.n, 2);
        let samples = src.additive_base.as_ref().unwrap();
        assert_eq!(samples.pose(1)[0].scale, Vec3::ONE);
        assert_eq!(samples.pose(3)[0].scale, Vec3::splat(2.));
        assert_eq!(samples.pose(3)[0].translation, Vec3::Z * 0.375);
        assert_eq!(samples.pose(4)[0].translation, Vec3::Z * 0.5);
        let report = cook(&sk, &clip, &config).unwrap();
        assert!(report.diagnostics.contains(&CookDiagnostic::LoopEndRemoved));
        assert_eq!(report.precision_outcome, PrecisionOutcome::Certified);
    }
}

#[test]
fn rejects_missing_modes_and_invalid_bases() {
    let sk = rig(vec![NO_PARENT]);
    let mut clip = RawClip {
        joints: vec![RawJointTrack::default()],
        duration_sec: Some(0.),
        ..Default::default()
    };
    let base = RawAdditiveBase::Pose(sk.rest_pose.clone());
    assert!(matches!(
        compute_additive_clip(&sk, &base, &clip, AdditiveMode::None),
        Err(CookError::InvalidInput(_))
    ));
    clip.additive_base = Some(base);
    let cfg = CookConfig::default();
    assert!(matches!(
        cook(&sk, &clip, &cfg),
        Err(CookError::InvalidInput(_))
    ));
    clip.additive_mode = AdditiveMode::MeshSpace;
    for invalid in [
        RawAdditiveBase::Pose(vec![]),
        RawAdditiveBase::Tracks(vec![RawJointTrack::default(); 2]),
        RawAdditiveBase::Pose(vec![Transform {
            translation: Vec3::NAN,
            ..Transform::IDENTITY
        }]),
        RawAdditiveBase::Pose(vec![Transform {
            rotation: Quat::from_array([0.; 4]),
            ..Transform::IDENTITY
        }]),
        RawAdditiveBase::Pose(vec![Transform {
            scale: Vec3::Z,
            ..Transform::IDENTITY
        }]),
        RawAdditiveBase::Tracks(vec![RawJointTrack {
            rotation: Some(Uniform(vec![Quat::NAN])),
            ..Default::default()
        }]),
        RawAdditiveBase::Tracks(vec![RawJointTrack {
            scale: Some(Uniform(vec![Vec3::ONE, Vec3::ZERO])),
            ..Default::default()
        }]),
    ] {
        clip.additive_base = Some(invalid);
        assert!(matches!(cook(&sk, &clip, &cfg), Err(CookError::Invalid(_))));
    }
}

#[test]
fn half_turn_direction_is_certified_even_when_full_weight_is_exact() {
    let sk = rig(vec![NO_PARENT, 0]);
    let mut clip = RawClip {
        additive_base: Some(RawAdditiveBase::Pose(vec![
            Transform::IDENTITY,
            Transform {
                translation: Vec3::Y,
                ..Transform::IDENTITY
            },
        ])),
        joints: vec![RawJointTrack::default(); 2],
        ..Default::default()
    };
    let cfg = CookConfig::default();
    for mode in MODES {
        clip.additive_mode = mode;
        let q = Quat::from_xyzw(1., 0., 0., 0.);
        clip.joints[0].rotation = Some(Uniform(vec![q]));
        let other = cook(&sk, &clip, &cfg).unwrap();
        clip.joints[0].rotation = Some(Uniform(vec![-q]));
        let src = preprocess::prepare(&sk, &clip, &cfg).unwrap();
        let (wrong, failed, _) = verify::certify(&src, other.bytes).unwrap();
        assert!(wrong.max_bone_error_m >= 1.99);
        assert_eq!(failed, vec![vec![0, 1]]);
        let actual = cook(&sk, &clip, &cfg).unwrap();
        assert_eq!(actual.precision_outcome, PrecisionOutcome::Certified);
    }
}

#[test]
fn irreducible_runtime_rounding_cannot_ship_as_certified() {
    let sk = rig(vec![NO_PARENT]);
    let clip = RawClip {
        additive_mode: AdditiveMode::LocalRightMul,
        additive_base: Some(RawAdditiveBase::Pose(vec![Transform {
            translation: Vec3::X * 16_777_216.,
            ..Transform::IDENTITY
        }])),
        joints: vec![RawJointTrack {
            translation: Some(Uniform(vec![Vec3::X])),
            ..Default::default()
        }],
        ..Default::default()
    };
    assert!(matches!(
        cook(&sk, &clip, &CookConfig::default()),
        Err(CookError::Verification)
    ));
}

#[test]
fn subtree_search_matches_full_composed_fk_on_a_later_segment() {
    let (sk, mut clip) = humanoid(24, true);
    clip.joints[5].rotation = Some(Uniform(vec![Quat::from_rotation_z(0.37)]));
    clip.joints[6].rotation = Some(Uniform(vec![Quat::from_rotation_y(-0.21)]));
    for mode in MODES {
        clip.additive_mode = mode;
        for scale_inheritance in [
            ScaleInheritance::FullAffine,
            ScaleInheritance::IgnoreParentScale,
        ] {
            let cfg = CookConfig {
                scale_inheritance,
                // Force a descendant to dominate the maximum.
                per_bone_precision: vec![(8, BonePrecisionPreset::PrecisionContact)],
                ..Default::default()
            };
            let src = preprocess::prepare(&sk, &clip, &cfg).unwrap();
            let times = 32..63;
            let grid = error_metric::Grid::new(&src, times.clone());
            let mut cache = grid.cache(2);
            for angle in [0.02, -0.01] {
                let candidate = |i: usize| Transform {
                    rotation: math::quat_mul(
                        Quat::from_rotation_z(angle),
                        grid.locals[2][i].rotation,
                    ),
                    ..grid.locals[2][i]
                };
                let measured = cache.ratio_capped(f64::INFINITY, candidate);
                let mut expected = 0_f64;
                let mut reference = vec![];
                let mut actual = vec![];
                for (i, t) in times.clone().enumerate() {
                    for &w in src.weights() {
                        let probe = error_metric::Probe::new(&src, t, w);
                        probe.forward(&mut reference, |j| grid.locals[j][i]);
                        probe.forward(&mut actual, |j| {
                            if j == 2 {
                                candidate(i)
                            } else {
                                grid.locals[j][i]
                            }
                        });
                        for (j, b) in src.bones.iter().enumerate() {
                            expected = expected.max(
                                error_metric::error(reference[j].shell, actual[j].shell, b.shell)
                                    / b.tolerance,
                            );
                        }
                    }
                }
                assert!(
                    (expected - measured).abs() < 1e-7,
                    "{mode:?} {scale_inheritance:?}: {expected} != {measured}"
                );
            }
        }
    }
}
