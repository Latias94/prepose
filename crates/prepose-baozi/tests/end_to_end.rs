//! End-to-end conditioning, extraction, cooking, and baozi-eval oracle tests.

use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};

use baozi::eval::{SceneEvaluator, ScenePose};
use baozi::scene::{
    AnimationChannel, AnimationClip, AnimationClipId, AnimationExtrapolation,
    AnimationInterpolation, AnimationMarker, AnimationTarget, AnimationValues, AuthoredTransform,
    EulerOrder, LogicalMesh, Mat4 as BMat4, MorphTargetDeltas, MorphTargetInfo, Node, NodeId,
    Primitive, Quat as BQuat, Scene, SceneSpace, TopologyKind, Vec3 as BVec3,
};
use baozi::{Diagnostic, ImportMode, Importer};
use glam::{Affine3A, Quat, Vec3};
use prepose::{
    ClipBinding, ClipView, DefaultPoseSource, LocalPose, ScaleInheritance, SkeletonView,
    local_to_model, sample_time_from_seconds_f64,
};
use prepose_baozi::{
    BridgeError, ClipDiagnosticKind, ClipExtractConfig, ClockCheck, ConditioningConfig,
    ExtractConfig, ExtractedClip, ExtractedSkeleton, ExtrapolationPolicy, QuaternionPolicy,
    RootJointSelector, RootMotionPolicy, ScalarChannelBinding, SkeletonConfig,
    TransformDecomposePolicy, condition_scene, conditioning_pipeline, extract_clip,
    extract_from_report, extract_scene, extract_skeleton,
};
use prepose_cook::{
    AssetDiagnosticKind, CookConfig, PrecisionOutcome, compute_skeleton_hash, cook, diagnose_clip,
};

fn make_tr_node(name: &str, t: [f32; 3], r: [f32; 4], s: [f32; 3]) -> Node {
    let mut n = Node::new();
    n.name = Some(name.into());
    n.transform = AuthoredTransform::Trs {
        translation: BVec3::from_array(t),
        rotation: BQuat::from_array(r),
        scale: BVec3::from_array(s),
    };
    n
}

fn world_probe_err_m(a: Affine3A, b: BMat4, unit_scale_to_meters: f64) -> f64 {
    // Check origin AND three 0.1 m axis probes so leaf rotation & scale errors are never masked.
    let probes = [
        Vec3::ZERO,
        Vec3::new(0.1, 0.0, 0.0),
        Vec3::new(0.0, 0.1, 0.0),
        Vec3::new(0.0, 0.0, 0.1),
    ];
    let mut max_err = 0.0_f64;
    for p in probes {
        let pa = a.transform_point3(p);
        // Probe offset in scene units so both sides compare meters identically.
        let bp_in = BVec3::new(
            (f64::from(p.x) / unit_scale_to_meters) as f32,
            (f64::from(p.y) / unit_scale_to_meters) as f32,
            (f64::from(p.z) / unit_scale_to_meters) as f32,
        );
        let pb = b.transform_point3(bp_in);
        let dx = f64::from(pa.x) - f64::from(pb.x) * unit_scale_to_meters;
        let dy = f64::from(pa.y) - f64::from(pb.y) * unit_scale_to_meters;
        let dz = f64::from(pa.z) - f64::from(pb.z) * unit_scale_to_meters;
        let err = prepose::math::sqrt_f64(dx * dx + dy * dy + dz * dz);
        if err > max_err {
            max_err = err;
        }
    }
    max_err
}

fn verify_cook_against_baozi_eval(
    scene: &Scene,
    skeleton: &ExtractedSkeleton,
    clip: &ExtractedClip,
    sample_times: &[f64],
    max_pos_err_m: f64,
    max_morph_err: f32,
) {
    let report = cook(&skeleton.raw, &clip.raw, &CookConfig::default()).expect("cook clip");
    assert_eq!(
        report.precision_outcome,
        PrecisionOutcome::Certified,
        "clip {:?} failed certification (max_bone_error_mm={})",
        clip.name,
        report.max_bone_error_mm()
    );

    let view = ClipView::parse(&report.bytes).expect("parse pclip");
    let rest_pose = LocalPose::from_transforms(&skeleton.raw.rest_pose);
    let sk_view = SkeletonView {
        parents: &skeleton.raw.parents,
        rest_pose: rest_pose.as_ref(),
        skeleton_hash: compute_skeleton_hash(&skeleton.raw),
    };
    let binding = ClipBinding::try_identity(&view, &sk_view).expect("identity binding");

    let eval = SceneEvaluator::new();
    let mut bpose = ScenePose::from_rest(scene).expect("baozi rest pose");
    let mut local = LocalPose::identity(skeleton.len(), true);
    let mut models = vec![Affine3A::IDENTITY; skeleton.len()];
    let mut scalars = vec![0.0_f32; clip.scalar_bindings.len()];

    let clip_id = AnimationClipId::new(clip.clip_index as u32);

    for &t in sample_times {
        eval.evaluate_clip(scene, clip_id, t, &mut bpose)
            .expect("baozi evaluate_clip");

        let st = sample_time_from_seconds_f64(view.header(), t).expect("sample time");
        view.sample_pose(
            st,
            binding.as_ref(),
            Some(rest_pose.as_ref()),
            &mut local.as_mut(),
        )
        .expect("prepose sample_pose");
        local_to_model(
            &sk_view,
            local.as_ref(),
            Affine3A::IDENTITY,
            ScaleInheritance::FullAffine,
            &mut models,
        )
        .expect("prepose local_to_model");

        for (joint_idx, &node_id) in skeleton.preorder_nodes.iter().enumerate() {
            let b_world = bpose.worlds()[node_id];
            let err = world_probe_err_m(models[joint_idx], b_world, skeleton.unit_scale_to_meters);
            assert!(
                err <= max_pos_err_m,
                "t={t:.4}s joint={joint_idx} ({:?}) world probe err {err:.6}m > {max_pos_err_m:.6}m",
                skeleton.joint_names[joint_idx]
            );
        }

        if !clip.scalar_bindings.is_empty() {
            view.sample_scalars(st, &mut scalars)
                .expect("prepose sample_scalars");
            for (lane, &binding) in clip.scalar_bindings.iter().enumerate() {
                let ScalarChannelBinding::MorphWeight {
                    instance,
                    target_index,
                } = binding;
                let expected = bpose.morph_weights(instance).expect("baozi morph weights")
                    [target_index as usize];
                let diff = (scalars[lane] - expected).abs();
                assert!(
                    diff <= max_morph_err,
                    "t={t:.4}s morph lane={lane} ({instance:?}[{target_index}]) diff={diff:.6} > {max_morph_err:.6}"
                );
            }
        }
    }
}

#[test]
fn euler_bezier_cubic_morph_and_markers_match_baozi_eval() {
    let mut scene = Scene::new();
    scene.space = SceneSpace::GLTF;

    let root = scene.add_root_node(make_tr_node(
        "root",
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [1.0; 3],
    ));
    let spine = scene
        .add_child_node(
            root,
            make_tr_node("spine", [0.0, 0.8, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0; 3]),
        )
        .unwrap();
    let arm = scene
        .add_child_node(
            spine,
            make_tr_node("arm", [0.25, 0.4, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0; 3]),
        )
        .unwrap();
    let hand = scene
        .add_child_node(
            arm,
            make_tr_node("hand", [0.35, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0; 3]),
        )
        .unwrap();

    // Add two mesh instances to test both grouped `MeshInstanceMorphWeights` (2 targets)
    // and `SparseMorphWeight` (1 target) against baozi-eval.
    let mut prim = Primitive::new(
        TopologyKind::Triangles,
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]].into(),
    );
    prim.morph_deltas = vec![MorphTargetDeltas::default(), MorphTargetDeltas::default()];
    let mut logical = LogicalMesh::new(vec![prim]);
    logical.morph_targets = vec![MorphTargetInfo::default(), MorphTargetInfo::default()];
    logical.default_morph_weights = vec![0.0, 0.0];
    let mesh = scene.add_mesh(logical);
    let inst = scene.add_mesh_instance(spine, mesh).unwrap();
    let inst_sparse = scene.add_mesh_instance(arm, mesh).unwrap();

    // 1. Multi-axis Euler rotation on `spine` (Linear).
    let euler_ch = AnimationChannel::new(
        AnimationTarget::NodeEulerRotation {
            node: spine,
            order: EulerOrder::Zyx,
        },
        AnimationInterpolation::Linear,
        vec![0.0, 0.5, 1.0],
        AnimationValues::Vec3(vec![[0.0, 0.0, 0.0], [0.4, -0.7, 0.3], [0.1, 0.5, -0.4]]),
    );

    // 2. Bezier Euler rotation on `arm`.
    let euler_bezier_ch = AnimationChannel::new(
        AnimationTarget::NodeEulerRotation {
            node: arm,
            order: EulerOrder::Xyz,
        },
        AnimationInterpolation::Bezier,
        vec![0.0, 1.0],
        AnimationValues::Vec3(vec![
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.3, 0.2, 0.0],
            [0.6, -0.2, 0.4],
            [0.8, 0.4, 0.2],
            [0.8, 0.4, 0.2],
        ]),
    );

    // 3. Non-Euler Bezier translation on `root`.
    let trans_bezier_ch = AnimationChannel::new(
        AnimationTarget::NodeTranslation(root),
        AnimationInterpolation::Bezier,
        vec![0.0, 1.0],
        AnimationValues::Vec3(vec![
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.4, 0.2, 0.0],
            [0.7, -0.1, 0.5],
            [1.0, 0.0, 0.8],
            [1.0, 0.0, 0.8],
        ]),
    );

    // 4. CubicSpline translation on `hand`.
    let hand_cubic_ch = AnimationChannel::new(
        AnimationTarget::NodeTranslation(hand),
        AnimationInterpolation::CubicSpline,
        vec![0.0, 0.5, 1.0],
        AnimationValues::Vec3(vec![
            [0.0, 0.0, 0.0],
            [0.35, 0.0, 0.0],
            [0.2, 0.4, 0.0],
            [0.0, 0.1, 0.0],
            [0.45, 0.15, 0.05],
            [0.0, -0.2, 0.0],
            [-0.1, -0.3, 0.0],
            [0.35, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]),
    );

    // 5. Grouped MeshInstanceMorphWeights channel (2 lanes, Bezier -> lowered to CubicSpline).
    let morph_ch = AnimationChannel::new(
        AnimationTarget::MeshInstanceMorphWeights(inst),
        AnimationInterpolation::Bezier,
        vec![0.0, 1.0],
        AnimationValues::MorphWeights {
            target_count: 2,
            values: vec![
                0.0, 1.0, // key 0 in
                0.0, 1.0, // key 0 val
                0.3, 0.8, // key 0 out
                0.7, 0.2, // key 1 in
                1.0, 0.0, // key 1 val
                1.0, 0.0, // key 1 out
            ],
        },
    );

    // 6. SparseMorphWeight channel on `inst_sparse` target 1 (Linear).
    let sparse_morph_ch = AnimationChannel::new(
        AnimationTarget::SparseMorphWeight {
            instance: inst_sparse,
            target_index: 1,
        },
        AnimationInterpolation::Linear,
        vec![0.0, 0.5, 1.0],
        AnimationValues::Scalar(vec![0.0, 0.75, 0.25]),
    );

    let mut clip = AnimationClip::new(
        1.0,
        vec![
            euler_ch,
            euler_bezier_ch,
            trans_bezier_ch,
            hand_cubic_ch,
            morph_ch,
            sparse_morph_ch,
        ],
    );
    clip.name = Some("action_combo".into());
    clip.markers = vec![
        AnimationMarker::new("FootstepL", 0.25),
        AnimationMarker::new("HitWindow", 0.4).with_duration(0.2),
    ];
    scene.animations.push(clip);
    scene.validate().expect("valid authored scene");

    // Unconditioned scene must fail explicitly on unbaked Euler / Bezier!
    let sk_uncond = extract_skeleton(&scene, &SkeletonConfig::default()).unwrap();
    let err = extract_clip(&scene, &sk_uncond, 0, &ClipExtractConfig::default()).unwrap_err();
    assert!(matches!(err, BridgeError::UnloweredEulerChannel { .. }));

    // Condition with minimal lossless animation pipeline.
    let cond = condition_scene(&mut scene, &ConditioningConfig::default()).expect("condition");
    assert!(!cond.diagnostics_truncated);

    let extracted = extract_scene(&scene, &ExtractConfig::default()).expect("extract");
    assert_eq!(extracted.clips.len(), 1);
    let ex_clip = &extracted.clips[0];
    assert_eq!(ex_clip.markers.len(), 2);
    assert_eq!(ex_clip.markers[0].name, "FootstepL");
    assert_eq!(ex_clip.markers[1].duration, Some(0.2));
    assert_eq!(
        ex_clip.scalar_bindings,
        vec![
            ScalarChannelBinding::MorphWeight {
                instance: inst,
                target_index: 0
            },
            ScalarChannelBinding::MorphWeight {
                instance: inst,
                target_index: 1
            },
            ScalarChannelBinding::MorphWeight {
                instance: inst_sparse,
                target_index: 1
            },
        ]
    );

    // Verify tight < 0.15 mm accuracy on all 31 integer 30 Hz grid frames, plus < 1.0 mm on
    // off-grid midpoints (bounded by 30 Hz piecewise-linear sagitta of the 4-joint Bézier chain).
    let grid_times: Vec<f64> = (0..=30).map(|i| i as f64 / 30.0).collect();
    verify_cook_against_baozi_eval(
        &scene,
        &extracted.skeleton,
        ex_clip,
        &grid_times,
        1.5e-4,
        5e-4,
    );
    let mid_times: Vec<f64> = (0..=20).map(|i| i as f64 / 20.0).collect();
    verify_cook_against_baozi_eval(
        &scene,
        &extracted.skeleton,
        ex_clip,
        &mid_times,
        1.0e-3,
        5e-3,
    );
}

#[test]
fn matrix_static_joints_strict_and_lossy_and_reversed_arena() {
    // Build a scene where `scene.nodes` arena is completely reversed relative to hierarchy:
    // arena[0] = leaf, arena[1] = mid (shear-free Matrix!), arena[2] = root.
    let mut scene = Scene::new();
    scene.space = SceneSpace::GLTF;

    let leaf = NodeId::new(0);
    let mid = NodeId::new(1);
    let root = NodeId::new(2);

    let mut n_leaf = make_tr_node("leaf", [0.0, 0.5, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0; 3]);
    n_leaf.parent = Some(mid);

    // Static joint with an authored shear-free affine Matrix (translation + 45 deg Y rot + scale).
    let mut n_mid = Node::new();
    n_mid.name = Some("mid_matrix".into());
    n_mid.parent = Some(root);
    n_mid.children = vec![leaf];
    let mid_rot = Quat::from_rotation_y(FRAC_PI_4);
    n_mid.transform = AuthoredTransform::Matrix(BMat4::from_trs(
        BVec3::new(0.2, 0.6, -0.1),
        BQuat::from_array(mid_rot.to_array()),
        BVec3::new(1.0, 1.25, 1.0),
    ));

    let mut n_root = make_tr_node("root", [0.0, 0.1, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0; 3]);
    n_root.children = vec![mid];

    scene.nodes = vec![n_leaf, n_mid, n_root];
    scene.roots = vec![root];

    // Animate `root` (arena index 2) and `leaf` (arena index 0); `mid` stays static Matrix.
    let clip = AnimationClip::new(
        1.0,
        vec![
            AnimationChannel::new(
                AnimationTarget::NodeRotation(root),
                AnimationInterpolation::Slerp,
                vec![0.0, 1.0],
                AnimationValues::Quat(vec![
                    [0.0, 0.0, 0.0, 1.0],
                    Quat::from_rotation_y(150.0_f32.to_radians()).to_array(),
                ]),
            ),
            AnimationChannel::new(
                AnimationTarget::NodeTranslation(leaf),
                AnimationInterpolation::Linear,
                vec![0.0, 0.5, 1.0],
                AnimationValues::Vec3(vec![[0.0, 0.5, 0.0], [0.1, 0.7, 0.0], [0.0, 0.5, 0.0]]),
            ),
        ],
    );
    scene.animations.push(clip);
    scene.validate().expect("valid reversed arena scene");

    let extracted = extract_scene(&scene, &ExtractConfig::default()).expect("extract reversed");
    // Verify strict parent < child DFS order despite reversed arena!
    assert_eq!(extracted.skeleton.preorder_nodes, vec![root, mid, leaf]);
    assert_eq!(
        extracted.skeleton.raw.parents,
        vec![prepose::NO_PARENT, 0, 1]
    );
    assert_eq!(extracted.skeleton.joint_of(root), Some(0));
    assert_eq!(extracted.skeleton.joint_of(mid), Some(1));
    assert_eq!(extracted.skeleton.joint_of(leaf), Some(2));
    // Verify large 150 deg Slerp span was subdivided for accurate NLerp resampling.
    assert!(
        extracted.clips[0]
            .diagnostics
            .iter()
            .any(|d| matches!(d.kind, ClipDiagnosticKind::SlerpSubdivided { .. }))
    );

    let sample_times: Vec<f64> = (0..=20).map(|i| i as f64 / 20.0).collect();
    verify_cook_against_baozi_eval(
        &scene,
        &extracted.skeleton,
        &extracted.clips[0],
        &sample_times,
        3e-4,
        1e-4,
    );

    // Now inject static shear into `mid` and verify Strict rejects while Lossy reports error!
    let mut sheared_cols = scene[mid].transform.to_matrix().columns;
    sheared_cols[1][0] += 0.25; // XY shear
    scene[mid].transform = AuthoredTransform::Matrix(BMat4::from_cols_array_2d(sheared_cols));
    scene[mid].transform_f64 = None;

    let strict_err = extract_skeleton(&scene, &SkeletonConfig::default()).unwrap_err();
    assert!(
        matches!(strict_err, BridgeError::ShearedOrNonTrsTransform { node, .. } if node == mid)
    );

    let tight_err = extract_skeleton(
        &scene,
        &SkeletonConfig {
            transform_policy: TransformDecomposePolicy::Lossy {
                max_reconstruction_error: Some(1e-4),
            },
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(
        tight_err,
        BridgeError::LossyTransformErrorExceeded { node, .. } if node == mid
    ));

    let lossy_sk = extract_skeleton(
        &scene,
        &SkeletonConfig {
            transform_policy: TransformDecomposePolicy::Lossy {
                max_reconstruction_error: Some(1.0),
            },
            ..Default::default()
        },
    )
    .expect("lossy decomposition succeeds");
    assert_eq!(lossy_sk.lossy_transforms.len(), 1);
    assert_eq!(lossy_sk.lossy_transforms[0].node, mid);
    assert!(lossy_sk.lossy_transforms[0].max_matrix_error > 0.1);
}

#[test]
fn euler_linear_extrapolation_approximation_and_strict_guards() {
    let mut scene = Scene::new();
    scene.space = SceneSpace::GLTF;
    let root = scene.add_root_node(make_tr_node(
        "root",
        [0.0; 3],
        [0.0, 0.0, 0.0, 1.0],
        [1.0; 3],
    ));

    // Multi-axis Euler channel with Linear extrapolation covering [0, 1.0] (single-axis Euler
    // is already an exact great circle, whereas multi-axis requires extrapolation approximation).
    let mut ch = AnimationChannel::new(
        AnimationTarget::NodeEulerRotation {
            node: root,
            order: EulerOrder::Xyz,
        },
        AnimationInterpolation::Linear,
        vec![0.0, 1.0],
        AnimationValues::Vec3(vec![[0.0, 0.0, 0.0], [0.5, 0.8, 0.3]]),
    );
    ch.extrapolation = AnimationExtrapolation::Linear;
    scene.animations.push(AnimationClip::new(1.0, vec![ch]));

    // With approximate_extrapolation = false, BakeEulerRotations leaves the multi-axis Linear
    // Euler track unbaked (with a warning), so extract_clip explicitly errors.
    let mut s_strict = scene.clone();
    let strict_cond = condition_scene(
        &mut s_strict,
        &ConditioningConfig::default().with_approximate_extrapolation(false),
    )
    .expect("strict condition");
    assert!(!strict_cond.diagnostics.is_empty());
    let sk_strict = extract_skeleton(&s_strict, &SkeletonConfig::default()).unwrap();
    let unbaked_err =
        extract_clip(&s_strict, &sk_strict, 0, &ClipExtractConfig::default()).unwrap_err();
    assert!(matches!(
        unbaked_err,
        BridgeError::UnloweredEulerChannel { .. }
    ));

    // With approximate_extrapolation = true (default), BakeEulerRotations lowers it natively!
    let mut s_approx = scene.clone();
    let cond = condition_scene(&mut s_approx, &ConditioningConfig::default()).expect("condition");
    assert!(!cond.diagnostics_truncated);
    assert!(matches!(
        s_approx.animations[0].channels[0].target,
        AnimationTarget::NodeRotation(_)
    ));

    // Keys span [0, 1.0] == clip.duration, so StrictActiveRange succeeds while ClampOnly rejects.
    let sk = extract_skeleton(&s_approx, &SkeletonConfig::default()).unwrap();
    let ok =
        extract_clip(&s_approx, &sk, 0, &ClipExtractConfig::default()).expect("active range ok");
    assert_eq!(
        cook(&sk.raw, &ok.raw, &CookConfig::default())
            .unwrap()
            .precision_outcome,
        PrecisionOutcome::Certified
    );
    let clamp_err = extract_clip(
        &s_approx,
        &sk,
        0,
        &ClipExtractConfig {
            extrapolation: ExtrapolationPolicy::ClampOnly,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(
        clamp_err,
        BridgeError::UnsupportedExtrapolation {
            extrapolation: AnimationExtrapolation::Linear,
            ..
        }
    ));

    // When duration exceeds last key (1.5 > 1.0), active Linear extrapolation must be rejected!
    s_approx.animations[0].duration = 1.5;
    let active_err = extract_clip(&s_approx, &sk, 0, &ClipExtractConfig::default()).unwrap_err();
    assert!(matches!(
        active_err,
        BridgeError::UnsupportedExtrapolation {
            extrapolation: AnimationExtrapolation::Linear,
            ..
        }
    ));
}

#[test]
fn non_unit_near_180_quat_clock_collision_static_clip_and_root_motion() {
    let mut scene = Scene::new();
    scene.space = SceneSpace::GLTF;
    let hips = scene.add_root_node(make_tr_node(
        "hips",
        [0.0, 0.9, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [1.0; 3],
    ));
    let chest = scene
        .add_child_node(
            hips,
            make_tr_node("chest", [0.0, 0.4, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0; 3]),
        )
        .unwrap();

    // Non-unit quaternion + opposite hemisphere near 180 deg + f32-colliding timestamps at t=100s.
    let q0 = [0.0_f32, 0.0, 0.0, 1.05]; // slightly non-unit (as SanitizeAnimations may leave near 180 deg)
    let q1 = [0.0_f32, 0.99, 0.0, -0.05]; // opposite hemisphere + non-unit
    let clip0 = AnimationClip::new(
        100.000_001,
        vec![AnimationChannel::new(
            AnimationTarget::NodeRotation(chest),
            AnimationInterpolation::Linear,
            vec![0.0, 100.0, 100.000_001],
            AnimationValues::Quat(vec![q0, q1, q1]),
        )],
    );
    scene.animations.push(clip0);

    // Static zero-duration clip.
    let clip1 = AnimationClip::new(
        0.0,
        vec![AnimationChannel::new(
            AnimationTarget::NodeTranslation(hips),
            AnimationInterpolation::Step,
            vec![0.0],
            AnimationValues::Vec3(vec![[0.0, 0.9, 0.0]]),
        )],
    );
    scene.animations.push(clip1);

    // Locomotion clip for root-motion extraction (hips moves +X/+Z, bobs Y, yaws + pitches).
    let yaw_end = Quat::from_rotation_y(FRAC_PI_2);
    let pitch_mid = Quat::from_rotation_x(0.2);
    let clip2 = AnimationClip::new(
        1.0,
        vec![
            AnimationChannel::new(
                AnimationTarget::NodeTranslation(hips),
                AnimationInterpolation::Linear,
                vec![0.0, 0.5, 1.0],
                AnimationValues::Vec3(vec![[0.0, 0.9, 0.0], [0.5, 1.0, 0.25], [1.0, 0.9, 0.5]]),
            ),
            AnimationChannel::new(
                AnimationTarget::NodeRotation(hips),
                AnimationInterpolation::Slerp,
                vec![0.0, 0.5, 1.0],
                AnimationValues::Quat(vec![
                    [0.0, 0.0, 0.0, 1.0],
                    (Quat::from_rotation_y(FRAC_PI_4) * pitch_mid).to_array(),
                    yaw_end.to_array(),
                ]),
            ),
        ],
    );
    scene.animations.push(clip2);

    let sk = extract_skeleton(&scene, &SkeletonConfig::default()).unwrap();

    // StrictUnit must reject non-unit quaternion.
    let non_unit_err = extract_clip(
        &scene,
        &sk,
        0,
        &ClipExtractConfig {
            quaternion_policy: QuaternionPolicy::StrictUnit,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(
        non_unit_err,
        BridgeError::NonUnitQuaternion { .. }
    ));

    // F32Strict without collapse rejects 100.0 vs 100.000001 collision.
    let f32_err = extract_clip(
        &scene,
        &sk,
        0,
        &ClipExtractConfig {
            clock_check: ClockCheck::F32Strict {
                collapse_collisions: false,
            },
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(f32_err, BridgeError::InvalidTimestamps { .. }));

    // With RenormalizeAndAlign + F32Strict collapse, extraction cleans up & diagnose_clip is clean.
    let cleaned = extract_clip(
        &scene,
        &sk,
        0,
        &ClipExtractConfig {
            clock_check: ClockCheck::F32Strict {
                collapse_collisions: true,
            },
            ..Default::default()
        },
    )
    .expect("cleaned clip 0");
    assert!(
        cleaned
            .diagnostics
            .iter()
            .any(|d| matches!(d.kind, ClipDiagnosticKind::QuaternionRenormalized { .. }))
    );
    assert!(cleaned.diagnostics.iter().any(|d| matches!(
        d.kind,
        ClipDiagnosticKind::ClockCollisionsCollapsed { removed: 1, .. }
    )));
    let asset_report = diagnose_clip(&sk.raw, &cleaned.raw);
    assert!(
        !asset_report.diagnostics.iter().any(|d| matches!(
            d.kind,
            AssetDiagnosticKind::NonUnitQuaternion | AssetDiagnosticKind::HemisphereFlip
        )),
        "unexpected quat diagnostics after bridge cleanup: {:?}",
        asset_report.diagnostics
    );

    // Zero-duration static clip cooks to a valid 1-frame pclip.
    let static_clip = extract_clip(&scene, &sk, 1, &ClipExtractConfig::default()).unwrap();
    let static_cooked = cook(&sk.raw, &static_clip.raw, &CookConfig::default()).unwrap();
    assert_eq!(static_cooked.precision_outcome, PrecisionOutcome::Certified);
    assert_eq!(
        ClipView::parse(&static_cooked.bytes)
            .unwrap()
            .header()
            .logical_frames,
        1
    );

    // Root-motion extraction splits horizontal translation + yaw while keeping Root * Residual == Original!
    let rm_clip = extract_clip(
        &scene,
        &sk,
        2,
        &ClipExtractConfig {
            root_motion: RootMotionPolicy::ExtractFromJoint {
                joint: RootJointSelector::JointIndex(0),
                up_axis: Vec3::Y,
                extract_horizontal_translation: true,
                extract_vertical_translation: false,
                extract_yaw: true,
                strip_from_joint: true,
            },
            ..Default::default()
        },
    )
    .expect("root motion extract");
    assert!(rm_clip.raw.root_motion.is_some());
    let rm_cooked = cook(&sk.raw, &rm_clip.raw, &CookConfig::default()).unwrap();
    assert_eq!(rm_cooked.precision_outcome, PrecisionOutcome::Certified);
    let view = ClipView::parse(&rm_cooked.bytes).unwrap();
    let rest_pose = LocalPose::from_transforms(&sk.raw.rest_pose);
    let sk_view = SkeletonView {
        parents: &sk.raw.parents,
        rest_pose: rest_pose.as_ref(),
        skeleton_hash: compute_skeleton_hash(&sk.raw),
    };
    let binding = ClipBinding::try_identity(&view, &sk_view).unwrap();
    let mut local = LocalPose::identity(sk.len(), false);
    let eval = SceneEvaluator::new();
    let mut bpose = ScenePose::from_rest(&scene).unwrap();
    for step in 0..=10 {
        let t = step as f64 / 10.0;
        let st = sample_time_from_seconds_f64(view.header(), t).unwrap();
        let (root_t, root_r) = view.sample_root(st).unwrap();
        view.sample_pose(
            st,
            binding.as_ref(),
            Some(rest_pose.as_ref()),
            &mut local.as_mut(),
        )
        .unwrap();
        let hips_res = local.as_ref().transform(0);
        // Recompose Root * Hips_residual and verify against baozi-eval original hips!
        let recomposed_t = root_t + root_r * hips_res.translation;
        let recomposed_r =
            prepose::math::quat_safe_norm(root_r * hips_res.rotation, Quat::IDENTITY);
        // Horizontal component of residual hips translation should be ~0 (stripped into root motion).
        assert!(hips_res.translation.x.abs() < 1e-3 && hips_res.translation.z.abs() < 1e-3);

        eval.evaluate_clip(&scene, AnimationClipId::new(2), t, &mut bpose)
            .unwrap();
        let b_hips = bpose.worlds()[hips];
        let b_pos = b_hips.transform_point3(BVec3::ZERO);
        let pos_err = (recomposed_t - Vec3::new(b_pos.x, b_pos.y, b_pos.z)).length();
        assert!(pos_err < 1e-3, "t={t}: recomposed pos err {pos_err}");
        let (_, b_rot, _) = bpose.locals()[hips.index()].try_to_trs().unwrap();
        let dot = prepose::math::quat_dot(recomposed_r, Quat::from_array(b_rot.to_array()))
            .abs()
            .min(1.0);
        let ang_err = 2.0 * dot.acos();
        assert!(ang_err < 2e-3, "t={t}: recomposed rot err {ang_err}");
    }
}

fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn gltf_vrm0_and_vrm1_bytes(vrm1: bool) -> Vec<u8> {
    // Minimal self-contained glTF 2.0 JSON with embedded data URI buffer (animated avatar:
    // humanoid bones + hair spring chain, plus sparse animation and VRM 0.x or VRM 1.0 extension).
    let times: [f32; 3] = [0.0, 0.5, 1.0];
    let q0 = [0.0_f32, 0.0, 0.0, 1.0];
    let q1 = Quat::from_rotation_z(0.45).to_array();
    let q2 = Quat::from_rotation_z(-0.35).to_array();
    let mut bin = Vec::new();
    for t in times {
        bin.extend_from_slice(&t.to_le_bytes());
    }
    let rot_offset = bin.len();
    for q in [q0, q1, q2] {
        for c in q {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let data_uri = format!(
        "data:application/octet-stream;base64,{}",
        encode_base64(&bin)
    );

    let ext_json = if vrm1 {
        r#""extensionsUsed": ["VRMC_vrm", "VRMC_springBone"],
        "extensions": {
            "VRMC_vrm": {
                "specVersion": "1.0",
                "meta": {
                    "name": "TestVrm1",
                    "licenseUrl": "https://vrm.dev/licenses/1.0/",
                    "authors": ["Test"]
                },
                "humanoid": {
                    "humanBones": {
                        "hips": { "node": 0 },
                        "spine": { "node": 1 },
                        "head": { "node": 2 },
                        "leftUpperLeg": { "node": 3 },
                        "leftLowerLeg": { "node": 4 },
                        "leftFoot": { "node": 5 },
                        "rightUpperLeg": { "node": 6 },
                        "rightLowerLeg": { "node": 7 },
                        "rightFoot": { "node": 8 },
                        "leftUpperArm": { "node": 9 },
                        "leftLowerArm": { "node": 10 },
                        "leftHand": { "node": 11 },
                        "rightUpperArm": { "node": 12 },
                        "rightLowerArm": { "node": 13 },
                        "rightHand": { "node": 14 }
                    }
                }
            },
            "VRMC_springBone": {
                "specVersion": "1.0",
                "springs": [{
                    "name": "hair",
                    "joints": [{ "node": 15 }, { "node": 16 }]
                }]
            }
        }"#
    } else {
        r#""extensionsUsed": ["VRM"],
        "extensions": {
            "VRM": {
                "specVersion": "0.0",
                "meta": { "title": "TestVrm0" },
                "humanoid": {
                    "humanBones": [
                        { "bone": "hips", "node": 0 },
                        { "bone": "spine", "node": 1 },
                        { "bone": "head", "node": 2 }
                    ]
                },
                "secondaryAnimation": {
                    "boneGroups": [{
                        "comment": "hair",
                        "stiffiness": 1.0,
                        "gravityPower": 0.0,
                        "gravityDir": { "x": 0.0, "y": -1.0, "z": 0.0 },
                        "dragForce": 0.4,
                        "hitRadius": 0.02,
                        "bones": [15],
                        "colliderGroups": []
                    }],
                    "colliderGroups": []
                }
            }
        }"#
    };

    let json = format!(
        r#"{{
            "asset": {{ "version": "2.0" }},
            "scene": 0,
            "scenes": [{{ "nodes": [0] }}],
            "nodes": [
                {{ "name": "hips", "translation": [0.0, 0.9, 0.0], "children": [1, 3, 6] }},
                {{ "name": "spine", "translation": [0.0, 0.3, 0.0], "children": [2, 9, 12] }},
                {{ "name": "head", "translation": [0.0, 0.3, 0.0], "children": [15] }},
                {{ "name": "l_u_leg", "translation": [-0.1, 0.0, 0.0], "children": [4] }},
                {{ "name": "l_l_leg", "translation": [0.0, -0.4, 0.0], "children": [5] }},
                {{ "name": "l_foot", "translation": [0.0, -0.4, 0.0] }},
                {{ "name": "r_u_leg", "translation": [0.1, 0.0, 0.0], "children": [7] }},
                {{ "name": "r_l_leg", "translation": [0.0, -0.4, 0.0], "children": [8] }},
                {{ "name": "r_foot", "translation": [0.0, -0.4, 0.0] }},
                {{ "name": "l_u_arm", "translation": [-0.2, 0.2, 0.0], "children": [10] }},
                {{ "name": "l_l_arm", "translation": [-0.25, 0.0, 0.0], "children": [11] }},
                {{ "name": "l_hand", "translation": [-0.25, 0.0, 0.0] }},
                {{ "name": "r_u_arm", "translation": [0.2, 0.2, 0.0], "children": [13] }},
                {{ "name": "r_l_arm", "translation": [0.25, 0.0, 0.0], "children": [14] }},
                {{ "name": "r_hand", "translation": [0.25, 0.0, 0.0] }},
                {{ "name": "hair_0", "translation": [0.0, -0.1, 0.05], "children": [16] }},
                {{ "name": "hair_1", "translation": [0.0, -0.15, 0.0] }}
            ],
            "buffers": [{{ "uri": "{data_uri}", "byteLength": {} }}],
            "bufferViews": [
                {{ "buffer": 0, "byteOffset": 0, "byteLength": 12 }},
                {{ "buffer": 0, "byteOffset": {rot_offset}, "byteLength": 48 }}
            ],
            "accessors": [
                {{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "SCALAR", "min": [0.0], "max": [1.0] }},
                {{ "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC4" }}
            ],
            "animations": [{{
                "name": "sway",
                "samplers": [{{ "input": 0, "interpolation": "LINEAR", "output": 1 }}],
                "channels": [{{ "sampler": 0, "target": {{ "node": 1, "path": "rotation" }} }}]
            }}],
            {ext_json}
        }}"#,
        bin.len()
    );
    json.into_bytes()
}

#[test]
fn vrm0_and_vrm1_import_condition_extract_cook_and_verify() {
    for (label, vrm1) in [("avatar_v0.vrm", false), ("avatar_v1.vrm", true)] {
        let bytes = gltf_vrm0_and_vrm1_bytes(vrm1);
        let cond_cfg = ConditioningConfig::for_space(SceneSpace::WGPU);
        let pipeline = conditioning_pipeline(&cond_cfg);

        let report = Importer::default()
            .with_mode(ImportMode::Lenient)
            .with_postprocess(pipeline)
            .read_bytes(label, &bytes)
            .unwrap_or_else(|e| panic!("failed to import {label}: {e}"));

        assert_eq!(report.scene.space, SceneSpace::WGPU);
        let extracted = extract_from_report(&report, &ExtractConfig::default())
            .unwrap_or_else(|e| panic!("failed to extract {label}: {e}"));

        // Both VRM 0.x (upgraded by NormalizeVrm) and VRM 1.0 resolve humanoid `hips`.
        assert!(
            extracted
                .skeleton
                .humanoid_joint(&report.scene, "hips")
                .is_some(),
            "{label}: expected hips humanoid bone"
        );
        // VRM 0.x receives synthesized `_vrm_tail` leaf node under hair_1 -> 18 nodes vs 17 for V1.
        if !vrm1 {
            assert!(
                extracted
                    .skeleton
                    .joint_names
                    .iter()
                    .any(|n| n.as_deref().is_some_and(|s| s.contains("_vrm_tail"))),
                "VRM 0.x should materialize explicit _vrm_tail node after NormalizeVrm"
            );
        }

        // Verify strict DFS parent < child invariant.
        for (i, &p) in extracted.skeleton.raw.parents.iter().enumerate() {
            assert!(
                p == prepose::NO_PARENT || (p as usize) < i,
                "{label}: parent {p} >= joint {i}"
            );
        }

        let sample_times: Vec<f64> = (0..=10).map(|i| i as f64 / 10.0).collect();
        verify_cook_against_baozi_eval(
            &report.scene,
            &extracted.skeleton,
            &extracted.clips[0],
            &sample_times,
            3e-4,
            1e-4,
        );

        // Verify `extract_from_report` rejects error diagnostics and retains warnings.
        let mut bad_report = report;
        bad_report
            .diagnostics
            .push(Diagnostic::warning("TEST_WARN", "advisory"));
        let with_warn = extract_from_report(&bad_report, &ExtractConfig::default()).unwrap();
        assert!(!with_warn.import_diagnostics.is_empty());

        bad_report
            .diagnostics
            .push(Diagnostic::error("TEST_ERR", "synthetic import error"));
        let err = extract_from_report(&bad_report, &ExtractConfig::default()).unwrap_err();
        assert!(matches!(
            err,
            BridgeError::ImportReportHasErrors { error_count: 1, .. }
        ));
    }
}

#[test]
fn audit_counterexamples_half_turn_dense_keys_units_step_slerp_and_guards() {
    // 1. Half-turn sign counterexample matching baozi-eval's max-scaled norm & sequential dot
    //    AND `[I, -I, X180]` inheriting cumulative flip across exact-orthogonal `dot == 0`.
    for (label, times, quats) in [
        (
            "half_turn_ieee754",
            vec![0.0, 1.0],
            vec![
                [0.5, 0.5, 0.5, 0.5],
                [-0.45267874, 0.0, -0.36214298, 0.8148217],
            ],
        ),
        (
            "flip_then_orthogonal",
            vec![0.0, 0.5, 1.0],
            vec![
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, -1.0],
                [1.0, 0.0, 0.0, 0.0],
            ],
        ),
    ] {
        let mut s = Scene::new();
        s.space = SceneSpace::GLTF;
        let root = s.add_root_node(make_tr_node(
            "root",
            [0.0; 3],
            [0.0, 0.0, 0.0, 1.0],
            [1.0; 3],
        ));
        let tip = s
            .add_child_node(
                root,
                make_tr_node("tip", [0.0, 0.5, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0; 3]),
            )
            .unwrap();
        s.animations.push(AnimationClip::new(
            1.0,
            vec![AnimationChannel::new(
                AnimationTarget::NodeRotation(root),
                AnimationInterpolation::Slerp,
                times,
                AnimationValues::Quat(quats),
            )],
        ));
        let ex = extract_scene(&s, &ExtractConfig::default()).expect(label);
        verify_cook_against_baozi_eval(
            &s,
            &ex.skeleton,
            &ex.clips[0],
            &[0.0, 0.25, 0.5, 0.75, 1.0],
            5e-4,
            1e-4,
        );
        assert!(ex.skeleton.joint_of(tip).is_some());
    }

    // 2. Dense keys `[0, 1e-9, 1]` and adjacent identical-name markers are preserved by default conditioning!
    {
        let mut s = Scene::new();
        s.space = SceneSpace::GLTF;
        let root = s.add_root_node(make_tr_node(
            "root",
            [0.0; 3],
            [0.0, 0.0, 0.0, 1.0],
            [1.0; 3],
        ));
        let mut clip = AnimationClip::new(
            1.0,
            vec![AnimationChannel::new(
                AnimationTarget::NodeTranslation(root),
                AnimationInterpolation::Linear,
                vec![0.0, 1e-9, 1.0],
                AnimationValues::Vec3(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
            )],
        );
        clip.markers = vec![
            AnimationMarker::new("Hit", 0.25),
            AnimationMarker::new("Hit", 0.25 + 5e-10),
        ];
        s.animations.push(clip);
        let original = s.clone();
        condition_scene(&mut s, &ConditioningConfig::default()).expect("condition dense");
        let ex = extract_scene(&s, &ExtractConfig::default()).expect("extract dense");
        assert_eq!(
            ex.clips[0].markers.len(),
            2,
            "markers must not be deduplicated by default"
        );
        // Verify against UNCONDITIONED original scene at t=0.0 (must stay 0.0, not shift to 1.0!) and t=0.5!
        verify_cook_against_baozi_eval(
            &original,
            &ex.skeleton,
            &ex.clips[0],
            &[0.0, 0.5, 1.0],
            2e-4,
            1e-4,
        );
    }

    // 3. Non-meter SceneSpace::UNREAL (0.01 m/unit) converts static & animated translations to meters!
    {
        let mut gltf_scene = Scene::new();
        gltf_scene.space = SceneSpace::GLTF;
        let r = gltf_scene.add_root_node(make_tr_node(
            "root",
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [1.0; 3],
        ));
        gltf_scene.animations.push(AnimationClip::new(
            1.0,
            vec![AnimationChannel::new(
                AnimationTarget::NodeTranslation(r),
                AnimationInterpolation::Linear,
                vec![0.0, 1.0],
                AnimationValues::Vec3(vec![[0.0, 1.0, 0.0], [0.0, 2.0, 0.0]]),
            )],
        ));
        let mut unreal_scene = gltf_scene.clone();
        condition_scene(
            &mut unreal_scene,
            &ConditioningConfig::for_space(SceneSpace::UNREAL),
        )
        .expect("convert to unreal");
        assert_eq!(unreal_scene.space.unit_scale_to_meters, Some(0.01));
        let ex_u = extract_scene(&unreal_scene, &ExtractConfig::default()).expect("extract unreal");
        assert!((ex_u.skeleton.raw.rest_pose[0].translation.length() - 1.0).abs() < 1e-4);
        verify_cook_against_baozi_eval(
            &unreal_scene,
            &ex_u.skeleton,
            &ex_u.clips[0],
            &[0.0, 0.5, 1.0],
            2e-4,
            1e-4,
        );
    }

    // 4. Root motion: STEP preservation (half-frame before jump stays at 0), mixed-step error,
    //    degenerate CubicSpline [q, -q] rejection, and DefaultPoseSource::Identity fallback!
    {
        let mut s = Scene::new();
        s.space = SceneSpace::GLTF;
        let hips = s.add_root_node(make_tr_node(
            "hips",
            [0.0, 0.9, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [1.0; 3],
        ));
        s.animations.push(AnimationClip::new(
            1.0,
            vec![AnimationChannel::new(
                AnimationTarget::NodeTranslation(hips),
                AnimationInterpolation::Step,
                vec![0.0, 0.5, 1.0],
                AnimationValues::Vec3(vec![[0.0, 0.9, 0.0], [10.0, 1.5, 0.0], [10.0, 1.5, 0.0]]),
            )],
        ));
        let sk = extract_skeleton(&s, &SkeletonConfig::default()).unwrap();
        let rm_cfg = ClipExtractConfig {
            root_motion: RootMotionPolicy::ExtractFromJoint {
                joint: RootJointSelector::JointIndex(0),
                up_axis: Vec3::Y,
                extract_horizontal_translation: true,
                extract_vertical_translation: false,
                extract_yaw: false,
                strip_from_joint: true,
            },
            ..Default::default()
        };
        let ex_step = extract_clip(&s, &sk, 0, &rm_cfg).expect("step root motion");
        assert!(ex_step.raw.root_motion.as_ref().unwrap().step);
        let cooked = cook(&sk.raw, &ex_step.raw, &CookConfig::default()).unwrap();
        let view = ClipView::parse(&cooked.bytes).unwrap();
        // Half-frame before jump (t = 14.5 / 30 = 0.483333 s) MUST stay at X=0, NOT interpolate to 5!
        let st = sample_time_from_seconds_f64(view.header(), 14.5 / 30.0).unwrap();
        let (rt, _) = view.sample_root(st).unwrap();
        assert!(
            rt.x.abs() < 1e-4,
            "STEP root motion must hold 0 before jump, got {rt:?}"
        );

        // DefaultPoseSource::Identity must not inject rest_pose translation [0, 0.9, 0] into missing channels.
        let mut s_rot_only = Scene::new();
        s_rot_only.space = SceneSpace::GLTF;
        let h2 = s_rot_only.add_root_node(make_tr_node(
            "hips",
            [0.0, 0.9, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [1.0; 3],
        ));
        s_rot_only.animations.push(AnimationClip::new(
            1.0,
            vec![AnimationChannel::new(
                AnimationTarget::NodeRotation(h2),
                AnimationInterpolation::Slerp,
                vec![0.0, 1.0],
                AnimationValues::Quat(vec![
                    [0.0, 0.0, 0.0, 1.0],
                    Quat::from_rotation_y(0.5).to_array(),
                ]),
            )],
        ));
        let sk2 = extract_skeleton(&s_rot_only, &SkeletonConfig::default()).unwrap();
        let ex_id = extract_clip(
            &s_rot_only,
            &sk2,
            0,
            &ClipExtractConfig {
                default_pose_source: DefaultPoseSource::Identity,
                root_motion: RootMotionPolicy::ExtractFromJoint {
                    joint: RootJointSelector::JointIndex(0),
                    up_axis: Vec3::Y,
                    extract_horizontal_translation: false,
                    extract_vertical_translation: true,
                    extract_yaw: true,
                    strip_from_joint: true,
                },
                ..Default::default()
            },
        )
        .unwrap();
        if let prepose_cook::RawKeyframeTrack::Uniform(ts) =
            &ex_id.raw.root_motion.unwrap().translations
        {
            assert!(
                ts[0].y.abs() < 1e-6,
                "Identity default_pose_source must use 0, got {:?}",
                ts[0]
            );
        }

        // Degenerate CubicSpline [q, -q] with zero tangents has zero norm at t=0.5 -> explicit error!
        let mut s_deg = Scene::new();
        s_deg.space = SceneSpace::GLTF;
        let h3 = s_deg.add_root_node(make_tr_node(
            "hips",
            [0.0; 3],
            [0.0, 0.0, 0.0, 1.0],
            [1.0; 3],
        ));
        s_deg.animations.push(AnimationClip::new(
            1.0,
            vec![AnimationChannel::new(
                AnimationTarget::NodeRotation(h3),
                AnimationInterpolation::CubicSpline,
                vec![0.0, 1.0],
                AnimationValues::Quat(vec![
                    [0.0; 4],
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0; 4],
                    [0.0; 4],
                    [-1.0, 0.0, 0.0, 0.0],
                    [0.0; 4],
                ]),
            )],
        ));
        let sk3 = extract_skeleton(&s_deg, &SkeletonConfig::default()).unwrap();
        let deg_err = extract_clip(
            &s_deg,
            &sk3,
            0,
            &ClipExtractConfig {
                root_motion: RootMotionPolicy::ExtractFromJoint {
                    joint: RootJointSelector::JointIndex(0),
                    up_axis: Vec3::Y,
                    extract_horizontal_translation: false,
                    extract_vertical_translation: false,
                    extract_yaw: true,
                    strip_from_joint: true,
                },
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(matches!(
            deg_err,
            BridgeError::DegenerateRootMotionSample { .. }
        ));
    }

    // 5. SLERP subdivision must never overwrite original endpoints under F32Strict, and `-0.0`
    //    must canonicalize cleanly!
    {
        let mut s = Scene::new();
        s.space = SceneSpace::GLTF;
        let root = s.add_root_node(make_tr_node(
            "root",
            [0.0; 3],
            [0.0, 0.0, 0.0, 1.0],
            [1.0; 3],
        ));
        s.animations.push(AnimationClip::new(
            100.000_008,
            vec![AnimationChannel::new(
                AnimationTarget::NodeRotation(root),
                AnimationInterpolation::Slerp,
                vec![100.0, 100.000_008],
                AnimationValues::Quat(vec![[0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]]),
            )],
        ));
        // Second clip with -0.0 timestamp.
        s.animations.push(AnimationClip::new(
            1.0,
            vec![AnimationChannel::new(
                AnimationTarget::NodeTranslation(root),
                AnimationInterpolation::Linear,
                vec![-0.0, 0.5, 1.0],
                AnimationValues::Vec3(vec![[0.0; 3], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
            )],
        ));
        let sk = extract_skeleton(&s, &SkeletonConfig::default()).unwrap();
        let ex0 = extract_clip(
            &s,
            &sk,
            0,
            &ClipExtractConfig {
                clock_check: ClockCheck::F32Strict {
                    collapse_collisions: true,
                },
                ..Default::default()
            },
        )
        .expect("SLERP with tight f32 span must keep source endpoints intact");
        if let Some(prepose_cook::RawKeyframeTrack::Sparse { values, .. }) =
            &ex0.raw.joints[0].rotation
        {
            assert!(
                prepose::math::quat_dot(values[0], Quat::IDENTITY).abs() > 0.999_99,
                "first endpoint must remain Identity, got {:?}",
                values[0]
            );
        }
        let ex1 = extract_clip(
            &s,
            &sk,
            1,
            &ClipExtractConfig {
                clock_check: ClockCheck::F32Strict {
                    collapse_collisions: false,
                },
                ..Default::default()
            },
        )
        .expect("-0.0 timestamp must canonicalize to +0.0 under F32Strict");
        assert!(ex1.raw.joints[0].translation.is_some());
    }

    // 6. Guards: invalid morph instance, Slerp on Vec3, cyclic hierarchy, and Lossy NaN/scaled shear.
    {
        let mut s = Scene::new();
        s.space = SceneSpace::GLTF;
        let root = s.add_root_node(make_tr_node(
            "root",
            [0.0; 3],
            [0.0, 0.0, 0.0, 1.0],
            [1.0; 3],
        ));
        s.animations.push(AnimationClip::new(
            1.0,
            vec![AnimationChannel::new(
                AnimationTarget::NodeTranslation(root),
                AnimationInterpolation::Slerp,
                vec![0.0, 1.0],
                AnimationValues::Vec3(vec![[0.0; 3], [1.0, 0.0, 0.0]]),
            )],
        ));
        s.animations.push(AnimationClip::new(
            1.0,
            vec![AnimationChannel::new(
                AnimationTarget::SparseMorphWeight {
                    instance: baozi::scene::MeshInstanceId::new(99),
                    target_index: 0,
                },
                AnimationInterpolation::Linear,
                vec![0.0, 1.0],
                AnimationValues::Scalar(vec![0.0, 1.0]),
            )],
        ));
        let sk = extract_skeleton(&s, &SkeletonConfig::default()).unwrap();
        assert!(matches!(
            extract_clip(&s, &sk, 0, &ClipExtractConfig::default()),
            Err(BridgeError::UnsupportedInterpolation { .. })
        ));
        assert!(matches!(
            extract_clip(&s, &sk, 1, &ClipExtractConfig::default()),
            Err(BridgeError::InvalidMorphBinding { .. })
        ));

        // Cyclic back-edge A -> B -> A must be rejected by strict hierarchy check!
        let mut cyc = Scene::new();
        cyc.space = SceneSpace::GLTF;
        let a = cyc.add_root_node(make_tr_node("a", [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3]));
        let b = cyc
            .add_child_node(
                a,
                make_tr_node("b", [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3]),
            )
            .unwrap();
        cyc[b].children.push(a);
        assert!(matches!(
            extract_skeleton(&cyc, &SkeletonConfig::default()),
            Err(BridgeError::InvalidScene(_))
        ));

        // Lossy absolute error budget catches skewed matrix even when try_to_trs orthogonalizes it,
        // and rejects NaN limit!
        let mut skewed = Scene::new();
        skewed.space = SceneSpace::GLTF;
        let mut n = Node::new();
        n.transform = AuthoredTransform::Matrix(BMat4::from_cols_array_2d([
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 2_000_000.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]));
        skewed.add_root_node(n);
        assert!(matches!(
            extract_skeleton(
                &skewed,
                &SkeletonConfig {
                    transform_policy: TransformDecomposePolicy::Lossy {
                        max_reconstruction_error: Some(f64::NAN),
                    },
                    ..Default::default()
                },
            ),
            Err(BridgeError::InvalidLossyErrorLimit(_))
        ));
        assert!(matches!(
            extract_skeleton(
                &skewed,
                &SkeletonConfig {
                    transform_policy: TransformDecomposePolicy::Lossy {
                        max_reconstruction_error: Some(0.01),
                    },
                    ..Default::default()
                },
            ),
            Err(BridgeError::LossyTransformErrorExceeded { .. })
        ));
    }
}
