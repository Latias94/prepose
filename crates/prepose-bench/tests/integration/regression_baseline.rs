//! Frozen size and object-space precision gates for generated and external rigs.
#![forbid(unsafe_code)]

use base64::{Engine, engine::general_purpose::STANDARD};
use glam::{Affine3A, Quat, Vec3};
use prepose::{
    ClipBindingRef, ClipView, LocalPose, NO_PARENT, SampleTime, ScaleInheritance, SkeletonView,
    Transform, local_to_model, math,
};
use prepose_bench::{
    gltf_loader::{LoadedGltfClip, TestRig, build_test_glb, load_glb_bytes, load_gltf_path},
    make_deep_chain_fixture, make_humanoid_fixture,
};
use prepose_cook::{
    CookConfig, CookReport, PrecisionOutcome, RawInterpolation, RawKeyframeTrack, cook,
};
use serde_json::{Value, json};
use std::{env, fs, path::Path};

const FIXTURES: [(TestRig, &[u8]); 2] = [
    (
        TestRig::HumanoidStride,
        include_bytes!("../../fixtures/humanoid_stride.glb"),
    ),
    (
        TestRig::MechanicalStepSpline,
        include_bytes!("../../fixtures/mechanical_step_spline.glb"),
    ),
];

fn metrics(report: CookReport) -> Value {
    let clip = ClipView::parse(&report.bytes).unwrap();
    let header = clip.header();
    assert_eq!(report.precision_outcome, PrecisionOutcome::Certified);
    assert!(report.max_normalized_error_ratio <= 1.0);
    json!({
        "joint_count":header.joint_count,
        "frame_count":header.logical_frames,
        "raw_bytes_estimate":report.raw_bytes_estimate,
        "packed_bytes":report.bytes.len(),
        "compression_ratio":report.compression_ratio,
        "max_normalized_error_ratio":report.max_normalized_error_ratio,
        "max_shell_error_mm":report.max_bone_error_mm(),
        "outcome":format!("{:?}",report.precision_outcome),
    })
}

#[test]
fn regression_baseline_size_and_precision_gate() {
    let mut current = serde_json::Map::new();
    for (name, fixture) in [
        (
            "humanoid_24x75_rigid",
            make_humanoid_fixture(24, 75, 0xCAFE_BABE, false),
        ),
        (
            "humanoid_65x120_rigid",
            make_humanoid_fixture(65, 120, 0xCAFE_BABE, false),
        ),
        (
            "humanoid_65x120_scaled",
            make_humanoid_fixture(65, 120, 0xCAFE_BABE, true),
        ),
        (
            "humanoid_128x64_rigid",
            make_humanoid_fixture(128, 64, 0xCAFE_BABE, false),
        ),
        ("deep_chain_64x90", make_deep_chain_fixture(64, 90)),
    ] {
        let report = cook(&fixture.skeleton, &fixture.clip, &fixture.config).unwrap();
        current.insert(name.into(), metrics(report));
    }
    for (_, bytes) in FIXTURES {
        let clips = load_glb_bytes(bytes).unwrap();
        assert_eq!(clips.len(), 1);
        let f = &clips[0];
        let report = cook(&f.skeleton, &f.clip, &CookConfig::default()).unwrap();
        current.insert(format!("glb_{}", f.name), metrics(report));
    }
    assert_eq!(current.len(), 7);
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("baselines/v0.1.0_regression.json");
    if env::var("PREPOSE_UPDATE_BASELINES").as_deref() == Ok("1") {
        fs::write(
            path,
            format!("{}\n", serde_json::to_string_pretty(&current).unwrap()),
        )
        .unwrap();
        return;
    }
    let frozen: serde_json::Map<String, Value> =
        serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    assert!(current.keys().eq(frozen.keys()), "Fixture set changed");
    for (name, actual) in current {
        let baseline = &frozen[&name];
        for field in [
            "joint_count",
            "frame_count",
            "raw_bytes_estimate",
            "outcome",
        ] {
            assert_eq!(actual[field], baseline[field], "{name}: {field}");
        }
        let limit = (baseline["packed_bytes"].as_u64().unwrap() as f64 * 1.03).ceil() as usize;
        let size = actual["packed_bytes"].as_u64().unwrap() as usize;
        assert!(
            size <= limit,
            "{name}: {size} bytes exceeds {limit} bytes (3% headroom)"
        );
    }
}

#[test]
fn external_corpus_dir_sweep() {
    let Some(root) = env::var_os("PREPOSE_CORPUS_DIR").filter(|s| !s.is_empty()) else {
        eprintln!("PREPOSE_CORPUS_DIR not set; skipping external corpus sweep");
        return;
    };
    let mut pending = vec![std::path::PathBuf::from(root)];
    let mut count = 0;
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
            let entry = entry.unwrap();
            let path = entry.path();
            let kind = entry.file_type().unwrap();
            if kind.is_dir() {
                pending.push(path);
                continue;
            }
            if !kind.is_file()
                || !path
                    .extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|ext| {
                        ext.eq_ignore_ascii_case("glb") || ext.eq_ignore_ascii_case("gltf")
                    })
            {
                continue;
            }
            let clips = load_gltf_path(&path).unwrap();
            if clips.is_empty() {
                eprintln!("{}: no skeletal animation", path.display());
            }
            for f in clips {
                let id = format!("{} / {}", path.display(), f.name);
                let report = cook(&f.skeleton, &f.clip, &CookConfig::default())
                    .unwrap_or_else(|e| panic!("{id}: {e}"));
                let clip = ClipView::parse(&report.bytes).unwrap_or_else(|e| panic!("{id}: {e:?}"));
                eprintln!(
                    "{id}: {} joints, {} frames, {} bytes, {:.6} mm, ratio {:.6}, {:?}",
                    clip.header().joint_count,
                    clip.header().logical_frames,
                    report.total_bytes,
                    report.max_bone_error_mm(),
                    report.max_normalized_error_ratio,
                    report.precision_outcome
                );
                assert_eq!(
                    report.precision_outcome,
                    PrecisionOutcome::Certified,
                    "{id}"
                );
                count += 1;
            }
        }
    }
    eprintln!("Certified {count} external clips");
}

// Reconstruct authored grid values independently of the imported channels.
fn reference_frames(rig: TestRig, f: &LoadedGltfClip) -> Vec<Vec<Transform>> {
    let joint = |node: usize| f.original_to_topo[node].unwrap() as usize;
    match rig {
        TestRig::HumanoidStride => {
            let src = make_humanoid_fixture(24, 60, 0x5741_4c4b, false);
            let mut frames = vec![f.skeleton.rest_pose.clone(); 60];
            for (i, track) in src.clip.joints.iter().enumerate() {
                let j = joint(23 - i);
                assert_eq!(f.inverse_bind[j], src.inverse_bind[i]);
                assert_eq!(f.skeleton.rest_pose[j], src.skeleton.rest_pose[i]);
                let parent = src.skeleton.parents[i];
                assert_eq!(
                    f.skeleton.parents[j],
                    if parent == NO_PARENT {
                        NO_PARENT
                    } else {
                        joint(23 - parent as usize) as u16
                    }
                );
                let Some(RawKeyframeTrack::Uniform(rotations)) = &track.rotation else {
                    panic!("Missing authored rotation")
                };
                for (k, frame) in frames.iter_mut().enumerate() {
                    let [x, y, z, w] = rotations[k].to_array().map(f64::from);
                    let norm = math::sqrt_f64((x * x + y * y) + (z * z + w * w));
                    frame[j].rotation = Quat::from_array([x, y, z, w].map(|v| (v / norm) as f32));
                    if let Some(RawKeyframeTrack::Uniform(t)) = &track.translation {
                        frame[j].translation = t[k];
                    }
                }
            }
            frames
        }
        TestRig::MechanicalStepSpline => {
            assert_eq!(
                f.skeleton
                    .parents
                    .iter()
                    .filter(|&&p| p == NO_PARENT)
                    .count(),
                2
            );
            assert!(matches!(
                f.clip.joints[joint(11)].translation,
                Some(RawKeyframeTrack::Sparse {
                    interpolation: RawInterpolation::Step,
                    ..
                })
            ));
            assert!(matches!(
                f.clip.joints[joint(5)].scale,
                Some(RawKeyframeTrack::Sparse {
                    interpolation: RawInterpolation::CubicSpline,
                    ..
                })
            ));
            assert!(f.clip.joints[joint(4)].translation.is_none());
            (0..=60)
                .map(|frame| {
                    let mut pose = f.skeleton.rest_pose.clone();
                    pose[joint(11)].translation.x = [0., 0.2, -0.1, 0.3, 0.][frame / 15];
                    let i = (frame / 15).min(3);
                    let u = (frame - 15 * i) as f64 / 15.;
                    let keys = [1_f32, 1.3, 0.8, 1.2, 1.].map(f64::from);
                    // The authored Hermite derivatives are per second, keys 0.5 s apart.
                    let h = u * u * (3. - 2. * u);
                    let left = 0.5 * u * (1. - u) * (1. - u);
                    let right = 0.5 * u * u * (u - 1.);
                    pose[joint(5)].scale = Vec3::new(
                        ((1. - h) * keys[i] + h * keys[i + 1] + left * 0.4 - right * 0.25) as f32,
                        (1. + right * 0.1) as f32,
                        (f64::from(0.9_f32) + left * 0.1) as f32,
                    );
                    pose
                })
                .collect()
        }
    }
}

fn shell_error(a: Affine3A, b: Affine3A, radius: f32) -> f32 {
    assert!(a.is_finite() && b.is_finite());
    let delta = a.matrix3 - b.matrix3;
    let cols = [delta.x_axis, delta.y_axis, delta.z_axis].map(Vec3::from);
    // Bound the displacement over the entire shell using ||E^T E||_infinity.
    let bound = cols
        .map(|x| {
            cols.map(|y| math::vec3_dot(x, y).abs())
                .into_iter()
                .sum::<f32>()
        })
        .into_iter()
        .fold(0., f32::max);
    math::vec3_length((a.translation - b.translation).into()) + radius * math::sqrt_f32(bound)
}

#[test]
fn gltf_fixtures_roundtrip_and_non_topological_remap() {
    for (rig, bytes) in FIXTURES {
        assert!(build_test_glb(rig) == bytes, "Stale GLB fixture: {rig:?}");
        let clips = load_glb_bytes(bytes).unwrap();
        let f = &clips[0];
        let parents = &f.skeleton.parents;
        let n = parents.len();
        assert_eq!(
            n,
            match rig {
                TestRig::HumanoidStride => 24,
                TestRig::MechanicalStepSpline => 12,
            }
        );
        assert!(f.original_to_topo[0] > f.original_to_topo[1]);
        assert!(
            parents
                .iter()
                .enumerate()
                .all(|(i, &p)| p == NO_PARENT || (p as usize) < i)
        );
        let config = CookConfig::default();
        let report = cook(&f.skeleton, &f.clip, &config).unwrap();
        assert_eq!(report.precision_outcome, PrecisionOutcome::Certified);
        let clip = ClipView::parse(&report.bytes).unwrap();
        let frames = reference_frames(rig, f);
        assert_eq!(clip.header().logical_frames as usize, frames.len());
        let rest = LocalPose::from_transforms(&f.skeleton.rest_pose);
        let sk = SkeletonView {
            parents,
            rest_pose: rest.as_ref(),
            skeleton_hash: clip.header().skeleton_hash,
        };
        let mut radii = vec![config.default_precision.rule().shell_radius; n];
        for j in (0..n).rev() {
            if parents[j] == NO_PARENT {
                continue;
            }
            let p = parents[j] as usize;
            for x in frames
                .iter()
                .map(|frame| frame[j])
                .chain([f.skeleton.rest_pose[j]])
            {
                radii[p] = radii[p]
                    .max(math::vec3_length(x.translation) + radii[j] * x.scale.abs().max_element());
            }
        }
        let mut decoded = LocalPose::identity(n, true);
        let mut expected = vec![Affine3A::IDENTITY; n];
        let mut actual = expected.clone();
        let mut worst = 0_f32;
        for t in 0..2 * frames.len() - 1 {
            let mut source = frames[t / 2].clone();
            if t % 2 == 1 {
                // Playback interpolates the resampled grid, holding STEP channels.
                for (j, (a, b)) in source.iter_mut().zip(&frames[t / 2 + 1]).enumerate() {
                    if !matches!(
                        f.clip.joints[j].translation,
                        Some(RawKeyframeTrack::Sparse {
                            interpolation: RawInterpolation::Step,
                            ..
                        })
                    ) {
                        a.translation = math::vec3_lerp(a.translation, b.translation, 0.5);
                    }
                    a.rotation = math::quat_nlerp(a.rotation, b.rotation, 0.5);
                    a.scale = math::vec3_lerp(a.scale, b.scale, 0.5);
                }
            }
            let time = SampleTime::new((t / 2) as u32, if t % 2 == 1 { 32768 } else { 0 });
            clip.sample_pose(
                time,
                ClipBindingRef::Identity { joint_count: n },
                Some(rest.as_ref()),
                &mut decoded.as_mut(),
            )
            .unwrap();
            let reference = LocalPose::from_transforms(&source);
            for (pose, out) in [(&reference, &mut expected), (&decoded, &mut actual)] {
                local_to_model(
                    &sk,
                    pose.as_ref(),
                    Affine3A::IDENTITY,
                    ScaleInheritance::FullAffine,
                    out,
                )
                .unwrap();
            }
            for j in 0..n {
                worst = worst.max(shell_error(expected[j], actual[j], radii[j]));
            }
        }
        // The cooker takes the maximum of f64 and runtime f32 FK. Allow half a
        // micrometre for their rounding difference on these metre-scale rigs.
        assert!(
            (f64::from(worst) - report.max_bone_error_m).abs() < 5e-7,
            "{}: runtime {worst} m vs cooker {} m",
            f.name,
            report.max_bone_error_m
        );
    }
}

#[test]
fn gltf_embedded_and_sibling_buffers_and_bind_fallback() {
    let glb = gltf::binary::Glb::from_slice(FIXTURES[0].1).unwrap();
    let mut doc: Value = serde_json::from_slice(&glb.json).unwrap();
    let bin = glb.bin.unwrap();
    // Change the root rest transform without changing its authored inverse bind.
    // This distinguishes the authored accessor from a synthesized rest inverse.
    doc["nodes"][23]["translation"] = json!([2.0, 0.95, 0.0]);
    doc["buffers"][0]["uri"] = json!(format!(
        "data:application/octet-stream;base64,{}",
        STANDARD.encode(&bin)
    ));
    let embedded = load_glb_bytes(&serde_json::to_vec(&doc).unwrap()).unwrap();
    let root = embedded[0].original_to_topo[23].unwrap() as usize;
    assert_eq!(embedded[0].inverse_bind[root].translation.x, 0.);
    assert_eq!(embedded[0].original_to_topo[24], None);

    doc["skins"][0]
        .as_object_mut()
        .unwrap()
        .remove("inverseBindMatrices");
    doc["nodes"][23]["scale"] = json!([2., 1., 0.5]);
    doc["buffers"][0]["uri"] = json!("stride%20data.bin");
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("gltf-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("stride.gltf");
    let buffer = dir.join("stride data.bin");
    fs::write(&path, serde_json::to_vec(&doc).unwrap()).unwrap();
    fs::write(&buffer, &bin).unwrap();
    let external = load_gltf_path(&path).unwrap();
    let f = &external[0];
    assert_eq!(f.inverse_bind[root].translation.x, -1.);
    assert_eq!(f.inverse_bind[root].matrix3.z_axis.z, 2.);
    assert_eq!(f.original_to_topo, embedded[0].original_to_topo);
    fs::write(&buffer, &bin[..8]).unwrap();
    assert!(load_gltf_path(&path).is_err());
    fs::remove_file(path).unwrap();
    fs::remove_file(buffer).unwrap();
    fs::remove_dir(dir).unwrap();
}
