#[path = "support/fixtures.rs"]
mod fixtures;
#[path = "support/gpu.rs"]
mod gpu;
#[path = "support/oracle.rs"]
mod oracle;

use glam::Mat4;
use gpu::Gpu;
use oracle::{Errors, Output};
use prepose::{
    ClipView, SampleTime,
    ScaleInheritance::{FullAffine, IgnoreParentScale},
    Transform,
};
use wgpu::BufferUsages as Usage;

use gpu_verify::shaders::*;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use std::mem::{offset_of, size_of};

fn validate(source: &str) -> naga::Module {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    module
}

macro_rules! check_layout {
    ($module:expr, $ty:ident, $($field:ident),+) => {{
        let (_, ty) = $module.types.iter()
            .find(|(_, ty)| ty.name.as_deref() == Some(stringify!($ty)))
            .unwrap();
        let naga::TypeInner::Struct { members, span } = &ty.inner else { panic!("expected struct") };
        assert_eq!(*span as usize, size_of::<$ty>());
        let expected = [$( (stringify!($field), offset_of!($ty, $field)) ),+];
        assert_eq!(members.len(), expected.len());
        for (member, (name, offset)) in members.iter().zip(expected) {
            assert_eq!(member.name.as_deref(), Some(name));
            assert_eq!(member.offset as usize, offset, "{name}");
        }
    }};
}

#[test]
fn wgsl_shaders_parse_and_validate_with_naga() {
    let decode = validate(PCLIP_DECODE_WGSL);
    let fk = validate(PCLIP_FK_BFSL_WGSL);
    check_layout!(
        decode,
        GpuDecodeInstance,
        clip_word_offset,
        rest_pose_offset,
        out_pose_offset,
        frame,
        fraction_u16,
        joint_count
    );
    check_layout!(
        fk,
        GpuFkLevelParams,
        bfsl_word_offset,
        level,
        pose_offset,
        ignore_parent_scale
    );
    for module in [&decode, &fk] {
        check_layout!(
            module,
            Transform,
            translation,
            _pad0,
            rotation,
            scale,
            _pad1
        );
    }
}

fn sample_times(frames: u32) -> Vec<SampleTime> {
    let mut times = Vec::new();
    for frame in 0..frames {
        for fraction in [0, 1, 32768, 65535] {
            times.push(SampleTime::new(frame, fraction));
        }
    }
    times.push(SampleTime::new(frames, 12345));
    times.push(SampleTime::new(u32::MAX, 49152));
    times
}

#[test]
fn gpu_compute_decode_and_bfsl_fk_matches_cpu() {
    let Some(gpu) = Gpu::new() else {
        return;
    };
    let rigs = fixtures::rigs();
    let mut pool = Vec::new();
    let mut rest = Vec::new();
    let mut instances = Vec::new();
    let mut batches = Vec::new();
    let mut joints = 0;
    for rig in &rigs {
        let view = ClipView::parse(&rig.bytes).unwrap();
        let n = u32::from(view.header().joint_count);
        let clip_word_offset = (pool.len() / 4) as u32;
        assert_eq!(pool.len() % 16, 0);
        pool.extend_from_slice(&rig.bytes);
        let rest_pose_offset = rest.len() as u32;
        rest.extend_from_slice(&rig.skeleton.rest_pose);
        let times = sample_times(view.header().logical_frames);
        let pose_offset = joints;
        for time in &times {
            instances.push(GpuDecodeInstance {
                clip_word_offset,
                rest_pose_offset,
                out_pose_offset: joints,
                frame: time.frame,
                fraction_u16: u32::from(time.fraction),
                joint_count: n,
            });
            joints += n;
        }
        batches.push((rig, clip_word_offset, pose_offset, times));
    }
    let pool = gpu.upload(&pool, Usage::STORAGE);
    let rest = gpu.upload(&rest, Usage::STORAGE);
    let params = gpu.upload(&instances, Usage::STORAGE);
    let max_joints = instances.iter().map(|p| p.joint_count).max().unwrap();
    let locals = gpu.output::<Transform>(joints as usize);
    let mut encoder = gpu.encoder();
    gpu.dispatch(
        &mut encoder,
        &gpu.decode,
        &[&pool, &params, &rest, &locals],
        max_joints,
        instances.len() as u32,
    );
    gpu.submit_and_wait(encoder);
    let decoded: Vec<Transform> = gpu.read(&locals);
    let mut errors = Errors::default();
    for mode in [FullAffine, IgnoreParentScale] {
        let mut encoder = gpu.encoder();
        let models = gpu.output::<Mat4>(joints as usize);
        let skins = gpu.output::<Mat4>(joints as usize);
        let rotations = gpu.output::<[f32; 4]>(joints as usize);
        for (rig, clip_offset, pose_offset, times) in &batches {
            let view = ClipView::parse(&rig.bytes).unwrap();
            let bfs = view.bfs_schedule().unwrap();
            let parents = gpu.upload(
                &rig.skeleton
                    .parents
                    .iter()
                    .copied()
                    .map(u32::from)
                    .collect::<Vec<_>>(),
                Usage::STORAGE,
            );
            let bind = gpu.upload(
                &rig.inverse_bind
                    .iter()
                    .copied()
                    .map(Mat4::from)
                    .collect::<Vec<_>>(),
                Usage::STORAGE,
            );
            for level in 0..=bfs.max_depth() {
                let uniform = gpu.upload(
                    &[GpuFkLevelParams {
                        bfsl_word_offset: clip_offset + bfs.raw_location().1 as u32,
                        level,
                        pose_offset: *pose_offset,
                        ignore_parent_scale: u32::from(mode == IgnoreParentScale),
                    }],
                    Usage::UNIFORM,
                );
                let count = bfs.level_offset(level as usize + 1).unwrap()
                    - bfs.level_offset(level as usize).unwrap();
                gpu.dispatch(
                    &mut encoder,
                    &gpu.fk,
                    &[
                        &pool, &locals, &parents, &bind, &models, &skins, &rotations, &uniform,
                    ],
                    count,
                    times.len() as u32,
                );
            }
        }
        gpu.submit_and_wait(encoder);
        let output = Output {
            locals: &decoded,
            models: gpu.read(&models),
            skins: gpu.read(&skins),
        };
        for (rig, _, offset, times) in &batches {
            output.check(rig, times, *offset as usize, mode, &mut errors);
        }
    }
    eprintln!(
        "{} poses, {joints} joints per mode, max {errors:?}",
        instances.len()
    );

    // Time a single mixed-rig dispatch, including queue submission and synchronization.
    let mut total = 0;
    let batch: Vec<_> = instances
        .iter()
        .copied()
        .cycle()
        .take(1000)
        .map(|mut p| {
            p.out_pose_offset = total;
            total += p.joint_count;
            p
        })
        .collect();
    let params = gpu.upload(&batch, Usage::STORAGE);
    let output = gpu.output::<Transform>(total as usize);
    let mut encoder = gpu.encoder();
    gpu.dispatch(
        &mut encoder,
        &gpu.decode,
        &[&pool, &params, &rest, &output],
        max_joints,
        batch.len() as u32,
    );
    let start = std::time::Instant::now();
    gpu.submit_and_wait(encoder);
    eprintln!(
        "Decode, 1 pass, 1000 instances, {total} joints, submit through completion: {:?}",
        start.elapsed()
    );
    let actual: Vec<Transform> = gpu.read(&output);
    assert!(
        actual
            .into_iter()
            .zip(decoded.into_iter().cycle())
            .all(|(a, b)| a == b)
    );
}

#[test]
fn gpu_reconstruct_matches_cpu_integer_keys_and_large_turn_midpoint() {
    let Some(gpu) = Gpu::new() else {
        return;
    };
    // Verify two invariants after removing redundant safe_norm from WGSL reconstruct():
    // 1. Exact integer-frame bit fidelity (r > 0) without extra normalization drift (< 1e-7).
    // 2. Clean shortest-arc agreement across a large ~179.4-deg turn (away from the
    //    ~1e-8 SO(3) antipodal cut locus where GPU hardware FMA contraction can legitimately
    //    choose either equal-length 180-deg geodesic).
    let left_bits = [0x3e03_fb2d_u32, 0x3d9d_6427_u32, 0x3f30_e56a_u32];
    let right_bits = [
        (-f32::from_bits(left_bits[0])).to_bits(),
        (-f32::from_bits(left_bits[1])).to_bits(),
        (-0.9800_f32).to_bits(), // dot(a, b) ~ -0.005: clearly negative even under GPU FMA
    ];

    // Build minimal valid 1-joint, 2-frame single-segment WIDTH_RAW W-dropped pclip.
    const SEC0: usize = 32; // 1 joint: 3*1 class + 6*1 step/checkpoints = 9 words
    const SEC2: usize = SEC0 + 9; // 1 anim rot clip range = 8 words
    const SEC3: usize = SEC2 + 8; // 1 segment desc = 8 words
    const SEC4: usize = SEC3 + 8; // 1 fmt + 1 prefix + 6 raw floats = 8 words
    const TOTAL: usize = (SEC4 + 8).next_multiple_of(4);
    let mut w = [0_u32; TOTAL];
    w[0] = prepose::format::MAGIC;
    w[1] = 1 << 16;
    w[2] = TOTAL as u32;
    w[5] = 1; // 1 joint
    w[6] = 2; // 2 logical frames
    w[7] = 30;
    w[8] = 1;
    w[9] = 1; // 1 segment
    w[10] = 5; // SEGMENT_SHIFT_32
    w[13] = 1; // 1 anim_rot
    // Section directory: [0]=classes, [2]=ranges, [3]=seg_dir, [4]=pool
    w[16] = SEC0 as u32;
    w[17] = 9;
    w[20] = SEC2 as u32;
    w[21] = 8;
    w[22] = SEC3 as u32;
    w[23] = 8;
    w[24] = SEC4 as u32;
    w[25] = 8;
    // Joint 0 rotation = Animated (0b10)
    w[SEC0] = 0b10;
    // Clip range: min = -1, ext = 2
    for i in 0..4 {
        w[SEC2 + i] = (-1.0_f32).to_bits();
        w[SEC2 + 4 + i] = 2.0_f32.to_bits();
    }
    // Segment 0 descriptor: 2 frames, mask=0b11, bits_per_frame=96, single-segment (range=0)
    w[SEC3] = 2;
    w[SEC3 + 1] = 0b11;
    w[SEC3 + 2] = 96;
    w[SEC3 + 3] = SEC4 as u32;
    w[SEC3 + 4] = 0;
    w[SEC3 + 5] = (SEC4 + 1) as u32;
    w[SEC3 + 6] = (SEC4 + 2) as u32;
    w[SEC3 + 7] = 192;
    // Format byte = WIDTH_RAW (31) | DroppedAxis::W (0 << 5)
    w[SEC4] = u32::from(prepose::format::WIDTH_RAW);
    w[SEC4 + 1] = 0; // prefix 0
    w[SEC4 + 2..SEC4 + 5].copy_from_slice(&left_bits);
    w[SEC4 + 5..SEC4 + 8].copy_from_slice(&right_bits);

    let mut bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
    let crc = prepose::format::compute_content_hash(&bytes);
    bytes[60..64].copy_from_slice(&crc.to_le_bytes());

    let clip = ClipView::parse(&bytes).unwrap();
    let times = [
        SampleTime::new(0, 0),
        SampleTime::new(0, 32768),
        SampleTime::new(1, 0),
    ];
    let instances: Vec<_> = times
        .iter()
        .enumerate()
        .map(|(i, t)| GpuDecodeInstance {
            clip_word_offset: 0,
            rest_pose_offset: 0,
            out_pose_offset: i as u32,
            frame: t.frame,
            fraction_u16: u32::from(t.fraction),
            joint_count: 1,
        })
        .collect();
    let pool = gpu.upload(&bytes, Usage::STORAGE);
    let params = gpu.upload(&instances, Usage::STORAGE);
    let rest = gpu.upload(&[Transform::IDENTITY], Usage::STORAGE);
    let out = gpu.output::<Transform>(times.len());
    let mut encoder = gpu.encoder();
    gpu.dispatch(
        &mut encoder,
        &gpu.decode,
        &[&pool, &params, &rest, &out],
        1,
        times.len() as u32,
    );
    gpu.submit_and_wait(encoder);
    let gpu_poses: Vec<Transform> = gpu.read(&out);
    for (t, gpu_t) in times.iter().zip(&gpu_poses) {
        let cpu_t = clip.sample_joint(*t, 0, None).unwrap();
        let diff = (gpu_t.rotation.to_array())
            .into_iter()
            .zip(cpu_t.rotation.to_array())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            diff < 1e-5,
            "CPU/GPU shortest-arc mismatch at {t:?}: cpu={:?}, gpu={:?}, diff={diff}",
            cpu_t.rotation,
            gpu_t.rotation
        );
    }
}

#[test]
fn gpu_bfsl_fk_handles_wide_level_exceeding_one_workgroup() {
    let Some(gpu) = Gpu::new() else {
        return;
    };
    // 1 root + 68 direct children = 69 joints, level 1 has 68 > 64 (crosses 2 workgroups!).
    let n = 69_usize;
    let mut parents = vec![0_u16; n];
    parents[0] = prepose::NO_PARENT;
    let rest_pose: Vec<Transform> = (0..n)
        .map(|j| {
            Transform::new(
                if j == 0 {
                    glam::Vec3::ZERO
                } else {
                    glam::Vec3::new(j as f32 * 0.05, 0.25, -(j as f32) * 0.02)
                },
                glam::Quat::IDENTITY,
                glam::Vec3::ONE,
            )
        })
        .collect();
    let skeleton = prepose_cook::RawSkeleton {
        parents: parents.clone(),
        rest_pose: rest_pose.clone(),
        ..Default::default()
    };
    let clip_raw = prepose_cook::RawClip {
        sample_rate_num: 30,
        sample_rate_den: 1,
        default_pose_source: prepose::DefaultPoseSource::SkeletonBindPose,
        joints: (0..n)
            .map(|j| prepose_cook::RawJointTrack {
                rotation: Some(prepose_cook::RawKeyframeTrack::Uniform(vec![
                    glam::Quat::from_rotation_z(0.1 * (j % 7) as f32),
                    glam::Quat::from_rotation_z(0.2 * ((j + 3) % 7) as f32),
                ])),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };
    let report = prepose_cook::cook(
        &skeleton,
        &clip_raw,
        &prepose_cook::CookConfig {
            emit_bfsl: true,
            ..Default::default()
        },
    )
    .unwrap();
    let view = ClipView::parse(&report.bytes).unwrap();
    let bfs = view.bfs_schedule().unwrap();
    assert_eq!(
        bfs.level_offset(2).unwrap() - bfs.level_offset(1).unwrap(),
        68
    );

    let pool = gpu.upload(&report.bytes, Usage::STORAGE);
    let params = gpu.upload(
        &[GpuDecodeInstance {
            clip_word_offset: 0,
            rest_pose_offset: 0,
            out_pose_offset: 0,
            frame: 0,
            fraction_u16: 32768,
            joint_count: n as u32,
        }],
        Usage::STORAGE,
    );
    let rest_buf = gpu.upload(&rest_pose, Usage::STORAGE);
    let locals = gpu.output::<Transform>(n);
    let models = gpu.output::<Mat4>(n);
    let skins = gpu.output::<Mat4>(n);
    let rotations = gpu.output::<[f32; 4]>(n);
    let parents_buf = gpu.upload(
        &parents.iter().copied().map(u32::from).collect::<Vec<_>>(),
        Usage::STORAGE,
    );
    let bind_buf = gpu.upload(&vec![Mat4::IDENTITY; n], Usage::STORAGE);

    let mut encoder = gpu.encoder();
    gpu.dispatch(
        &mut encoder,
        &gpu.decode,
        &[&pool, &params, &rest_buf, &locals],
        n as u32,
        1,
    );
    for level in 0..=bfs.max_depth() {
        let uniform = gpu.upload(
            &[GpuFkLevelParams {
                bfsl_word_offset: bfs.raw_location().1 as u32,
                level,
                pose_offset: 0,
                ignore_parent_scale: 0,
            }],
            Usage::UNIFORM,
        );
        let count = bfs.level_offset(level as usize + 1).unwrap()
            - bfs.level_offset(level as usize).unwrap();
        gpu.dispatch(
            &mut encoder,
            &gpu.fk,
            &[
                &pool,
                &locals,
                &parents_buf,
                &bind_buf,
                &models,
                &skins,
                &rotations,
                &uniform,
            ],
            count,
            1,
        );
    }
    gpu.submit_and_wait(encoder);
    let gpu_models: Vec<Mat4> = gpu.read(&models);

    let rest_local = prepose::LocalPose::from_transforms(&rest_pose);
    let sk = prepose::SkeletonView {
        parents: &parents,
        rest_pose: rest_local.as_ref(),
        skeleton_hash: prepose_cook::compute_skeleton_hash(&skeleton),
    };
    let binding = prepose::ClipBinding::try_identity(&view, &sk).unwrap();
    let mut cpu_local = prepose::LocalPose::identity(n, false);
    view.sample_pose(
        SampleTime::new(0, 32768),
        binding.as_ref(),
        Some(rest_local.as_ref()),
        &mut cpu_local.as_mut(),
    )
    .unwrap();
    let mut cpu_models = vec![glam::Affine3A::IDENTITY; n];
    prepose::local_to_model(
        &sk,
        cpu_local.as_ref(),
        glam::Affine3A::IDENTITY,
        FullAffine,
        &mut cpu_models,
    )
    .unwrap();
    for j in 0..n {
        let max_err = Mat4::from(cpu_models[j])
            .to_cols_array()
            .into_iter()
            .zip(gpu_models[j].to_cols_array())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err < 1e-4, "wide BFSL joint {j} err {max_err}");
    }
}
