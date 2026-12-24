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
