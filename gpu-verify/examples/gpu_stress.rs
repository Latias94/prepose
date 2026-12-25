//! Native decode and BFSL stress test. Timings include submission and the device fence,
//! excluding command recording, initial uploads, warm-up and sparse CPU readback.
#![forbid(unsafe_code)]

#[path = "../tests/support/fixtures.rs"]
mod fixtures;
#[path = "../tests/support/gpu.rs"]
mod gpu;
#[path = "../tests/support/oracle.rs"]
mod oracle;

use glam::Mat4;
use gpu::Gpu;
use gpu_verify::shaders::{GpuDecodeInstance, GpuFkLevelParams};
use prepose::{ClipView, SampleTime, ScaleInheritance, Transform};
use std::time::Instant;
use wgpu::{Buffer, BufferUsages as Usage};

// Pack just the sampled rows into a small copy buffer before mapping it.
fn read_rows<T: bytemuck::Pod>(gpu: &Gpu, src: &Buffer, rows: &[usize], joints: usize) -> Vec<T> {
    let stride = (joints * size_of::<T>()) as u64;
    let packed = gpu.upload(
        &vec![0u8; stride as usize * rows.len()],
        Usage::COPY_SRC | Usage::COPY_DST,
    );
    let mut encoder = gpu.encoder();
    for (dst, &row) in rows.iter().enumerate() {
        encoder.copy_buffer_to_buffer(
            src,
            row as u64 * stride,
            &packed,
            dst as u64 * stride,
            stride,
        );
    }
    gpu.submit_and_wait(encoder);
    gpu.read(&packed)
}

fn stress_inputs(clip: ClipView<'_>, rows: usize) -> (Vec<GpuDecodeInstance>, [usize; 12]) {
    let n = usize::from(clip.header().joint_count);
    let instances: Vec<_> = (0..rows)
        .map(|i| GpuDecodeInstance {
            clip_word_offset: 0,
            rest_pose_offset: 0,
            out_pose_offset: (i * n) as u32,
            frame: (i as u32 * 17) % clip.header().logical_frames,
            fraction_u16: (i as u32 * 40503) & 65535,
            joint_count: n as u32,
        })
        .collect();
    // Interpolate across both segment boundaries and the loop seam.
    assert_eq!(
        (clip.header().logical_frames, clip.header().segment_shift),
        (41, 4)
    );
    let [first, second, seam] = [15, 31, 40].map(|frame| {
        instances
            .iter()
            .position(|i| i.frame == frame && i.fraction_u16 != 0)
            .expect("missing segment boundary sample")
    });
    let sample = [
        0,
        1,
        first,
        second,
        seam,
        63,
        64,
        rows / 4,
        rows / 2,
        rows * 3 / 4,
        rows - 2,
        rows - 1,
    ];
    (instances, sample)
}

fn stress(gpu: &Gpu, rig: &fixtures::Rig, rows: usize) {
    let clip = ClipView::parse(&rig.bytes).unwrap();
    let bfs = clip.bfs_schedule().unwrap();
    let n = rig.skeleton.parents.len();
    let (instances, sample) = stress_inputs(clip, rows);
    let pool = gpu.upload(&rig.bytes, Usage::STORAGE);
    let params = gpu.upload(&instances, Usage::STORAGE);
    let rest = gpu.upload(&rig.skeleton.rest_pose, Usage::STORAGE);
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
    let locals = gpu.output::<Transform>(n * rows);
    let models = gpu.output::<Mat4>(n * rows);
    let skins = gpu.output::<Mat4>(n * rows);
    let rotations = gpu.output::<[f32; 4]>(n * rows);
    let levels: Vec<_> = (0..=bfs.max_depth())
        .map(|level| {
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
            (count, uniform)
        })
        .collect();
    let sizes = [
        &pool, &params, &rest, &parents, &bind, &locals, &models, &skins, &rotations,
    ]
    .map(Buffer::size);
    println!(
        "{rows} instances x {n} joints, SSBO bytes [pool, instances, rest, parents, bind, locals, models, skins, rotations] = {sizes:?}, total {}",
        sizes.iter().sum::<u64>()
    );
    let encode = |mut encoder: wgpu::CommandEncoder, decode: bool, fk: bool| {
        if decode {
            gpu.dispatch(
                &mut encoder,
                &gpu.decode,
                &[&pool, &params, &rest, &locals],
                n as u32,
                rows as u32,
            );
        }
        if fk {
            for (count, uniform) in &levels {
                gpu.dispatch(
                    &mut encoder,
                    &gpu.fk,
                    &[
                        &pool, &locals, &parents, &bind, &models, &skins, &rotations, uniform,
                    ],
                    *count,
                    rows as u32,
                );
            }
        }
        encoder.finish()
    };
    gpu.submit_commands_and_wait(encode(gpu.encoder(), true, true));
    for (name, decode, fk) in [
        ("decode", true, false),
        ("BFSL", false, true),
        ("combined", true, true),
    ] {
        let mut times = [std::time::Duration::ZERO; 9];
        for t in &mut times {
            let commands = encode(gpu.encoder(), decode, fk);
            let start = Instant::now();
            gpu.submit_commands_and_wait(commands);
            *t = start.elapsed();
        }
        times.sort_unstable();
        println!(
            "{rows} {name} median submit + wait (9 runs) = {:.3} ms",
            times[4].as_secs_f64() * 1000.0
        );
    }
    // A missed write in this pass must not inherit a valid timed result.
    let mut verify = gpu.encoder();
    for output in [&locals, &models, &skins, &rotations] {
        verify.clear_buffer(output, 0, None);
    }
    gpu.submit_commands_and_wait(encode(verify, true, true));

    let times =
        sample.map(|i| SampleTime::new(instances[i].frame, instances[i].fraction_u16 as u16));
    oracle::Output {
        locals: &read_rows(gpu, &locals, &sample, n),
        models: read_rows(gpu, &models, &sample, n),
        skins: read_rows(gpu, &skins, &sample, n),
    }
    .check(
        rig,
        &times,
        0,
        ScaleInheritance::FullAffine,
        &mut oracle::Errors::default(),
    );
}

const ROW_COUNTS: [usize; 3] = [1_000, 10_000, 50_000];

fn rigid_fixture() -> fixtures::Rig {
    // A 24-joint body keeps even the largest matrix array under the portable
    // 128 MiB storage binding limit, with one dispatch per BFSL level.
    fixtures::rigs()
        .into_iter()
        .find(|r| r.name == "rigid")
        .unwrap()
}

fn main() {
    let Some(gpu) = Gpu::new() else { return };
    let rig = rigid_fixture();
    for rows in ROW_COUNTS {
        stress(&gpu, &rig, rows);
    }
}

#[test]
fn spot_checks_cross_every_rigid_segment_end() {
    let rig = rigid_fixture();
    let clip = ClipView::parse(&rig.bytes).unwrap();
    assert!(clip.header().is_loop_wrap());
    for rows in ROW_COUNTS {
        let (instances, sample) = stress_inputs(clip, rows);
        let mut end = 0;
        for segment in 0..clip.header().segment_count {
            end += u32::from(clip.segment_desc(segment).unwrap().frame_count);
            assert!(
                sample.iter().any(|&row| {
                    let instance = instances[row];
                    instance.frame == end - 1 && instance.fraction_u16 != 0
                }),
                "missing frame {} at {rows} rows",
                end - 1
            );
        }
    }
}
