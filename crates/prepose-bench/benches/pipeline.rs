//! Criterion throughput benchmarks for `prepose` runtime and `prepose-cook` compression.

#![forbid(unsafe_code)]

use core::hint::black_box;
use criterion::{Criterion, criterion_group, criterion_main};
use glam::{Affine3A, Mat4, Quat, Vec3};
use prepose::{
    BlendLayer, BlendModeConfig, ClipBindingRef, ClipView, CompiledLodMask, DualQuat,
    JointVelocity, LocalPose, PoseAccumulator, PoseBlender, PoseWriter, SampleTime,
    ScaleInheritance, SimdMode, SkeletonView, Transform, local_to_dual_quats, local_to_model_lod,
    local_to_skinning_matrices,
};
use prepose_bench::{SplitMix64, cook_fixture, make_humanoid_fixture};

struct SliceWriter<'a>(&'a mut [Transform]);

impl PoseWriter for SliceWriter<'_> {
    #[inline]
    fn write_rotation(&mut self, joint: usize, rotation: Quat) {
        self.0[joint].rotation = rotation;
    }
    #[inline]
    fn write_translation(&mut self, joint: usize, translation: Vec3) {
        self.0[joint].translation = translation;
    }
    #[inline]
    fn write_scale(&mut self, joint: usize, scale: Vec3) {
        self.0[joint].scale = scale;
    }
}

fn bench_decode_and_blend(c: &mut Criterion) {
    let fixture = make_humanoid_fixture(65, 120, 0xCAFE_BABE, false);
    let report = cook_fixture(&fixture);
    let clip = ClipView::parse(&report.bytes).unwrap();
    let rest_pose = LocalPose::from_transforms(&fixture.skeleton.rest_pose);
    let binding = ClipBindingRef::Identity { joint_count: 65 };
    let sk = SkeletonView {
        parents: &fixture.skeleton.parents,
        rest_pose: rest_pose.as_ref(),
        skeleton_hash: clip.header().skeleton_hash,
    };

    let mut group = c.benchmark_group("prepose_65_joints");

    // 1. Sequential decompression into AoSoA<8>
    let mut pose_out = LocalPose::identity(65, false);
    let mut frame_cursor = 0_u32;
    group.bench_function("sample_pose_sequential", |b| {
        b.iter(|| {
            let t = SampleTime::new(frame_cursor % 120, 16_384);
            frame_cursor = frame_cursor.wrapping_add(1);
            clip.sample_pose(
                black_box(t),
                binding,
                Some(rest_pose.as_ref()),
                &mut pose_out.as_mut(),
            )
            .unwrap();
            black_box(&pose_out);
        });
    });

    // 2. Random-access Motion Matching scrubbing across 120 frames
    let mut rng = SplitMix64::new(0xDEAD_BEEF);
    let random_times: Vec<SampleTime> = (0..1024)
        .map(|_| {
            SampleTime::new(
                (rng.next_u64() % 120) as u32,
                (rng.next_u64() & 0xFFFF) as u16,
            )
        })
        .collect();
    let mut idx = 0_usize;
    group.bench_function("sample_pose_random_scrub", |b| {
        b.iter(|| {
            let t = random_times[idx & 1023];
            idx = idx.wrapping_add(1);
            clip.sample_pose(
                black_box(t),
                binding,
                Some(rest_pose.as_ref()),
                &mut pose_out.as_mut(),
            )
            .unwrap();
            black_box(&pose_out);
        });
    });

    // 3. Direct AoS PoseWriter (zero staging buffer handoff)
    let mut aos = vec![Transform::IDENTITY; 65];
    group.bench_function("sample_pose_writer_aos", |b| {
        b.iter(|| {
            let mut w = SliceWriter(&mut aos);
            clip.sample_pose_writer(
                black_box(SampleTime::new(42, 32_768)),
                binding,
                Some(rest_pose.as_ref()),
                &mut w,
            )
            .unwrap();
            black_box(&aos);
        });
    });

    // 4. O(1) single-joint decode (e.g. foot / hand query)
    group.bench_function("sample_joint_o1", |b| {
        b.iter(|| {
            let tf = clip
                .sample_joint(
                    black_box(SampleTime::new(67, 20_000)),
                    black_box(37),
                    Some(fixture.skeleton.rest_pose[37]),
                )
                .unwrap();
            black_box(tf);
        });
    });

    // 5. Analytic velocity decode
    let mut vels = vec![JointVelocity::ZERO; 65];
    group.bench_function("sample_with_velocity", |b| {
        b.iter(|| {
            clip.sample_with_velocity(
                black_box(SampleTime::new(33, 12_345)),
                binding,
                Some(rest_pose.as_ref()),
                &mut pose_out.as_mut(),
                vels.as_mut_slice(),
            )
            .unwrap();
            black_box(&vels);
        });
    });

    // 6. 4-layer wide-SIMD blend (Auto vs Scalar4)
    let mut p0 = LocalPose::identity(65, false);
    let mut p1 = LocalPose::identity(65, false);
    let mut p2 = LocalPose::identity(65, false);
    let mut p3 = LocalPose::identity(65, false);
    for (p, f) in [(&mut p0, 10), (&mut p1, 35), (&mut p2, 70), (&mut p3, 95)] {
        clip.sample_pose(
            SampleTime::new(f, 16_384),
            binding,
            Some(rest_pose.as_ref()),
            &mut p.as_mut(),
        )
        .unwrap();
    }
    let layers = [
        BlendLayer {
            pose: p0.as_ref(),
            weight: 0.4,
            joint_mask: None,
            coverage_mask: None,
        },
        BlendLayer {
            pose: p1.as_ref(),
            weight: 0.3,
            joint_mask: None,
            coverage_mask: None,
        },
        BlendLayer {
            pose: p2.as_ref(),
            weight: 0.2,
            joint_mask: None,
            coverage_mask: None,
        },
        BlendLayer {
            pose: p3.as_ref(),
            weight: 0.1,
            joint_mask: None,
            coverage_mask: None,
        },
    ];
    let mut acc = PoseAccumulator::new(65, false);
    for (name, mode) in [
        ("blend_4layers_auto", SimdMode::Auto),
        ("blend_4layers_scalar4", SimdMode::Scalar4),
    ] {
        let cfg = BlendModeConfig {
            simd_mode: mode,
            ..Default::default()
        };
        group.bench_function(name, |b| {
            b.iter(|| {
                PoseBlender::blend_layers(
                    black_box(&layers),
                    rest_pose.as_ref(),
                    &cfg,
                    &mut acc.as_mut(),
                    &mut pose_out.as_mut(),
                )
                .unwrap();
                black_box(&pose_out);
            });
        });
    }

    // 7. Fast-path FK -> skinning matrices / LOD / Dual Quats
    let mut models = vec![Affine3A::IDENTITY; 65];
    let mut mats = vec![Mat4::IDENTITY; 65];
    let lod = CompiledLodMask::compile(&fixture.skeleton.parents, &[4, 8, 12, 16]).unwrap();
    let palette: Vec<u16> = (0..65).collect();
    let mut dqs = vec![DualQuat::IDENTITY; 65];

    group.bench_function("fk_skinning_matrices_65", |b| {
        b.iter(|| {
            local_to_skinning_matrices(
                &sk,
                black_box(p0.as_ref()),
                Affine3A::IDENTITY,
                Affine3A::IDENTITY,
                ScaleInheritance::FullAffine,
                &fixture.inverse_bind,
                &mut models,
                &mut mats,
            )
            .unwrap();
            black_box(&mats);
        });
    });

    group.bench_function("fk_lod_subset_active", |b| {
        b.iter(|| {
            local_to_model_lod(
                &sk,
                black_box(p0.as_ref()),
                lod.active_joints(),
                Affine3A::IDENTITY,
                ScaleInheritance::FullAffine,
                &mut models,
            )
            .unwrap();
            black_box(&models);
        });
    });

    group.bench_function("fk_dual_quats_65", |b| {
        b.iter(|| {
            local_to_dual_quats(
                &sk,
                black_box(p0.as_ref()),
                Affine3A::IDENTITY,
                Affine3A::IDENTITY,
                &palette,
                &fixture.inverse_bind,
                &mut models,
                &mut dqs,
            )
            .unwrap();
            black_box(&dqs);
        });
    });

    group.finish();
}

fn bench_offline_cook(c: &mut Criterion) {
    let mut group = c.benchmark_group("prepose_cook");
    group.sample_size(10);
    // CookConfig has no thread switch. Install the same cook in a single-worker
    // Rayon pool for serial timing. With --no-default-features it is fully serial.
    #[cfg(feature = "parallel")]
    let serial = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    for (joints, frames) in [(24, 75), (65, 120), (128, 64)] {
        let input = make_humanoid_fixture(joints, frames, 0xCAFE_BABE, false);
        let name = format!("cook_{joints}j_{frames}f");
        let cook = || cook_fixture(black_box(&input));
        group.bench_function(format!("{name}_serial"), |b| {
            #[cfg(feature = "parallel")]
            b.iter(|| serial.install(cook));
            #[cfg(not(feature = "parallel"))]
            b.iter(cook);
        });
        #[cfg(feature = "parallel")]
        group.bench_function(format!("{name}_parallel"), |b| b.iter(cook));
    }
    group.finish();
}

criterion_group!(benches, bench_decode_and_blend, bench_offline_cook);
criterion_main!(benches);
