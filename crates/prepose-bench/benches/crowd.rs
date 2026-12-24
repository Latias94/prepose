//! Streaming crowd workloads and a long serial FK chain.
#![forbid(unsafe_code)]

use core::hint::black_box;
use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use glam::{Affine3A, Mat4, Vec3};
use prepose::{
    BlendLayer, BlendModeConfig, ClipBindingRef, ClipView, LocalPose, PoseAccumulator, PoseBlender,
    SampleTime, ScaleInheritance, SkeletonView, local_to_model_lod, local_to_skinning_matrices,
};
use prepose_bench::{
    SplitMix64, cook_fixture, make_deep_chain_fixture, make_humanoid_fixture, smooth_cos,
    smooth_sin,
};
use prepose_cook::RawKeyframeTrack;

const JOINTS: usize = 65;
const FRAMES: u32 = 120;
const BANK: usize = 16;
const BINDING: ClipBindingRef<'static> = ClipBindingRef::Identity {
    joint_count: JOINTS,
};

fn bank_clip(seed: u64) -> Vec<u8> {
    let mut f = make_humanoid_fixture(JOINTS, FRAMES as usize, seed, false);
    f.config.default_precision = prepose_cook::BonePrecisionPreset::PrecisionContact;
    f.config.per_bone_precision.clear();
    // Animate secondary offsets too, so the compressed bank streams substantial
    // data even when rotations on the distal joints fold to constants.
    let mut rng = SplitMix64::new(seed);
    for (j, track) in f.clip.joints.iter_mut().enumerate().skip(1) {
        let base = f.skeleton.rest_pose[j].translation;
        let phase = rng.next_signed_f32();
        let samples = (0..FRAMES)
            .map(|frame| {
                let u = phase + frame as f32 / FRAMES as f32;
                base + 0.025 * Vec3::new(smooth_sin(u), smooth_cos(2. * u), smooth_sin(3. * u))
            })
            .collect();
        // Small non-uniform stretches exercise the full TRS decode path.
        track.scale = Some(RawKeyframeTrack::Uniform(
            (0..FRAMES)
                .map(|frame| {
                    let u = phase + frame as f32 / FRAMES as f32;
                    Vec3::ONE
                        + 0.08 * Vec3::new(smooth_cos(3. * u), smooth_sin(2. * u), smooth_cos(u))
                })
                .collect(),
        ));
        track.translation = Some(RawKeyframeTrack::Uniform(samples));
    }
    cook_fixture(&f).bytes
}

struct Character {
    clip: usize,
    time: SampleTime,
    pose: LocalPose,
    models: [Affine3A; JOINTS],
    skin: [Mat4; JOINTS],
}

fn bench_crowd(c: &mut Criterion) {
    let fixture = make_humanoid_fixture(JOINTS, FRAMES as usize, 0, false);
    let bank: Vec<_> = (0..BANK)
        .map(|i| bank_clip(0xCAFE_0000 + i as u64))
        .collect();
    eprintln!(
        "Crowd bank: {} bytes in {BANK} clips",
        bank.iter().map(Vec::len).sum::<usize>()
    );
    let clips: Vec<_> = bank
        .iter()
        .map(|bytes| ClipView::parse(bytes).unwrap())
        .collect();
    let rest = LocalPose::from_transforms(&fixture.skeleton.rest_pose);
    let sk = SkeletonView {
        parents: &fixture.skeleton.parents,
        rest_pose: rest.as_ref(),
        skeleton_hash: clips[0].header().skeleton_hash,
    };
    let active: Vec<u16> = (0..16).collect(); // A parent-closed prefix.
    let mut a = LocalPose::identity(JOINTS, true);
    let mut b = LocalPose::identity(JOINTS, true);
    let mut acc = PoseAccumulator::new(JOINTS, true);
    let config = BlendModeConfig::default();
    for (name, full) in [("crowd_full_pipeline", true), ("crowd_lod_fastlane", false)] {
        let mut group = c.benchmark_group(name);
        group.sample_size(10);
        for count in [500, 1000, 2000] {
            let mut rng = SplitMix64::new(0xC0FFEE);
            let mut characters: Vec<_> = (0..count)
                .map(|_| Character {
                    clip: rng.next_u64() as usize % BANK,
                    time: SampleTime::new(
                        (rng.next_u64() % u64::from(FRAMES)) as u32,
                        rng.next_u64() as u16,
                    ),
                    pose: LocalPose::identity(JOINTS, true),
                    models: [Affine3A::IDENTITY; JOINTS],
                    skin: [Mat4::IDENTITY; JOINTS],
                })
                .collect();
            group.throughput(Throughput::Elements(count as u64));
            group.bench_function(count.to_string(), |bencher| {
                bencher.iter(|| {
                    for ch in &mut characters {
                        ch.time.frame = (ch.time.frame + 1) % FRAMES;
                        let first = &clips[ch.clip];
                        if full {
                            let second = &clips[(ch.clip + 7) % BANK];
                            let later = SampleTime::new((ch.time.frame + 41) % FRAMES, 32768);
                            first
                                .sample_pose(ch.time, BINDING, Some(rest.as_ref()), &mut a.as_mut())
                                .unwrap();
                            second
                                .sample_pose(later, BINDING, Some(rest.as_ref()), &mut b.as_mut())
                                .unwrap();
                            let layers = [
                                BlendLayer {
                                    pose: a.as_ref(),
                                    weight: 0.6,
                                    joint_mask: None,
                                    coverage_mask: None,
                                },
                                BlendLayer {
                                    pose: b.as_ref(),
                                    weight: 0.4,
                                    joint_mask: None,
                                    coverage_mask: None,
                                },
                            ];
                            PoseBlender::blend_layers(
                                &layers,
                                rest.as_ref(),
                                &config,
                                &mut acc.as_mut(),
                                &mut ch.pose.as_mut(),
                            )
                            .unwrap();
                            local_to_skinning_matrices(
                                &sk,
                                ch.pose.as_ref(),
                                Affine3A::IDENTITY,
                                Affine3A::IDENTITY,
                                ScaleInheritance::FullAffine,
                                &fixture.inverse_bind,
                                &mut ch.models,
                                &mut ch.skin,
                            )
                            .unwrap();
                            black_box(&ch.skin);
                        } else {
                            first
                                .sample_pose(
                                    ch.time,
                                    BINDING,
                                    Some(rest.as_ref()),
                                    &mut ch.pose.as_mut(),
                                )
                                .unwrap();
                            local_to_model_lod(
                                &sk,
                                ch.pose.as_ref(),
                                &active,
                                Affine3A::IDENTITY,
                                ScaleInheritance::FullAffine,
                                &mut ch.models,
                            )
                            .unwrap();
                            black_box(&ch.models);
                        }
                    }
                })
            });
        }
        group.finish();
    }
}

fn bench_deep_chain(c: &mut Criterion) {
    let f = make_deep_chain_fixture(256, 1000);
    let report = cook_fixture(&f);
    let clip = ClipView::parse(&report.bytes).unwrap();
    let rest = LocalPose::from_transforms(&f.skeleton.rest_pose);
    let sk = SkeletonView {
        parents: &f.skeleton.parents,
        rest_pose: rest.as_ref(),
        skeleton_hash: clip.header().skeleton_hash,
    };
    let mut pose = LocalPose::identity(256, false);
    let sample = |t, pose: &mut LocalPose| {
        clip.sample_pose(
            t,
            ClipBindingRef::Identity { joint_count: 256 },
            Some(rest.as_ref()),
            &mut pose.as_mut(),
        )
        .unwrap()
    };
    let mut group = c.benchmark_group("deep_chain_256x1000");
    let mut rng = SplitMix64::new(0xCAFE_BABE);
    group.bench_function("sample_pose_random_scrub", |b| {
        b.iter(|| {
            sample(
                SampleTime::new((rng.next_u64() % 1000) as u32, rng.next_u64() as u16),
                &mut pose,
            );
            black_box(&pose);
        })
    });
    sample(SampleTime::new(511, 32768), &mut pose);
    let mut models = [Affine3A::IDENTITY; 256];
    let mut skin = [Mat4::IDENTITY; 256];
    group.bench_function("local_to_skinning_matrices", |b| {
        b.iter(|| {
            local_to_skinning_matrices(
                &sk,
                black_box(pose.as_ref()),
                Affine3A::IDENTITY,
                Affine3A::IDENTITY,
                ScaleInheritance::FullAffine,
                &f.inverse_bind,
                &mut models,
                &mut skin,
            )
            .unwrap();
            black_box(&skin);
        })
    });
    group.finish();
}

criterion_group!(benches, bench_crowd, bench_deep_chain);
criterion_main!(benches);
