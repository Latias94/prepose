//! Certified multi-clip streaming workload. Set PREPOSE_LARGE_DB_FRAMES to
//! override the total frame count (100,000 in bench mode, 96 in test mode).
#![forbid(unsafe_code)]

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use prepose::{
    BulkChunkView, ClipBindingRef, ClipView, DatabaseView, LocalPose, SampleTier, SampleTime,
};
use prepose_bench::{SplitMix64, make_humanoid_fixture};
use prepose_cook::{DatabaseConfig, build_database};
use std::{hint::black_box, time::Instant};

const JOINTS: usize = 24;
const QUERIES: usize = 4096;

fn bench_large_db(c: &mut Criterion) {
    let bench = std::env::args().any(|arg| arg == "--bench")
        && !std::env::args().any(|arg| arg == "--test");
    let frames =
        std::env::var("PREPOSE_LARGE_DB_FRAMES").map_or(if bench { 100_000 } else { 96 }, |s| {
            s.parse::<usize>()
                .expect("PREPOSE_LARGE_DB_FRAMES must be an integer")
        });
    assert!(frames > 0, "PREPOSE_LARGE_DB_FRAMES must be positive");
    let count = frames.div_ceil(400).max(2).min(frames);
    let inputs: Vec<_> = (0..count)
        .map(|i| {
            let n = frames / count + usize::from(i < frames % count);
            make_humanoid_fixture(JOINTS, n, 0xCAFE_0000 + i as u64, false)
        })
        .collect();
    let rest = LocalPose::from_transforms(&inputs[0].skeleton.rest_pose);
    let entries: Vec<_> = inputs
        .iter()
        .map(|f| (&f.skeleton, &f.clip, &f.config))
        .collect();
    // Time the whole offline build once, including both tiers' decode certification.
    let start = Instant::now();
    let bank = build_database(&entries, &DatabaseConfig::default()).unwrap();
    let elapsed = start.elapsed().as_secs_f64();
    drop(inputs);
    eprintln!(
        "{count} clips, {frames} frames, cook + pack + certify {elapsed:.3} s ({:.0} frames/s)",
        frames as f64 / elapsed
    );
    eprintln!(
        "Wire bytes: dense {}, resident {} (directory {}, hot clips {}), cold {} in {} pages",
        bank.full_standalone_bytes,
        bank.hot_total_bytes,
        bank.database_header.len(),
        bank.hot_total_bytes - bank.database_header.len(),
        bank.cold_total_bytes,
        bank.chunks.len()
    );
    let db = DatabaseView::parse(&bank.database_header).unwrap();
    let hot: Vec<_> = bank
        .hot_clips
        .iter()
        .map(|bytes| ClipView::parse(bytes).unwrap())
        .collect();
    let pages: Vec<_> = bank
        .chunks
        .iter()
        .map(|chunk| Some(BulkChunkView::parse(&chunk.bytes).unwrap()))
        .collect();
    let binding = ClipBindingRef::Identity {
        joint_count: JOINTS,
    };
    let mut pose = LocalPose::identity(JOINTS, false);
    let mut rng = SplitMix64::new(0xCAFE_DB00);
    // Shuffle balanced quartiles independently of the actual clip/time chosen.
    let mut trace: Vec<_> = (0..QUERIES)
        .map(|i| {
            let id = rng.next_u64() as usize % count;
            let frame = rng.next_u64() as u32 % hot[id].header().logical_frames;
            (id, SampleTime::new(frame, rng.next_u64() as u16), i % 4)
        })
        .collect();
    for i in (1..QUERIES).rev() {
        trace.swap(i, rng.next_u64() as usize % (i + 1));
    }
    let mut group = c.benchmark_group(format!("large_db_{frames}_frames"));
    group.throughput(Throughput::Elements(1));
    for misses in 0..=2 {
        // A miss evicts both endpoints of a request, even across page seams.
        let mut sample = |(id, time, quartile): (usize, SampleTime, usize)| {
            let mounted = if quartile < misses {
                &[][..]
            } else {
                pages.as_slice()
            };
            let tier = db
                .sample_pose(
                    id as u32,
                    hot[id],
                    time,
                    binding,
                    Some(rest.as_ref()),
                    mounted,
                    &mut pose.as_mut(),
                )
                .unwrap();
            black_box(&pose);
            tier
        };
        for &query in &trace {
            assert_eq!(
                sample(query),
                if query.2 < misses {
                    SampleTier::HotFallback
                } else {
                    SampleTier::FullResident
                }
            );
        }
        let mut cursor = 0;
        group.bench_function(format!("random_pose_{}pct_miss", misses * 25), |b| {
            b.iter(|| {
                let query = trace[cursor];
                cursor = (cursor + 1) % QUERIES;
                sample(black_box(query))
            })
        });
    }
    group.finish();
}

criterion_group!(benches, bench_large_db);
criterion_main!(benches);
