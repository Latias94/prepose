//! Cold/Hot tiered streaming animation database (`PDB0` / `PBCK`):
//! build a streaming bank, measure hot RAM savings, sample with zero-alloc
//! `HotFallback` when cold chunks are not paged in, then mount chunks for
//! `FullResident` sampling.
//!
//! Run with:
//! ```sh
//! cargo run -p prepose-cook --example streaming_database
//! ```

use glam::{Quat, Vec3};
use prepose::{
    BulkChunkView, ClipBinding, ClipView, DatabaseView, DefaultPoseSource, LocalPose, NO_PARENT,
    SampleTier, SkeletonView, Transform, sample_time_from_seconds_f64,
};
use prepose_cook::{
    CookConfig, DatabaseConfig, RawClip, RawJointTrack, RawKeyframeTrack, RawSkeleton,
    build_database, compute_skeleton_hash,
};

fn main() -> Result<(), Box<dyn core::error::Error>> {
    // Build a 12-joint chain with 2 clips (120 frames each @ 30 Hz = 4.0 s).
    let joints = 12;
    let skeleton = RawSkeleton {
        parents: (0..joints)
            .map(|j| if j == 0 { NO_PARENT } else { (j - 1) as u16 })
            .collect(),
        rest_pose: (0..joints)
            .map(|j| {
                Transform::new(
                    if j == 0 { Vec3::ZERO } else { Vec3::Y * 0.15 },
                    Quat::IDENTITY,
                    Vec3::ONE,
                )
            })
            .collect(),
        ..Default::default()
    };

    let make_clip = |freq: f32, amp: f32| RawClip {
        sample_rate_num: 30,
        sample_rate_den: 1,
        looping: true,
        default_pose_source: DefaultPoseSource::SkeletonBindPose,
        joints: (0..joints)
            .map(|j| RawJointTrack {
                rotation: Some(RawKeyframeTrack::Uniform(
                    (0..120)
                        .map(|f| {
                            let t = f as f32 / 30.0;
                            Quat::from_rotation_z(amp * (freq * t + j as f32 * 0.25).sin())
                        })
                        .collect(),
                )),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };

    let clip_a = make_clip(2.0, 0.25);
    let clip_b = make_clip(3.5, 0.35);
    let cook_cfg = CookConfig::default();

    // Build a certified PDB0 directory + hot clips + streamable PBCK cold chunks.
    let db_report = build_database(
        &[
            (&skeleton, &clip_a, &cook_cfg),
            (&skeleton, &clip_b, &cook_cfg),
        ],
        &DatabaseConfig {
            max_chunk_bytes: 8 * 1024,
            hot_anchor_stride: 8,
            medium_tier_fraction: 0.25,
        },
    )?;

    let saved_pct =
        100.0 * (1.0 - db_report.hot_total_bytes as f64 / db_report.full_standalone_bytes as f64);
    println!(
        "Standalone: {} B -> Hot RAM: {} B ({:.1}% saved) + {} PBCK chunk(s) ({} B cold)",
        db_report.full_standalone_bytes,
        db_report.hot_total_bytes,
        saved_pct,
        db_report.chunks.len(),
        db_report.cold_total_bytes,
    );
    println!(
        "Certified full-resident max ratio: {:.3}, hot-fallback max error: {:.3} mm",
        db_report.full_resident_max_ratio, db_report.hot_fallback_max_mm,
    );

    // Mount the hot directory and clip 0 zero-copy.
    let db = DatabaseView::parse(&db_report.database_header)?;
    let hot0 = ClipView::parse(&db_report.hot_clips[0])?;
    let rest_pose = LocalPose::from_transforms(&skeleton.rest_pose);
    let sk = SkeletonView {
        parents: &skeleton.parents,
        rest_pose: rest_pose.as_ref(),
        skeleton_hash: compute_skeleton_hash(&skeleton),
    };
    let binding = ClipBinding::try_identity(&hot0, &sk)?;
    let t = sample_time_from_seconds_f64(hot0.header(), 1.37)?;
    let mut pose = LocalPose::identity(joints, false);

    // 1. Before streaming finishes, pass `()` as ChunkProvider -> graceful HotFallback.
    let tier_cold = db.sample_pose(
        0,
        hot0,
        t,
        binding.as_ref(),
        Some(rest_pose.as_ref()),
        &(),
        &mut pose.as_mut(),
    )?;
    assert_eq!(tier_cold, SampleTier::HotFallback);

    // 2. Mount the streamed PBCK chunks and sample again -> FullResident certified quality.
    let mounted: Vec<Option<BulkChunkView<'_>>> = db_report
        .chunks
        .iter()
        .map(|blob| BulkChunkView::parse(&blob.bytes).map(Some))
        .collect::<Result<_, _>>()?;
    let tier_resident = db.sample_pose(
        0,
        hot0,
        t,
        binding.as_ref(),
        Some(rest_pose.as_ref()),
        mounted.as_slice(),
        &mut pose.as_mut(),
    )?;
    assert_eq!(tier_resident, SampleTier::FullResident);

    println!(
        "Sample tiers verified: unmounted={:?}, mounted={:?}, tip rotation={:?}",
        tier_cold,
        tier_resident,
        pose.as_ref().rotation(joints - 1)
    );
    Ok(())
}
