#![no_main]
#![forbid(unsafe_code)]

use libfuzzer_sys::fuzz_target;
use prepose::{
    BulkChunkView, ClipBindingRef, ClipView, DatabaseLimits, DatabaseView, JointVelocity,
    LocalPose, SampleTime, ValidationLimits,
};

fn assert_finite_pose(pose: prepose::LocalPoseRef<'_>) {
    for b in pose.tr_blocks() {
        for arr in [&b.tx, &b.ty, &b.tz, &b.rx, &b.ry, &b.rz, &b.rw] {
            for &v in arr {
                assert!(v.is_finite(), "non-finite TR output from DatabaseView");
            }
        }
    }
    if !pose.all_scales_unit()
        && let Some(scales) = pose.scale_blocks()
    {
        for b in scales {
            for arr in [&b.sx, &b.sy, &b.sz] {
                for &v in arr {
                    assert!(v.is_finite(), "non-finite scale output from DatabaseView");
                }
            }
        }
    }
}

fuzz_target!(|data: &[u8]| {
    let strict_db = DatabaseLimits {
        max_bytes: 512 * 1024,
        max_clips: 256,
        max_chunks: 256,
        max_segments: 1024,
        verify_checksum: true,
    };
    let relaxed_db = DatabaseLimits {
        verify_checksum: false,
        ..strict_db
    };
    let relaxed_clip = ValidationLimits {
        max_bytes: 512 * 1024,
        max_joints: 128,
        max_scalars: 64,
        max_frames: 2048,
        max_segments: 256,
        verify_checksum: false,
    };

    // 1. Direct container fuzzing on the full buffer.
    let _ = DatabaseView::parse_with_limits(data, strict_db);
    let _ = BulkChunkView::parse_with_limits(data, strict_db);
    let _ = DatabaseView::parse_with_limits(data, relaxed_db);
    let _ = BulkChunkView::parse_with_limits(data, relaxed_db);

    // 2. Three-way split: [dir_len: u16, chunk_len: u16, dir..., chunk..., hot_clip...].
    if data.len() < 4 {
        return;
    }
    let dir_len = usize::from(u16::from_le_bytes([data[0], data[1]]));
    let chunk_len = usize::from(u16::from_le_bytes([data[2], data[3]]));
    let rest_bytes = &data[4..];
    if dir_len > rest_bytes.len() || chunk_len > rest_bytes.len() - dir_len {
        return;
    }
    let (dir_bytes, tail) = rest_bytes.split_at(dir_len);
    let (chunk_bytes, hot_bytes) = tail.split_at(chunk_len);

    let Ok(db) = DatabaseView::parse_with_limits(dir_bytes, relaxed_db) else {
        return;
    };
    let chunk = BulkChunkView::parse_with_limits(chunk_bytes, relaxed_db).ok();
    let Ok(hot) = ClipView::parse_with_limits(hot_bytes, relaxed_clip) else {
        return;
    };

    let hdr = hot.header();
    let jcount = usize::from(hdr.joint_count);
    let binding = ClipBindingRef::Identity {
        joint_count: jcount,
    };
    let rest = LocalPose::identity(jcount, true);
    let mut out = LocalPose::identity(jcount, true);
    let mut vels = vec![JointVelocity::ZERO; jcount];

    let clip_id = if db.clip_count() == 0 {
        0
    } else {
        u32::from(data.last().copied().unwrap_or(0)) % db.clip_count()
    };
    let frame = if hdr.logical_frames == 0 {
        0
    } else {
        u32::from(data[0]) % hdr.logical_frames
    };
    let t = SampleTime::new(frame, u16::from(data[1]).wrapping_mul(257));
    let mounted = [chunk];

    for provider in [
        &() as &dyn prepose::ChunkProvider,
        &mounted as &dyn prepose::ChunkProvider,
    ] {
        if db
            .sample_pose(
                clip_id,
                hot,
                t,
                binding,
                Some(rest.as_ref()),
                provider,
                &mut out.as_mut(),
            )
            .is_ok()
        {
            assert_finite_pose(out.as_ref());
        }
        if db
            .sample_with_velocity(
                clip_id,
                hot,
                t,
                binding,
                Some(rest.as_ref()),
                provider,
                &mut out.as_mut(),
                vels.as_mut_slice(),
            )
            .is_ok()
        {
            assert_finite_pose(out.as_ref());
            for v in &vels {
                assert!(v.linear.is_finite() && v.angular.is_finite());
            }
        }
        if jcount > 0 {
            let j = usize::from(data[2]) % jcount;
            if let Ok((tf, _)) = db.sample_joint(clip_id, hot, t, j, None, provider) {
                assert!(
                    tf.translation.is_finite()
                        && tf.rotation.is_finite()
                        && tf.scale.is_finite()
                );
            }
        }
    }
});
