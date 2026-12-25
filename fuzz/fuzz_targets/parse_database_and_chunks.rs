#![no_main]
#![forbid(unsafe_code)]

use libfuzzer_sys::fuzz_target;
use prepose::{
    BulkChunkView, ChunkProvider, ClipBindingRef, ClipView, DatabaseLimits, DatabaseView,
    JointVelocity, LocalPose, SampleTime, ValidationLimits,
};

struct SingleChunkProvider<'a>(Option<BulkChunkView<'a>>);

impl ChunkProvider for SingleChunkProvider<'_> {
    fn get_chunk(&self, chunk_id: u32) -> Option<BulkChunkView<'_>> {
        self.0.filter(|c| c.chunk_id() == chunk_id)
    }
}

fn assert_finite_pose(pose: prepose::LocalPoseRef<'_>) {
    for j in 0..pose.joint_count() {
        let tf = pose.transform(j);
        assert!(
            tf.translation.is_finite() && tf.rotation.is_finite() && tf.scale.is_finite(),
            "non-finite TRS output from DatabaseView"
        );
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

    let _ = DatabaseView::parse_with_limits(data, strict_db);
    let _ = BulkChunkView::parse_with_limits(data, strict_db);
    let _ = DatabaseView::parse_with_limits(data, relaxed_db);
    let _ = BulkChunkView::parse_with_limits(data, relaxed_db);

    // Reserve 4 independent query bytes before the length headers so query parameters
    // do not alias 16-byte-aligned container lengths.
    if data.len() < 8 {
        return;
    }
    let q_clip = data[0];
    let q_frame = data[1];
    let q_frac = data[2];
    let q_joint = data[3];
    let dir_len = usize::from(u16::from_le_bytes([data[4], data[5]]));
    let chunk_len = usize::from(u16::from_le_bytes([data[6], data[7]]));
    let rest_bytes = &data[8..];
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
        u32::from(q_clip) % db.clip_count()
    };
    let last_frame = hdr.logical_frames.saturating_sub(1);
    let rand_frame = if hdr.logical_frames == 0 {
        0
    } else {
        u32::from(q_frame) % hdr.logical_frames
    };
    let seg_tail = (rand_frame | 15).min(last_frame);
    let times = [
        SampleTime::new(rand_frame, u16::from(q_frac).wrapping_mul(257)),
        SampleTime::new(seg_tail, 32_768),
        SampleTime::new(last_frame, 49_152),
    ];
    let mounted = SingleChunkProvider(chunk);

    for provider in [&() as &dyn ChunkProvider, &mounted as &dyn ChunkProvider] {
        for t in times {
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
                let j = usize::from(q_joint) % jcount;
                if let Ok((tf, _)) = db.sample_joint(
                    clip_id,
                    hot,
                    t,
                    j,
                    Some(rest.as_ref().transform(j)),
                    provider,
                ) {
                    assert!(
                        tf.translation.is_finite()
                            && tf.rotation.is_finite()
                            && tf.scale.is_finite()
                    );
                }
            }
        }
    }
});
