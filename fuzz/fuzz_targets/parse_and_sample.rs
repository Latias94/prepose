#![no_main]
#![forbid(unsafe_code)]

use libfuzzer_sys::fuzz_target;
use prepose::{
    ClipBindingRef, ClipView, JointVelocity, LocalPose, RootTime, SampleTime, ValidationLimits,
};

fn assert_finite_pose(pose: prepose::LocalPoseRef<'_>) {
    for b in pose.tr_blocks() {
        for arr in [&b.tx, &b.ty, &b.tz, &b.rx, &b.ry, &b.rz, &b.rw] {
            for &v in arr {
                assert!(v.is_finite(), "non-finite TR output from validated ClipView");
            }
        }
    }
    if !pose.all_scales_unit()
        && let Some(scales) = pose.scale_blocks()
    {
        for b in scales {
            for arr in [&b.sx, &b.sy, &b.sz] {
                for &v in arr {
                    assert!(
                        v.is_finite(),
                        "non-finite scale output from validated ClipView"
                    );
                }
            }
        }
    }
}

fuzz_target!(|data: &[u8]| {
    // 1. Strict checksum-verified parse must never panic.
    let strict_limits = ValidationLimits {
        max_bytes: 512 * 1024,
        max_joints: 256,
        max_scalars: 128,
        max_frames: 4096,
        max_segments: 256,
        verify_checksum: true,
    };
    let _ = ClipView::parse_with_limits(data, strict_limits);

    // 2. Checksum-relaxed parse lets libFuzzer mutate bitstreams, segment descriptors,
    //    ranges, and TLV metadata deeply without stalling on CRC32C.
    let fuzz_limits = ValidationLimits {
        verify_checksum: false,
        ..strict_limits
    };
    let Ok(clip) = ClipView::parse_with_limits(data, fuzz_limits) else {
        return;
    };

    let hdr = clip.header();
    let jcount = usize::from(hdr.joint_count);
    let binding = ClipBindingRef::Identity {
        joint_count: hdr.joint_count,
    };

    let rest = LocalPose::identity(jcount, true);
    let mut out = LocalPose::identity(jcount, true);
    let mut vels = vec![JointVelocity::ZERO; jcount];

    // Derive deterministic query timestamps from tail bytes.
    let b0 = data.last().copied().unwrap_or(0) as u32;
    let b1 = data.get(data.len().saturating_sub(2)).copied().unwrap_or(0) as u16;
    let frame = if hdr.logical_frames == 0 {
        0
    } else {
        b0 % hdr.logical_frames
    };
    let t0 = SampleTime::new(frame, b1.wrapping_mul(257));
    let t1 = SampleTime::new(hdr.logical_frames.saturating_sub(1), 32_768);

    for t in [SampleTime::ZERO, t0, t1] {
        if clip
            .sample_pose(t, binding, Some(rest.as_ref()), &mut out.as_mut())
            .is_ok()
        {
            assert_finite_pose(out.as_ref());
        }

        if clip
            .sample_with_velocity(
                t,
                binding,
                Some(rest.as_ref()),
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

        if clip
            .sample_smoothed_velocity(
                t,
                2,
                binding,
                Some(rest.as_ref()),
                vels.as_mut_slice(),
            )
            .is_ok()
        {
            for v in &vels {
                assert!(v.linear.is_finite() && v.angular.is_finite());
            }
        }
    }

    if jcount > 0 {
        let j = (b0 as usize) % jcount;
        if let Ok(tf) = clip.sample_joint(t0, j as u16, None) {
            assert!(
                tf.translation.is_finite()
                    && tf.rotation.is_finite()
                    && tf.scale.is_finite()
            );
        }
    }

    if hdr.has_root_motion() {
        if let Ok(delta) = clip.sample_root_delta(RootTime::new(-1, t0), RootTime::new(1, t1)) {
            assert!(delta.translation.is_finite() && delta.rotation.is_finite());
        }
    }

    if hdr.has_scalar_curves() && hdr.scalar_track_count > 0 {
        let mut scalars = vec![0.0_f32; usize::from(hdr.scalar_track_count)];
        if clip.sample_scalars(t0, &mut scalars).is_ok() {
            for s in scalars {
                assert!(s.is_finite());
            }
        }
    }

    let _ = clip.bounding_spheres();
    let _ = clip.bfs_schedule();
});
