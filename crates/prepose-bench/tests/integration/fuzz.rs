//! Untrusted-input `proptest` fuzzing: arbitrary bytes, cooked-clip byte mutations, and extreme times.
//!
//! Guarantees 0 panics and 0 `NaN`/non-finite leaks on any accepted `ClipView`.

use prepose::{
    ClipBindingRef, ClipView, JointVelocity, LocalPose, RootTime, SampleTime, Transform,
    ValidationLimits, root_time_from_seconds_f64, sample_time_from_seconds_f64,
    sample_time_from_ticks,
};
use prepose_bench::{cook_fixture, make_humanoid_fixture, proptest_cases};
use proptest::prelude::*;

fn exercise_parsed_clip(clip: &ClipView<'_>, extra_time: SampleTime) {
    let h = clip.header();
    let j = h.joint_count as usize;
    let s = h.scalar_track_count as usize;

    // Cap runtime test buffer sizes under tiny limits used below
    let rest = LocalPose::identity(j, true);
    let mut pose = LocalPose::identity(j, true);
    let mut vels = vec![JointVelocity::ZERO; j];
    let mut scalars = vec![0.0_f32; s];
    let binding = ClipBindingRef::Identity { joint_count: j };

    for time in [
        SampleTime::ZERO,
        SampleTime::new(0, 32_768),
        extra_time,
        SampleTime::new(h.logical_frames / 2, 16_384),
        SampleTime::new(h.logical_frames.saturating_sub(1), 65_535),
        SampleTime::new(u32::MAX, u16::MAX),
    ] {
        if clip
            .sample_pose(time, binding, Some(rest.as_ref()), &mut pose.as_mut())
            .is_ok()
        {
            for idx in 0..j {
                assert!(
                    pose.as_ref().transform(idx).is_finite(),
                    "non-finite transform at joint {idx}"
                );
            }
        }
        if j > 0
            && let Ok(tf) = clip.sample_joint(time, j - 1, Some(Transform::IDENTITY))
        {
            assert!(tf.is_finite());
        }
        if clip
            .sample_with_velocity(
                time,
                binding,
                Some(rest.as_ref()),
                &mut pose.as_mut(),
                vels.as_mut_slice(),
            )
            .is_ok()
        {
            for idx in 0..j {
                assert!(pose.as_ref().transform(idx).is_finite());
            }
            for v in &vels {
                assert!(v.linear.is_finite() && v.angular.is_finite());
            }
        }
        if clip
            .sample_smoothed_velocity(time, 2, binding, Some(rest.as_ref()), vels.as_mut_slice())
            .is_ok()
        {
            for v in &vels {
                assert!(v.linear.is_finite() && v.angular.is_finite());
            }
        }
        if let Ok((rt, rq)) = clip.sample_root(time) {
            assert!(rt.is_finite() && rq.is_finite());
        }
        if let Ok(d) = clip.sample_root_delta(RootTime::new(-2, time), RootTime::new(3, time)) {
            assert!(d.translation.is_finite() && d.rotation.is_finite());
        }
        if s > 0 {
            if clip.sample_scalars(time, &mut scalars).is_ok() {
                assert!(scalars.iter().all(|v| v.is_finite()));
            }
            if let Ok(v) = clip.sample_scalar(time, s - 1) {
                assert!(v.is_finite());
            }
        }
    }
    if h.segment_count > 0 {
        let _ = clip.segment_desc(0);
        if let Some(b) = clip.segment_bounds(0) {
            assert!(b.center.is_finite() && b.radius.is_finite() && b.radius >= 0.0);
        }
    }
    let _ = clip.bfs_schedule();
}

#[test]
fn fuzz_arbitrary_untrusted_bytes_never_panic() {
    let mut runner = proptest::test_runner::TestRunner::new(ProptestConfig {
        cases: proptest_cases(64),
        ..ProptestConfig::default()
    });
    let limits = ValidationLimits {
        max_bytes: 16 * 1024,
        max_joints: 256,
        max_scalars: 256,
        max_frames: 1024,
        max_segments: 128,
        verify_checksum: false,
    };
    runner
        .run(&prop::collection::vec(any::<u8>(), 0..2048), |buf| {
            if let Ok(clip) = ClipView::parse_with_limits(&buf, limits) {
                exercise_parsed_clip(&clip, SampleTime::new(7, 12_345));
            }
            Ok(())
        })
        .unwrap();
}

#[test]
fn fuzz_mutated_valid_pclip_never_panics_or_leaks_nan() {
    let fixture = make_humanoid_fixture(12, 40, 0xF00D_1234, true);
    let valid_bytes = cook_fixture(&fixture).bytes;

    let mut runner = proptest::test_runner::TestRunner::new(ProptestConfig {
        cases: proptest_cases(64),
        ..ProptestConfig::default()
    });
    let limits_no_crc = ValidationLimits {
        verify_checksum: false,
        ..ValidationLimits::default()
    };
    let strategy = (
        prop::collection::vec((0..valid_bytes.len(), any::<u8>()), 1..8),
        0..=4_usize,
        any::<bool>(),
        0..40_u32,
        any::<u16>(),
    );
    runner
        .run(&strategy, |(edits, pad_prefix, truncate, frame, frac)| {
            let mut buf = vec![0xEE_u8; pad_prefix];
            buf.extend_from_slice(&valid_bytes);
            for (pos, val) in edits {
                buf[pad_prefix + pos] = val;
            }
            let slice = if truncate && buf.len() > pad_prefix + 4 {
                &buf[pad_prefix..buf.len() - 3]
            } else {
                &buf[pad_prefix..]
            };
            let t = SampleTime::new(frame, frac);
            // Both checksum-verified and checksum-skipped untrusted parses must be safe
            if let Ok(clip) = ClipView::parse(slice) {
                exercise_parsed_clip(&clip, t);
            }
            if let Ok(clip) = ClipView::parse_with_limits(slice, limits_no_crc) {
                exercise_parsed_clip(&clip, t);
            }
            Ok(())
        })
        .unwrap();
}

#[test]
fn fuzz_extreme_time_conversions_never_panic() {
    let fixture = make_humanoid_fixture(8, 37, 0xAAAA_5555, false);
    let bytes = cook_fixture(&fixture).bytes;
    let clip = ClipView::parse(&bytes).unwrap();
    let header = clip.header();

    let mut runner = proptest::test_runner::TestRunner::new(ProptestConfig {
        cases: proptest_cases(64),
        ..ProptestConfig::default()
    });
    runner
        .run(
            &(any::<u64>(), any::<u64>(), any::<f64>()),
            |(tick, tps, secs)| {
                if let Ok(st) = sample_time_from_ticks(header, tick, tps) {
                    let tf = clip.sample_joint(st, 0, Some(Transform::IDENTITY)).unwrap();
                    assert!(tf.is_finite());
                }
                if let Ok(st) = sample_time_from_seconds_f64(header, secs) {
                    let tf = clip.sample_joint(st, 0, Some(Transform::IDENTITY)).unwrap();
                    assert!(tf.is_finite());
                }
                if let Ok(rt) = root_time_from_seconds_f64(header, secs) {
                    let _ = clip.sample_root_delta(RootTime::ZERO, rt);
                }
                Ok(())
            },
        )
        .unwrap();
}
