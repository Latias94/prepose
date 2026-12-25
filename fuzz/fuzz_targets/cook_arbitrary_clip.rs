#![no_main]
#![forbid(unsafe_code)]

use glam::{Quat, Vec3};
use libfuzzer_sys::fuzz_target;
use prepose::{ClipBindingRef, ClipView, LocalPose, SampleError, SampleTime, Transform, NO_PARENT};
use prepose_cook::{
    cook, diagnose_clip, CookConfig, RawClip, RawJointTrack, RawKeyframeTrack, RawSkeleton,
};

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn u8(&mut self) -> u8 {
        let b = self.data.get(self.pos).copied().unwrap_or(0);
        self.pos = self.pos.saturating_add(1);
        b
    }
    fn f32(&mut self) -> f32 {
        let mut bytes = [0u8; 4];
        for slot in &mut bytes {
            *slot = self.u8();
        }
        f32::from_le_bytes(bytes)
    }
    fn vec3(&mut self) -> Vec3 {
        Vec3::new(self.f32(), self.f32(), self.f32())
    }
    fn quat(&mut self) -> Quat {
        Quat::from_xyzw(self.f32(), self.f32(), self.f32(), self.f32())
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 8 {
        return;
    }
    let mut cur = Cursor::new(data);
    let joint_count = usize::from(cur.u8() % 8).max(1);
    let frame_count = usize::from(cur.u8() % 12);
    let flags = cur.u8();

    let mut parents = Vec::with_capacity(joint_count);
    let mut rest_pose = Vec::with_capacity(joint_count);
    for j in 0..joint_count {
        let p = if j == 0 || (cur.u8() & 7) == 0 {
            NO_PARENT
        } else {
            u16::from(cur.u8()) % (j as u16)
        };
        parents.push(p);
        rest_pose.push(Transform::new(cur.vec3(), cur.quat(), cur.vec3()));
    }
    let skeleton = RawSkeleton {
        parents,
        rest_pose,
        ..Default::default()
    };

    let mut joints = Vec::with_capacity(joint_count);
    for _ in 0..joint_count {
        let mask = cur.u8();
        let translation = (mask & 1 != 0)
            .then(|| RawKeyframeTrack::Uniform((0..frame_count).map(|_| cur.vec3()).collect()));
        let rotation = (mask & 2 != 0)
            .then(|| RawKeyframeTrack::Uniform((0..frame_count).map(|_| cur.quat()).collect()));
        let scale = (mask & 4 != 0)
            .then(|| RawKeyframeTrack::Uniform((0..frame_count).map(|_| cur.vec3()).collect()));
        joints.push(RawJointTrack {
            translation,
            rotation,
            scale,
        });
    }

    let clip = RawClip {
        sample_rate_num: if flags & 1 != 0 { 30 } else { 60 },
        sample_rate_den: 1,
        looping: flags & 2 != 0,
        joints,
        ..Default::default()
    };

    // Asset diagnostics must never panic on arbitrary raw inputs.
    let _ = diagnose_clip(&skeleton, &clip);

    let cfg = CookConfig {
        max_working_bytes: 2 * 1024 * 1024,
        ..CookConfig::default()
    };
    let Ok(report) = cook(&skeleton, &clip, &cfg) else {
        return;
    };

    // Any accepted cook output MUST parse cleanly under strict checksum validation.
    let view = ClipView::parse(&report.bytes).expect("cooked clip must parse cleanly");
    let binding = ClipBindingRef::Identity {
        joint_count: usize::from(view.header().joint_count),
    };
    let rest = LocalPose::from_transforms(&skeleton.rest_pose);
    let mut out = LocalPose::identity(joint_count, true);

    if view.header().logical_frames == 0 {
        let err = view
            .sample_pose(
                SampleTime::ZERO,
                binding,
                Some(rest.as_ref()),
                &mut out.as_mut(),
            )
            .expect_err("zero-frame cooked clip must return EmptyClip");
        assert_eq!(err, SampleError::EmptyClip);
        return;
    }

    view.sample_pose(
        SampleTime::ZERO,
        binding,
        Some(rest.as_ref()),
        &mut out.as_mut(),
    )
    .expect("non-empty cooked clip must sample cleanly");
    for j in 0..out.as_ref().joint_count() {
        let tf = out.as_ref().transform(j);
        assert!(
            tf.translation.is_finite() && tf.rotation.is_finite() && tf.scale.is_finite(),
            "non-finite TRS output from cooked clip"
        );
    }
});
