//! Rest geometry and source keys. All distances are in metres, Y up, Z forward.
use glam::{Affine3A, Quat, Vec3};
use prepose::{
    DefaultPoseSource, LocalPose, NO_PARENT, ScaleInheritance, SkeletonView, Transform,
    local_to_model, math,
};
use prepose_cook::{
    BonePrecisionPreset, CookConfig, RawClip, RawJointTrack, RawKeyframeTrack::Uniform,
    RawRootMotion, RawScalarTrack, RawSkeleton,
};

pub(crate) fn rotation(x: f32, y: f32, z: f32) -> Quat {
    math::quat_safe_norm(
        Quat::from_xyzw(x * 0.5, y * 0.5, z * 0.5, 1.),
        Quat::IDENTITY,
    )
}

// Join two parabolas with matching slopes at both zero crossings.
fn wave(phase: f32) -> f32 {
    let t = phase.fract() * 2.;
    if t < 1. {
        4. * t * (1. - t)
    } else {
        4. * (t - 1.) * (t - 2.)
    }
}

fn skeleton(id: u32) -> RawSkeleton {
    let mut sk = RawSkeleton::default();
    let mut bone = |parent, x, y, z| {
        sk.parents.push(parent);
        sk.rest_pose.push(Transform::new(
            Vec3::new(x, y, z),
            Quat::IDENTITY,
            Vec3::ONE,
        ));
    };
    bone(NO_PARENT, 0., 0.97, 0.);
    for (parent, height) in [0.15, 0.15, 0.14, 0.12, 0.16].into_iter().enumerate() {
        bone(parent as u16, 0., height, 0.);
    }
    for (base, s) in [(6, -1.), (11, 1.)] {
        bone(3, s * 0.08, 0.025, 0.);
        bone(base, s * 0.14, 0., 0.);
        bone(base + 1, s * 0.045, -0.30, 0.);
        bone(base + 2, 0., -0.27, 0.);
        bone(base + 3, 0., -0.11, 0.);
    }
    for (base, s) in [(16, -1.), (20, 1.)] {
        bone(0, s * 0.105, -0.035, 0.);
        bone(base, 0., -0.43, 0.);
        bone(base + 1, 0., -0.425, 0.);
        bone(base + 2, 0., -0.07, 0.18);
    }
    if matches!(id, 1 | 2) {
        // Five three-link fingers on each hand, followed by a ponytail.
        for (hand, first, s) in [(10, 24, -1.), (15, 39, 1.)] {
            for finger in 0..5 {
                let spread = (finger as f32 - 2.) * 0.013;
                for link in 0..3 {
                    let j = first + finger * 3 + link;
                    bone(
                        if link == 0 { hand } else { j - 1 },
                        s * 0.006,
                        -0.031,
                        spread,
                    );
                }
            }
        }
        bone(5, 0., 0.045, -0.12);
        for j in 55..65 {
            bone(j - 1, 0., -0.039, -0.023);
        }
    }
    if id == 2 {
        for strand in 0..9 {
            let x = (strand as f32 - 4.) * 0.05;
            bone(3, x, 0., -0.11);
            for j in 1..7 {
                bone(64 + 7 * strand + j, x * 0.12, -0.13, -0.065);
            }
        }
    }
    sk
}

fn pose(sk: &RawSkeleton, id: u32, phase: f32) -> Vec<Transform> {
    let mut p = sk.rest_pose.clone();
    let stride = wave(phase);
    let run = if id == 1 { 1.4 } else { 1. };
    p[0].translation.x = 0.025 * wave(phase + 0.25);
    p[0].rotation = rotation(0., -0.12 * stride, 0.03 * stride);
    for joint in &mut p[1..4] {
        joint.rotation = rotation(0.035 * run, 0.095 * stride, -0.025 * stride);
    }
    p[4].rotation = rotation(-0.08, -0.13 * stride, 0.);
    if id == 3 {
        p[1].scale = Vec3::new(1. - 0.34 * stride, 1. + 0.48 * stride, 1.);
        p[2].rotation = rotation(0., 0., stride * 0.32);
    }
    for (arm, hip, s) in [(7, 16, -1.), (12, 20, 1.)] {
        let step = s * stride;
        let flex = (s * wave(phase + 0.25)).max(0.) * run;
        p[hip].rotation = rotation(-0.41 * step * run - 0.32 * flex - 0.09, 0., 0.);
        p[hip + 1].rotation = rotation(0.18 + 0.86 * flex, 0., 0.);
        p[hip + 2].rotation = rotation(0.38 * step * run - 0.09 - 0.48 * flex, 0., 0.);
        p[arm].rotation = rotation(0.54 * step * run + 0.15, 0., s * 0.18);
        p[arm + 1].rotation = rotation(-0.58 * run - 0.24 * (1. - step), 0., -s * 0.26);
    }
    for (i, joint) in p.iter_mut().enumerate().skip(24) {
        let t = wave(phase * 2. + i as f32 * 0.036);
        joint.rotation = match i {
            24..54 => rotation(-0.12 + 0.04 * t, 0., if i < 39 { 0.13 } else { -0.13 }),
            54..65 => rotation(0.04 * t, 0., 0.045 * stride),
            _ => rotation(0.07 * t, 0., 0.035 * stride),
        };
    }
    p
}

pub(crate) struct Source {
    pub skeleton: RawSkeleton,
    pub frames: Vec<Vec<Transform>>,
    pub clip: RawClip,
}

pub(crate) fn generate(id: u32) -> Source {
    let skeleton = skeleton(id);
    let (n, cycles) = match id {
        1 => (120, 4.),
        2 => (64, 2.),
        _ => (75, 2.),
    };
    let phase = |i: usize| i as f32 * cycles / n as f32;
    let mut frames: Vec<_> = (0..n).map(|i| pose(&skeleton, id, phase(i))).collect();
    // Briefly lock the stride at each extension. The pelvis keeps travelling
    // linearly over these three keys, giving stripping a lossless candidate.
    for step in 0..(2. * cycles) as usize {
        let i = (step * 2 + 1) * n / (4. * cycles) as usize;
        let first = frames[i - 1][0].translation;
        let last = frames[i + 1][0].translation;
        frames[i - 1] = frames[i].clone();
        frames[i + 1] = frames[i].clone();
        frames[i - 1][0].translation = first;
        frames[i][0].translation = math::vec3_lerp(first, last, 0.5);
        frames[i + 1][0].translation = last;
    }
    // Ground the lower toe at each key. Only the run has a flight phase.
    // The scaled spine is outside the leg chains, so either FK policy agrees.
    let rest = LocalPose::from_transforms(&skeleton.rest_pose);
    let sk = SkeletonView {
        parents: &skeleton.parents,
        rest_pose: rest.as_ref(),
        skeleton_hash: 0,
    };
    let mut local = LocalPose::identity(skeleton.parents.len(), id == 3);
    let mut models = vec![Affine3A::IDENTITY; skeleton.parents.len()];
    for frame in &mut frames {
        local.as_mut().copy_from_transforms(frame).unwrap();
        local_to_model(
            &sk,
            local.as_ref(),
            Affine3A::IDENTITY,
            ScaleInheritance::FullAffine,
            &mut models,
        )
        .unwrap();
        let floor = models[19].translation.y.min(models[23].translation.y);
        let lift = if id == 1 {
            (frame[0].rotation.y.abs() - 0.035).max(0.) * 3.
        } else {
            0.
        };
        frame[0].translation.y += lift - floor;
    }
    let joints = (0..skeleton.parents.len())
        .map(|j| RawJointTrack {
            translation: (j == 0)
                .then(|| Uniform(frames.iter().map(|p| p[j].translation).collect())),
            rotation: Some(Uniform(frames.iter().map(|p| p[j].rotation).collect())),
            scale: (id == 3 && j == 1)
                .then(|| Uniform(frames.iter().map(|p| p[j].scale).collect())),
        })
        .collect();
    let distance = cycles * 1.5;
    let root_motion = Some(RawRootMotion {
        translations: Uniform((0..n).map(|i| Vec3::Z * (1.5 * phase(i))).collect()),
        rotations: Uniform(vec![Quat::IDENTITY; n]),
        step: false,
        cycle_override: Some((Vec3::Z * distance, Quat::IDENTITY)),
    });
    let scalars = [(2., 0.), (1., 0.25), (1., 0.75)]
        .into_iter()
        .map(|(freq, offset)| RawScalarTrack {
            values: Uniform(
                (0..n)
                    .map(|i| 0.5 + 0.5 * wave(phase(i) * freq + offset))
                    .collect(),
            ),
            error_tolerance: None,
            per_interval_step: None,
        })
        .collect();
    let clip = RawClip {
        looping: true,
        default_pose_source: DefaultPoseSource::SkeletonBindPose,
        joints,
        root_motion,
        scalars,
        ..Default::default()
    };
    Source {
        skeleton,
        frames,
        clip,
    }
}

pub(crate) fn config(n: usize, precision: u32, strip: bool, ignore: bool) -> CookConfig {
    use BonePrecisionPreset::*;
    let default_precision = match precision {
        1 => PrecisionContact,
        3 => Cosmetic,
        _ => StandardLimb,
    };
    let mut cfg = CookConfig {
        default_precision,
        emit_bfsl: true,
        enable_frame_stripping: strip,
        scale_inheritance: super::inheritance(ignore),
        ..Default::default()
    };
    if precision == 0 {
        for j in 0..n as u16 {
            let preset = match j {
                0 | 18 | 19 | 22 | 23 => PrecisionContact,
                9 | 14 => SocketAttachment { shell_radius: 0.75 },
                24.. => Cosmetic,
                _ => continue,
            };
            cfg.per_bone_precision.push((j, preset));
        }
    }
    cfg
}
