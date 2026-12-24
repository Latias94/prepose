use glam::{Affine3A, Quat, Vec3};
use prepose::{ClipView, DefaultPoseSource, NO_PARENT, SectionId, Transform, format, math};
use prepose_cook::{
    BonePrecisionPreset, BonePrecisionRule, CookConfig, PrecisionOutcome, RawClip,
    RawInterpolation, RawJointTrack,
    RawKeyframeTrack::{Sparse, Uniform},
    RawSkeleton, cook,
};

pub struct Rig {
    pub name: &'static str,
    pub skeleton: RawSkeleton,
    pub inverse_bind: Vec<Affine3A>,
    pub bytes: Vec<u8>,
}

// Pelvis, spine, neck, head, arms, legs and two hand sockets. Add finger
// chains and facial joints to exercise both 32-joint rank boundaries.
fn humanoid(full: bool) -> RawSkeleton {
    let mut parents = vec![
        NO_PARENT, 0, 1, 2, 3, 4, 3, 6, 7, 8, 3, 10, 11, 12, 0, 14, 15, 16, 0, 18, 19, 20, 9, 13,
    ];
    if full {
        for wrist in [9, 13] {
            for _ in 0..5 {
                let j = parents.len() as u16;
                parents.extend([wrist, j, j + 1, j + 2]);
            }
        }
        parents.push(5);
    }
    skeleton(parents)
}

fn skeleton(parents: Vec<u16>) -> RawSkeleton {
    let rest_pose = (0..parents.len())
        .map(|j| {
            let offset = match j {
                0 => Vec3::Y * 0.9,
                6..=9 => Vec3::X * 0.15,
                10..=13 => -Vec3::X * 0.15,
                14..=21 => -Vec3::Y * 0.2,
                24.. => Vec3::Z * 0.025,
                _ => Vec3::Y * 0.1,
            };
            Transform::new(
                offset,
                Quat::from_rotation_y(0.015 * (j % 3) as f32),
                Vec3::ONE,
            )
        })
        .collect();
    RawSkeleton {
        parents,
        rest_pose,
        ..Default::default()
    }
}

fn encode(name: &'static str, sk: RawSkeleton, clip: RawClip, shift: u8, strip: bool) -> Rig {
    let mut config = CookConfig {
        emit_bfsl: true,
        segment_shift: Some(shift),
        enable_frame_stripping: strip,
        ..Default::default()
    };
    if name == "wide" {
        // A midpoint lies half a code away from the nearest UNORM value.
        // Give each independent leaf a budget between two adjacent widths.
        for (joint, width) in [(3, 18), (4, 19), (7, 22), (8, 23)] {
            config.per_bone_precision.push((
                joint,
                BonePrecisionPreset::Custom(BonePrecisionRule {
                    shell_radius: 0.03,
                    error_tolerance: 0.8 / (1u32 << width) as f32,
                }),
            ));
        }
    }
    let report = cook(&sk, &clip, &config).unwrap();
    assert_eq!(report.precision_outcome, PrecisionOutcome::Certified);
    let view = ClipView::parse(&report.bytes).unwrap();
    let bfs = view.bfs_schedule().unwrap();
    let mut depths = vec![u32::MAX; sk.parents.len()];
    for level in 0..=bfs.max_depth() as usize {
        for i in bfs.level_offset(level).unwrap()..bfs.level_offset(level + 1).unwrap() {
            let joint = bfs.joint_at(i as usize).unwrap() as usize;
            let parent = sk.parents[joint];
            if parent == NO_PARENT {
                assert_eq!(level, 0);
            } else {
                assert_eq!(depths[parent as usize], level as u32 - 1);
            }
            depths[joint] = level as u32;
        }
    }
    let h = view.header();
    let tracks = usize::from(h.anim_rot_count)
        + usize::from(h.anim_trans_count)
        + usize::from(h.anim_scale_count);
    let mut widths = std::collections::BTreeSet::new();
    for seg in 0..h.segment_count {
        let d = view.segment_desc(seg).unwrap();
        let offset = 4 * d.format_words_offset as usize;
        widths.extend(
            report.bytes[offset..offset + tracks]
                .iter()
                .map(|fmt| fmt & 31),
        );
    }
    eprintln!(
        "{name}: {} joints, {} frames, {} segments, widths {widths:?}",
        h.joint_count, h.logical_frames, h.segment_count
    );
    assert_eq!(h.has_stripped_frames(), strip);
    match name {
        "rigid" => {
            assert!(
                h.is_loop_wrap()
                    && h.segment_count > 1
                    && widths.contains(&format::WIDTH_SEG_CONST)
            );
            assert!(
                h.const_rot_count > 0
                    && h.anim_rot_count > 0
                    && h.const_rot_count + h.anim_rot_count < h.joint_count
            );
        }
        "scaled" => assert!(h.has_animated_scale() && !h.is_uniform_scale() && h.joint_count == 65),
        "sparse" => {
            assert!(h.is_uniform_scale() && h.has_animated_scale() && h.segment_count == 1);
            let classes = view
                .section(SectionId::TransformClassification)
                .offset_words as usize;
            let steps = classes + 3 * sk.parents.len().div_ceil(16) + sk.parents.len().div_ceil(32);
            assert_ne!(format::read_u32_le(&report.bytes, steps).unwrap() & 2, 0);
        }
        "wide" => assert_eq!(widths, [18, 19, 22, 23].into_iter().collect()),
        "escapes" => {
            assert!(h.is_uniform_scale() && h.anim_scale_count == 4);
            assert!(widths.contains(&format::WIDTH_RAW) && widths.contains(&format::WIDTH_QUAT_F32))
        }
        _ => unreachable!(),
    }
    // Rest transforms are rigid. Invert the chain in reverse multiplication order.
    let mut inverse_bind = Vec::new();
    for (&parent, rest) in sk.parents.iter().zip(&sk.rest_pose) {
        let q = rest.rotation.conjugate();
        let inv = math::affine_from_trs(math::quat_mul_vec3(q, -rest.translation), q, Vec3::ONE);
        inverse_bind.push(if parent == NO_PARENT {
            inv
        } else {
            math::affine_mul(inv, inverse_bind[parent as usize])
        });
    }
    Rig {
        name,
        skeleton: sk,
        inverse_bind,
        bytes: report.bytes,
    }
}

fn body(full: bool) -> Rig {
    let sk = humanoid(full);
    let frames = if full { 67 } else { 41 };
    let mut clip = RawClip {
        default_pose_source: DefaultPoseSource::SkeletonBindPose,
        looping: !full,
        joints: vec![RawJointTrack::default(); sk.parents.len()],
        ..Default::default()
    };
    for (j, track) in clip.joints.iter_mut().enumerate() {
        let phase = |i: usize| i as f32 * 0.12 + j as f32;
        track.rotation = match j % 7 {
            1 => None,
            2 => Some(Uniform(vec![Quat::from_rotation_y(-2.6)])),
            _ => Some(Uniform(
                (0..frames)
                    .map(|i| {
                        let angle = 0.31 * phase(i).sin();
                        match j {
                            3 => Quat::from_rotation_z(-2.9 + angle),
                            6 => Quat::from_rotation_x(if i < 16 { angle } else { -2.6 + angle }),
                            9 => Quat::from_rotation_y(2.85 + angle),
                            _ => Quat::from_rotation_z(angle),
                        }
                    })
                    .collect(),
            )),
        };
        let t = sk.rest_pose[j].translation;
        track.translation = match j % 4 {
            0 => Some(Uniform(
                (0..frames)
                    .map(|i| t + Vec3::Z * (0.08 * phase(i).sin()))
                    .collect(),
            )),
            1 => Some(Uniform(vec![t + Vec3::X * 0.03])),
            _ => None,
        };
        if full {
            track.scale = match j % 4 {
                0 | 2 => Some(Uniform(
                    (0..frames)
                        .map(|i| Vec3::new(1.03, 0.95 + 0.09 * phase(i).sin(), 1.01))
                        .collect(),
                )),
                1 => Some(Uniform(vec![Vec3::new(1.1, 1.03, 0.92)])),
                _ => None,
            };
        }
    }
    if full {
        clip.joints[7].scale = Some(Uniform(vec![Vec3::new(-1.0, 0.0, 1.2)]));
        clip.joints[64].translation = Some(Uniform(vec![Vec3::Y * 0.04]));
        encode("scaled", sk, clip, 5, false)
    } else {
        clip.joints[5].translation = Some(Uniform(
            (0..frames)
                .map(|i| Vec3::Y * (0.1 + (i / 16) as f32 * 0.01))
                .collect(),
        ));
        encode("rigid", sk, clip, 4, false)
    }
}

pub fn rigs() -> Vec<Rig> {
    let sk = skeleton(vec![NO_PARENT, 0, 0, 1, 1, 2, 2, 5, 6]);
    let mut sparse = RawClip {
        joints: vec![RawJointTrack::default(); sk.parents.len()],
        ..Default::default()
    };
    sparse.joints[0].translation = Some(Uniform(
        (0..29).map(|f| Vec3::X * (0.02 * f as f32)).collect(),
    ));
    sparse.joints[1].translation = Some(Sparse {
        times_sec: vec![0.0, 0.3, 0.6],
        values: vec![Vec3::Y, Vec3::Z, Vec3::X],
        in_tangents: None,
        out_tangents: None,
        interpolation: RawInterpolation::Step,
    });
    sparse.joints[4].scale = Some(Uniform(
        (0..29)
            .map(|f| Vec3::splat(0.9 + f as f32 * 0.01))
            .collect(),
    ));
    sparse.joints[6].scale = Some(Uniform(vec![Vec3::splat(1.2)]));
    // A negative-axis half turn at the seam forces the cooker's raw recovery.
    let mut escapes = RawClip {
        joints: vec![RawJointTrack::default(); sk.parents.len()],
        ..Default::default()
    };
    escapes.joints[0].translation = Some(Uniform(
        (0..48).map(|f| Vec3::Y * (0.01 * f as f32)).collect(),
    ));
    escapes.joints[1].rotation = Some(Uniform(
        (0..48)
            .map(|f| {
                if f < 16 {
                    Quat::IDENTITY
                } else {
                    Quat::from_xyzw(-1.0, 0.0, 0.0, 0.0)
                }
            })
            .collect(),
    ));
    escapes.joints[2].rotation = Some(Uniform(
        (0..48)
            .map(|f| Quat::from_rotation_z(0.035 * f as f32))
            .collect(),
    ));
    // Several uniform scales force 2-byte slots after 6-byte R/T slots.
    for j in [3, 4, 7, 8] {
        escapes.joints[j].scale = Some(Uniform(
            (0..48)
                .map(|f| Vec3::splat(1.0 + 0.07 * ((j + f) as f32 * 0.15).sin()))
                .collect(),
        ));
    }
    let mut wide = RawClip {
        joints: vec![RawJointTrack::default(); sk.parents.len()],
        ..Default::default()
    };
    for j in [3, 4, 7, 8] {
        wide.joints[j].translation = Some(Uniform(vec![Vec3::ZERO, Vec3::X * 0.5, Vec3::X]));
    }
    vec![
        body(false),
        body(true),
        encode("sparse", sk.clone(), sparse, 5, true),
        encode("escapes", sk.clone(), escapes, 4, false),
        encode("wide", sk, wide, 5, false),
    ]
}
