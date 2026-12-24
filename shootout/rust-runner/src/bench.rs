use crate::clip::{Clip, SplitMix, Trs};
use glam::{Affine3A, Quat, Vec3};
use prepose::math;
use prepose::{
    BlendLayer, BlendModeConfig, ClipBindingRef, ClipView, LocalPose, PoseAccumulator, PoseBlender,
    SampleTime, ScaleInheritance, SkeletonView, Transform, local_to_model,
};
use prepose_cook::{
    BonePrecisionPreset, CookConfig, CookReport, DefaultPoseSource, RawClip, RawJointTrack,
    RawKeyframeTrack::Uniform, RawSkeleton, cook,
};
use rayon::ThreadPoolBuilder;
use serde_json::{Value, json};
use std::{fs, hint::black_box, io, path::Path, time::Instant};

const WEIGHTS: [f32; 4] = [0.4, 0.3, 0.2, 0.1];
const OPS: usize = 1024;
struct Schedule {
    trials: usize,
    sequential: Vec<SampleTime>,
    random: Vec<SampleTime>,
    fingerprint: u64,
}
impl Schedule {
    fn new(frames: usize, trials: usize) -> Self {
        let mut rng = SplitMix(0xdead_beef);
        let mut fingerprint = 0_u64;
        let random = (0..OPS)
            .map(|_| {
                let tick = rng.next() % (((frames - 1) as u64) << 16);
                fingerprint = fingerprint.wrapping_mul(31).wrapping_add(tick);
                SampleTime::new((tick >> 16) as u32, tick as u16)
            })
            .collect();
        Self {
            trials,
            random,
            fingerprint,
            sequential: (0..OPS)
                .map(|i| SampleTime::new((i % frames) as u32, 0))
                .collect(),
        }
    }
    fn time(&self, times: &[SampleTime], mut op: impl FnMut(SampleTime)) -> f64 {
        let mut samples = Vec::new();
        for trial in 0..=self.trials {
            let start = Instant::now();
            for &t in times {
                op(black_box(t));
            }
            let elapsed = start.elapsed().as_nanos();
            if trial != 0 {
                samples.push(elapsed);
            }
        }
        samples.sort_unstable();
        samples[self.trials / 2] as f64 / times.len() as f64
    }
}

fn dump(
    dir: &Path,
    c: &Clip,
    engine: &str,
    mut sample: impl FnMut(SampleTime, &mut [Transform]),
) -> io::Result<()> {
    let mut data = Vec::new();
    let count = 2 * c.frames - 1;
    data.extend((count as u32).to_le_bytes());
    data.extend((c.n as u32).to_le_bytes());
    let mut pose = c.rest.clone();
    for i in 0..count {
        sample(
            SampleTime::new((i / 2) as u32, ((i % 2) * 32768) as u16),
            &mut pose,
        );
        for &x in &pose {
            Trs::from(x).write(&mut data);
        }
    }
    fs::write(dir.join(format!("{}.{engine}.spose", c.name)), data)
}

fn raw_joint(c: &Clip, t: SampleTime, j: usize) -> Transform {
    let f = t.frame as usize;
    let a = c.keys[f * c.n + j].unpack();
    if t.fraction == 0 {
        return a;
    }
    let b = c.keys[(f + 1) * c.n + j].unpack();
    let u = t.alpha_f32();
    Transform::new(
        math::vec3_lerp(a.translation, b.translation, u),
        math::quat_nlerp(a.rotation, b.rotation, u),
        math::vec3_lerp(a.scale, b.scale, u),
    )
}
fn raw_pose(c: &Clip, t: SampleTime, out: &mut [Transform]) {
    for (j, x) in out.iter_mut().enumerate() {
        *x = raw_joint(c, t, j);
    }
}
fn raw(c: &Clip, dir: &Path, s: &Schedule, target: Option<usize>) -> io::Result<Value> {
    dump(dir, c, "raw_trs", |t, out| raw_pose(c, t, out))?;
    let mut pose = c.rest.clone();
    let mut decode = |t| {
        raw_pose(c, t, &mut pose);
        black_box(&pose);
    };
    let sequential = s.time(&s.sequential, &mut decode);
    let random = s.time(&s.random, decode);
    let joint = target.map(|j| {
        s.time(&s.random, |t| {
            black_box(raw_joint(c, t, j));
        })
    });
    let layers: [_; 4] = std::array::from_fn(|i| {
        let mut p = c.rest.clone();
        raw_pose(c, s.random[i], &mut p);
        p
    });
    let blend = s.time(&s.random, |_| {
        let input = black_box(&layers);
        for (j, x) in pose.iter_mut().enumerate() {
            let mut q = Quat::from_array([0.; 4]);
            let (mut t, mut scale) = (Vec3::ZERO, Vec3::ZERO);
            for (layer, w) in input.iter().zip(WEIGHTS) {
                let v = layer[j];
                t += v.translation * w;
                scale += v.scale * w;
                q = q + v.rotation
                    * if math::quat_dot(q, v.rotation) < 0. {
                        -w
                    } else {
                        w
                    };
            }
            *x = Transform::new(t, math::quat_safe_norm(q, Quat::IDENTITY), scale);
        }
        black_box(&pose);
    });
    let mut models = vec![Affine3A::IDENTITY; c.n];
    let fk = s.time(&s.random, |t| {
        raw_pose(c, t, &mut pose);
        for (j, v) in pose.iter().enumerate() {
            let m = math::affine_from_trs(v.translation, v.rotation, v.scale);
            models[j] = if j == 0 {
                m
            } else {
                math::affine_mul(models[c.parents[j] as usize], m)
            };
        }
        black_box(&models);
    });
    Ok(
        json!({"clip":c.name,"engine":"raw_trs","bytes":c.keys.len()*40,"cook_ms":null,
        "rayon_ms":null,"sequential_ns":sequential,"random_ns":random,"joint_ns":joint,"joint_index":target,
        "blend_ns":blend,"fk_ns":fk,"schedule":s.fingerprint}),
    )
}

fn measure_cook(trials: usize, mut build: impl FnMut() -> CookReport) -> (CookReport, f64) {
    let mut report = build();
    let mut samples = Vec::new();
    for _ in 0..trials {
        let start = Instant::now();
        let next = black_box(build());
        samples.push(start.elapsed().as_nanos());
        report = next;
    }
    samples.sort_unstable();
    (report, samples[trials / 2] as f64 / 1e6)
}

fn needs_scale_storage(rest: &LocalPose, keys: &[Trs]) -> bool {
    !rest.as_ref().all_scales_unit() || keys.iter().any(|k| k.unpack().scale != Vec3::ONE)
}

pub fn run(
    c: &Clip,
    dir: &Path,
    trials: usize,
    cooks: usize,
    target: Option<usize>,
) -> io::Result<Vec<Value>> {
    let s = Schedule::new(c.frames, trials);
    let mut rows = vec![raw(c, dir, &s, target)?];
    let skeleton = RawSkeleton {
        parents: c.parents.clone(),
        rest_pose: c.rest.clone(),
        bone_shell_radii: Some(c.radii.clone()),
        skeleton_hash: None,
    };
    let source = RawClip {
        default_pose_source: DefaultPoseSource::SkeletonBindPose,
        sample_rate_num: 30,
        joints: (0..c.n)
            .map(|j| {
                let keys = c.keys.iter().skip(j).step_by(c.n).map(|k| k.unpack());
                RawJointTrack {
                    rotation: Some(Uniform(keys.clone().map(|k| k.rotation).collect())),
                    translation: Some(Uniform(keys.clone().map(|k| k.translation).collect())),
                    scale: Some(Uniform(keys.map(|k| k.scale).collect())),
                }
            })
            .collect(),
        ..Default::default()
    };
    let serial = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let parallel = ThreadPoolBuilder::new().build().unwrap();
    for engine in ["prepose_uniform", "prepose_layered"] {
        let mut config = CookConfig::default();
        if engine == "prepose_layered" {
            for j in 0..c.n {
                let rule = if c.contacts.contains(&j) || j == 0 {
                    BonePrecisionPreset::PrecisionContact
                } else if j >= 21 {
                    BonePrecisionPreset::Cosmetic
                } else {
                    continue;
                };
                config.per_bone_precision.push((j as u16, rule));
            }
        }
        let measure = || measure_cook(cooks, || cook(&skeleton, &source, &config).unwrap());
        let (report, ms) = serial.install(measure);
        let (other, rayon_ms) = parallel.install(measure);
        assert!(
            report.bytes == other.bytes,
            "serial/parallel bitstream mismatch"
        );
        let clip = ClipView::parse(&report.bytes).unwrap();
        let rest = LocalPose::from_transforms(&c.rest);
        let sk = SkeletonView {
            parents: &c.parents,
            rest_pose: rest.as_ref(),
            skeleton_hash: clip.header().skeleton_hash,
        };
        let sample = |t, p: &mut LocalPose| {
            clip.sample_pose(
                t,
                ClipBindingRef::Identity { joint_count: c.n },
                Some(rest.as_ref()),
                &mut p.as_mut(),
            )
            .unwrap()
        };
        let scaled = needs_scale_storage(&rest, &c.keys);
        let mut pose = LocalPose::identity(c.n, scaled);
        dump(dir, c, engine, |t, out| {
            sample(t, &mut pose);
            pose.write_transforms(out).unwrap();
        })?;
        let mut decode = |t| {
            sample(t, &mut pose);
            black_box(&pose);
        };
        let sequential = s.time(&s.sequential, &mut decode);
        let random = s.time(&s.random, decode);
        let joint = target.map(|j| {
            s.time(&s.random, |t| {
                black_box(clip.sample_joint(t, j, Some(c.rest[j])).unwrap());
            })
        });
        let poses: [_; 4] = std::array::from_fn(|i| {
            let mut p = LocalPose::identity(c.n, scaled);
            sample(s.random[i], &mut p);
            p
        });
        let layers: [_; 4] = std::array::from_fn(|i| BlendLayer {
            pose: poses[i].as_ref(),
            weight: WEIGHTS[i],
            joint_mask: None,
            coverage_mask: None,
        });
        let mut acc = PoseAccumulator::new(c.n, scaled);
        let cfg = BlendModeConfig::default();
        let blend = s.time(&s.random, |_| {
            PoseBlender::blend_layers(
                black_box(&layers),
                rest.as_ref(),
                &cfg,
                &mut acc.as_mut(),
                &mut pose.as_mut(),
            )
            .unwrap();
            black_box(&pose);
        });
        let mut models = vec![Affine3A::IDENTITY; c.n];
        let fk = s.time(&s.random, |t| {
            sample(t, &mut pose);
            local_to_model(
                &sk,
                pose.as_ref(),
                Affine3A::IDENTITY,
                ScaleInheritance::FullAffine,
                &mut models,
            )
            .unwrap();
            black_box(&models);
        });
        rows.push(json!({"clip":c.name,"engine":engine,"bytes":report.bytes.len(),
            "precision_outcome":format!("{:?}",report.precision_outcome),"max_normalized_error_ratio":report.max_normalized_error_ratio,
            "diagnostics":report.diagnostics.iter().map(|d|format!("{d:?}")).collect::<Vec<_>>(),"cook_ms":ms,
            "rayon_ms":rayon_ms,"rayon_threads":parallel.current_num_threads(),"sequential_ns":sequential,
            "random_ns":random,"joint_ns":joint,"joint_index":target,"blend_ns":blend,"fk_ns":fk,"schedule":s.fingerprint}));
    }
    Ok(rows)
}

#[cfg(test)]
#[test]
fn unit_animation_blends_over_scaled_rest() {
    let rest = LocalPose::from_transforms(&[Transform {
        scale: Vec3::splat(2.),
        ..Transform::IDENTITY
    }]);
    let scaled = needs_scale_storage(&rest, &[Transform::IDENTITY.into()]);
    assert!(scaled);
    let input = LocalPose::identity(1, scaled);
    let mut out = LocalPose::identity(1, scaled);
    let mut acc = PoseAccumulator::new(1, scaled);
    PoseBlender::blend_layers(
        &[BlendLayer {
            pose: input.as_ref(),
            weight: 1.,
            joint_mask: None,
            coverage_mask: None,
        }],
        rest.as_ref(),
        &BlendModeConfig::default(),
        &mut acc.as_mut(),
        &mut out.as_mut(),
    )
    .unwrap();
    assert_eq!(out.as_ref().scale(0), Vec3::ONE);
}
