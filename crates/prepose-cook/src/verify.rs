//! Real-decode certification using `prepose::ClipView` (zero duplicate decoder).

use super::*;
use CookError::Verification;
use glam::Affine3A;
use prepose::{
    AdditivePoseRef, ClipBindingRef, ClipView, LocalPose, PoseBlender, RootTime, SampleTime,
    SkeletonView,
};
use preprocess::{RootPose, root_matches};

fn check(ok: bool) -> Result<()> {
    if ok { Ok(()) } else { Err(Verification) }
}

/// Shared runtime path for final certification and bounds from packed bytes.
pub(crate) struct Runtime {
    parents: Vec<u16>,
    rest: LocalPose,
    pose: LocalPose,
    composed: LocalPose,
    model_rotations: Vec<Quat>,
}
impl Runtime {
    pub fn new(src: &SourceClip) -> Self {
        let rest: Vec<_> = src.bones.iter().map(|b| b.raw_default).collect();
        let count = if src.additive_base.is_some() {
            rest.len()
        } else {
            0
        };
        Self {
            composed: LocalPose::identity(count, true),
            model_rotations: vec![Quat::IDENTITY; count],
            parents: src
                .bones
                .iter()
                .map(|b| b.parent.map_or(prepose::NO_PARENT, |p| p as u16))
                .collect(),
            rest: LocalPose::from_transforms(&rest),
            pose: LocalPose::identity(rest.len(), true),
        }
    }
    pub fn sample(&mut self, clip: &ClipView, time: SampleTime) -> Result<()> {
        let binding = ClipBindingRef::Identity {
            joint_count: self.parents.len(),
        };
        clip.sample_pose(
            time,
            binding,
            Some(self.rest.as_ref()),
            &mut self.pose.as_mut(),
        )
        .map_err(|_| Verification)
    }
    pub fn decoded_models(
        &mut self,
        src: &SourceClip,
        quarter: usize,
        weight: f32,
        out: &mut [Affine3A],
    ) -> Result<()> {
        let Some(base) = &src.additive_base else {
            return self.models(src, &self.pose, out);
        };
        let mut pose = self.composed.as_mut();
        // Certification caches base keys and half-frames. BNDS also needs
        // quarter-frames interpolated directly from the original key pair.
        if let (1 | 3, Some(RawAdditiveBase::Tracks(tracks))) =
            (quarter % 4, &src.raw.additive_base)
        {
            let f = quarter / 4;
            let next = if f + 1 == src.n && src.closing.is_none() {
                0
            } else {
                f + 1
            };
            let a = base.pose(2 * f);
            let b = base.pose(2 * next);
            let alpha = (quarter % 4) as f32 * 0.25;
            for (j, track) in tracks.iter().enumerate() {
                let x = error_metric::blend(a[j], b[j], alpha, preprocess::joint_steps(track));
                check(pose.set_transform(j, x))?;
            }
        } else {
            pose.copy_from_transforms(base.pose(quarter / 2))
                .map_err(|_| Verification)?;
        }
        let delta = AdditivePoseRef::from_local_ref(self.pose.as_ref());
        let config = Default::default();
        match src.raw.additive_mode {
            AdditiveMode::LocalRightMul => {
                PoseBlender::apply_additive_local(&mut pose, delta, weight, None, None, &config)
            }
            AdditiveMode::MeshSpace => PoseBlender::apply_additive_mesh_space(
                &SkeletonView {
                    parents: &self.parents,
                    rest_pose: self.rest.as_ref(),
                    skeleton_hash: src.hash,
                },
                &mut pose,
                delta,
                weight,
                None,
                None,
                &config,
                &mut self.model_rotations,
            ),
            AdditiveMode::None => return Err(Verification),
        }
        .map_err(|_| Verification)?;
        self.models(src, &self.composed, out)
    }
    fn models(&self, src: &SourceClip, pose: &LocalPose, out: &mut [Affine3A]) -> Result<()> {
        let skeleton = SkeletonView {
            parents: &self.parents,
            rest_pose: self.rest.as_ref(),
            skeleton_hash: src.hash,
        };
        prepose::local_to_model(
            &skeleton,
            pose.as_ref(),
            Affine3A::IDENTITY,
            src.config.scale_inheritance,
            out,
        )
        .map_err(|_| Verification)
    }
}

fn verify_root(src: &SourceClip, clip: &ClipView, root: &preprocess::Root) -> Result<()> {
    let closing = src
        .closing
        .as_ref()
        .and_then(|c| c.root)
        .map(RootPose::from_sample);
    let sample = |frame, fraction| {
        let (p, q) = clip
            .sample_root(SampleTime::new(frame, fraction))
            .map_err(|_| CookError::Overflow)?;
        if !p.is_finite() || !q.is_finite() {
            return Err(CookError::Overflow);
        }
        Ok(Transform::new(p, q, Vec3::ONE))
    };
    for (f, &x) in root.samples.iter().enumerate() {
        let a = RootPose::from_sample(x);
        check(root_matches(a.narrow(), sample(f as u32, 0)?))?;
        let mid = sample(f as u32, 32768)?;
        let expected = if root.step || (f + 1 == src.n && !src.raw.looping) {
            a
        } else {
            let b = if f + 1 < src.n {
                RootPose::from_sample(root.samples[f + 1])
            } else {
                closing.unwrap_or_else(|| root.seam())
            };
            a.midpoint(b)
        };
        check(root_matches(expected.narrow(), mid))?;
    }
    if let Some(end) = closing {
        check(root_matches(end.narrow(), root.seam().narrow()))?;
    }
    let (cycle, back) = if src.raw.looping {
        let c = RootPose::from_sample(root.cycle);
        (c.narrow(), c.inverse().narrow())
    } else {
        (Transform::IDENTITY, Transform::IDENTITY)
    };
    for (n, expected) in [(1, cycle), (-1, back)] {
        let delta = clip
            .sample_root_delta(RootTime::ZERO, RootTime::new(n, SampleTime::ZERO))
            .map_err(|_| CookError::Overflow)?;
        let actual = Transform::new(delta.translation, delta.rotation, Vec3::ONE);
        if !actual.is_finite() || !expected.is_finite() {
            return Err(CookError::Overflow);
        }
        check(root_matches(actual, expected))?;
    }
    Ok(())
}

fn reference_local(src: &SourceClip, j: usize, t: usize) -> Transform {
    let b = &src.bones[j];
    if let Some(end) = &src.closing {
        if t == 2 * src.n {
            return end.bones[j];
        }
        if t + 1 == 2 * src.n {
            return error_metric::blend(b.samples[src.n - 1], end.bones[j], 0.5, b.step);
        }
    }
    error_metric::reference(b, t)
}

fn scalar_reference(src: &SourceClip, id: usize, t: usize) -> f32 {
    let c = &src.scalars[id];
    let value = |f: usize| {
        if f == src.n {
            src.closing
                .as_ref()
                .map_or(c.values[0], |end| end.scalars[id])
        } else {
            c.values[f]
        }
    };
    let f = t / 2;
    if t % 2 != 0 && !c.step[f] {
        math::lerp_f32(value(f), value(f + 1), 0.5)
    } else {
        value(f)
    }
}

pub(crate) fn parse<'a>(
    src: &SourceClip,
    bytes: &'a [u8],
    verify_checksum: bool,
) -> Result<ClipView<'a>> {
    ClipView::parse_with_limits(
        bytes,
        prepose::ValidationLimits {
            max_bytes: src.config.max_output_bytes,
            verify_checksum,
            ..Default::default()
        },
    )
    .map_err(|_| Verification)
}

#[derive(Default)]
struct Stats {
    ratio: f64,
    scalar_error: f64,
    scalar_failure: bool,
    failed: Vec<(usize, usize)>,
}

fn measure(
    src: &SourceClip,
    clip: &ClipView,
    times: core::ops::Range<usize>,
    errors: &mut [f64],
) -> Result<Stats> {
    let n = src.bones.len();
    let mut runtime = Runtime::new(src);
    let mut reference_pose = LocalPose::identity(n, true);
    let mut locals = vec![Transform::IDENTITY; n];
    let mut rt_ref = vec![Affine3A::IDENTITY; n];
    let mut rt_act = vec![Affine3A::IDENTITY; n];
    let mut scalar_buf = vec![0.0_f32; src.scalars.len()];
    let mut reference = Vec::with_capacity(n);
    let mut actual = Vec::with_capacity(n);

    let mut stats = Stats::default();
    for (i, t) in times.enumerate() {
        let frame = (t / 2) % src.n;
        let fraction = if t % 2 != 0 { 32_768 } else { 0 };
        let sample_time = SampleTime::new(frame as u32, fraction);
        runtime.sample(clip, sample_time)?;
        for (j, x) in locals.iter_mut().enumerate() {
            *x = reference_local(src, j, t);
        }
        if src.additive_base.is_none() {
            reference_pose
                .as_mut()
                .copy_from_transforms(&locals)
                .map_err(|_| Verification)?;
            runtime.models(src, &reference_pose, &mut rt_ref)?;
        }
        if !src.scalars.is_empty() {
            clip.sample_scalars(sample_time, &mut scalar_buf)
                .map_err(|_| Verification)?;
        }

        let frame_errors = &mut errors[i * n..(i + 1) * n];
        for &weight in src.weights() {
            runtime.decoded_models(src, 2 * t, weight, &mut rt_act)?;
            let probe = error_metric::Probe::new(src, t, weight);
            probe.forward(&mut reference, |j| locals[j]);
            let pose = runtime.pose.as_ref();
            probe.forward(&mut actual, |j| pose.transform(j));
            for (j, b) in src.bones.iter().enumerate() {
                // For external bases the real f32 blend and FK must themselves
                // meet the f64 reference budget, including rounding error.
                let expected = if src.additive_base.is_some() {
                    reference[j].shell
                } else {
                    rt_ref[j].into()
                };
                let e = error_metric::error(reference[j].shell, actual[j].shell, b.shell)
                    .max(error_metric::error(expected, rt_act[j].into(), b.shell));
                frame_errors[j] = frame_errors[j].max(e);
            }
        }
        let pose = runtime.pose.as_ref();
        for (j, b) in src.bones.iter().enumerate() {
            let e = frame_errors[j].max(error_metric::additive_error(
                src,
                locals[j].rotation,
                pose.rotation(j),
                b.shell,
            ));
            let mut ok = e <= b.tolerance;
            if t % 2 == 0 {
                ok &=
                    error_metric::scale_ok(pose.scale(j), locals[j].scale, src.config.scale_floor);
            }
            if !ok {
                // At a seam either endpoint can be responsible for the error.
                let left = frame >> src.shift;
                let right = (t.div_ceil(2) % src.n) >> src.shift;
                stats.failed.push((left, j));
                if left != right {
                    stats.failed.push((right, j));
                }
            }
            frame_errors[j] = e;
            stats.ratio = stats.ratio.max(e / b.tolerance);
        }
        for (id, c) in src.scalars.iter().enumerate() {
            let x = scalar_reference(src, id, t);
            let e = (scalar_buf[id] as f64 - x as f64).abs();
            stats.scalar_error = stats.scalar_error.max(e);
            stats.scalar_failure |= e > c.tolerance;
        }
    }
    Ok(stats)
}

fn measure_grid(
    src: &SourceClip,
    clip: &ClipView,
    times: usize,
    errors: &mut [f64],
) -> Result<Stats> {
    #[cfg(feature = "rayon")]
    if errors.len() >= 2048 && rayon::current_num_threads() > 1 {
        use rayon::prelude::*;
        // Disjoint timestamp ranges preserve the exact serial error array,
        // including the closing key and every inter-segment midpoint.
        let chunk = times.div_ceil(rayon::current_num_threads()).max(16);
        return errors
            .par_chunks_mut(chunk * src.bones.len())
            .enumerate()
            .map(|(i, out)| {
                let start = i * chunk;
                measure(src, clip, start..times.min(start + chunk), out)
            })
            .try_reduce(Stats::default, |mut a, b| {
                a.ratio = a.ratio.max(b.ratio);
                a.scalar_error = a.scalar_error.max(b.scalar_error);
                a.scalar_failure |= b.scalar_failure;
                a.failed.extend(b.failed);
                Ok(a)
            });
    }
    measure(src, clip, 0..times, errors)
}

pub(crate) fn certify(
    src: &SourceClip,
    bytes: Vec<u8>,
) -> Result<(CookReport, Vec<Vec<usize>>, bool)> {
    let clip = parse(src, &bytes, true)?;
    let h = clip.header();
    check(
        h.skeleton_hash == src.hash
            && h.joint_count as usize == src.bones.len()
            && h.scalar_track_count as usize == src.scalars.len()
            && h.logical_frames as usize == src.n
            && h.sample_rate_num == src.raw.sample_rate_num
            && h.sample_rate_den == src.raw.sample_rate_den
            && h.segment_count as usize == src.segments()
            && h.segment_shift == src.shift
            && h.default_pose_source == src.raw.default_pose_source
            && h.additive_mode == src.raw.additive_mode
            && h.is_loop_wrap() == src.raw.looping
            && h.has_root_motion() == src.root.is_some()
            && h.has_scalar_curves() == !src.scalars.is_empty(),
    )?;

    if let Some(root) = &src.root {
        verify_root(src, &clip, root)?;
    }
    let times = if src.closing.is_some() {
        2 * src.n + 1
    } else {
        src.times()
    };
    let mut errors = vec![0.; times * src.bones.len()];
    let Stats {
        ratio,
        scalar_error,
        scalar_failure,
        failed: failures,
    } = measure_grid(src, &clip, times, &mut errors)?;
    let mut failed = vec![Vec::new(); src.segments()];
    for (i, j) in failures {
        failed[i].push(j);
    }
    for joints in &mut failed {
        joints.sort_unstable();
        joints.dedup();
    }

    let max_bone_error_m = errors.iter().copied().fold(0., f64::max);
    let p99_bone_error_m = if errors.is_empty() {
        0.
    } else {
        let index = errors.len() - 1 - errors.len() / 100;
        *errors.select_nth_unstable_by(index, f64::total_cmp).1
    };
    let total_bytes = bytes.len();
    let raw_bytes_estimate = 4
        * src.n
        * (10 * src.bones.len() + src.scalars.len() + 7 * usize::from(src.root.is_some()));
    let precision_outcome = if !scalar_failure && failed.iter().all(Vec::is_empty) {
        PrecisionOutcome::Certified
    } else {
        PrecisionOutcome::BestEffortExceeded
    };
    Ok((
        CookReport {
            bytes,
            total_bytes,
            raw_bytes_estimate,
            compression_ratio: raw_bytes_estimate as f64 / total_bytes as f64,
            max_bone_error_m,
            p99_bone_error_m,
            max_normalized_error_ratio: ratio,
            max_scalar_error: scalar_error,
            precision_outcome,
            diagnostics: src.diagnostics.clone(),
        },
        failed,
        scalar_failure,
    ))
}
