//! Real-decode certification using `prepose::ClipView` (zero duplicate decoder).

use super::*;
use CookError::Verification;
use glam::Affine3A;
use prepose::{ClipBindingRef, ClipView, LocalPose, RootTime, SampleTime, SkeletonView};
use preprocess::{root_matches, root_transform};

fn check(ok: bool) -> Result<()> {
    if ok { Ok(()) } else { Err(Verification) }
}

/// Shared runtime path for final certification and bounds from packed bytes.
pub(crate) struct Runtime {
    parents: Vec<u16>,
    rest: LocalPose,
    pub pose: LocalPose,
}
impl Runtime {
    pub fn new(src: &SourceClip) -> Self {
        let rest: Vec<_> = src.bones.iter().map(|b| b.raw_default).collect();
        Self {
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
    pub fn models(&self, src: &SourceClip, pose: &LocalPose, out: &mut [Affine3A]) -> Result<()> {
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
        .map(root_transform);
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
        let a = root_transform(x);
        check(root_matches(a, sample(f as u32, 0)?))?;
        let mid = sample(f as u32, 32768)?;
        let expected = if root.step || (f + 1 == src.n && (!src.raw.looping || src.n == 1)) {
            a
        } else {
            let b = if f + 1 < src.n {
                root_transform(root.samples[f + 1])
            } else {
                closing.unwrap_or_else(|| root.seam())
            };
            error_metric::blend(a, b, 0.5, [false; 3])
        };
        check(root_matches(expected, mid))?;
    }
    if let Some(end) = closing {
        check(root_matches(end, root.seam()))?;
    }
    let cycle = if src.raw.looping {
        root_transform(root.cycle)
    } else {
        Transform::IDENTITY
    };
    let inv = cycle.rotation.conjugate();
    let back = Transform::new(math::quat_mul_vec3(inv, -cycle.translation), inv, Vec3::ONE);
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

fn reference(src: &SourceClip, j: usize, t: usize) -> Transform {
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

pub(crate) fn certify(src: &SourceClip, bytes: Vec<u8>) -> Result<(CookReport, Vec<bool>, bool)> {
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
    let n = src.bones.len();
    let mut runtime = Runtime::new(src);
    let mut reference_pose = LocalPose::identity(n, true);
    let mut locals = vec![Transform::IDENTITY; n];
    let mut rt_ref = vec![Affine3A::IDENTITY; n];
    let mut rt_act = vec![Affine3A::IDENTITY; n];
    let mut scalar_buf = vec![0.0_f32; src.scalars.len()];
    let times = if src.closing.is_some() {
        2 * src.n + 1
    } else {
        src.times()
    };
    let mut errors = Vec::with_capacity(times * n);
    let mut ratio = 0_f64;
    let mut scalar_error = 0_f64;
    let mut scalar_failure = false;
    let mut failed = vec![false; src.segments()];

    for t in 0..times {
        let frame = (t / 2) % src.n;
        let fraction = if t % 2 != 0 { 32_768 } else { 0 };
        let sample_time = SampleTime::new(frame as u32, fraction);
        runtime.sample(&clip, sample_time)?;
        for (j, x) in locals.iter_mut().enumerate() {
            *x = reference(src, j, t);
        }
        reference_pose
            .as_mut()
            .copy_from_transforms(&locals)
            .map_err(|_| Verification)?;
        runtime.models(src, &reference_pose, &mut rt_ref)?;
        runtime.models(src, &runtime.pose, &mut rt_act)?;
        if !src.scalars.is_empty() {
            clip.sample_scalars(sample_time, &mut scalar_buf)
                .map_err(|_| Verification)?;
        }

        let mut ok = true;
        let reference = error_metric::fk(src, |j| locals[j]);
        let pose = runtime.pose.as_ref();
        let actual = error_metric::fk(src, |j| pose.transform(j));
        for (j, b) in src.bones.iter().enumerate() {
            // Both paths map any non-finite matrix to infinite shell error.
            let e = error_metric::error(reference[j], actual[j], b.shell)
                .max(error_metric::error(
                    rt_ref[j].into(),
                    rt_act[j].into(),
                    b.shell,
                ))
                .max(error_metric::additive_error(
                    src,
                    locals[j].rotation,
                    pose.rotation(j),
                    b.shell,
                ));
            ok &= e <= b.tolerance;
            if t % 2 == 0 {
                ok &=
                    error_metric::scale_ok(pose.scale(j), locals[j].scale, src.config.scale_floor);
            }
            errors.push(e);
            ratio = ratio.max(e / b.tolerance);
        }
        for (id, c) in src.scalars.iter().enumerate() {
            let x = scalar_reference(src, id, t);
            let e = (scalar_buf[id] as f64 - x as f64).abs();
            scalar_error = scalar_error.max(e);
            scalar_failure |= e > c.tolerance;
            ok &= e <= c.tolerance;
        }
        if !ok {
            failed[frame >> src.shift] = true;
            failed[(t.div_ceil(2) % src.n) >> src.shift] = true;
        }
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
    let precision_outcome = if !failed.contains(&true) {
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
