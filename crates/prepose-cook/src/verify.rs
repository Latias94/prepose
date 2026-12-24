//! Real-decode certification using `prepose::ClipView` (zero duplicate decoder).

use super::*;
use CookError::Verification;
use prepose::{ClipBindingRef, ClipView, LocalPose, SampleTime};

fn check(ok: bool) -> Result<()> {
    if ok { Ok(()) } else { Err(Verification) }
}

pub(crate) fn certify(src: &SourceClip, bytes: Vec<u8>) -> Result<(CookReport, Vec<bool>)> {
    let clip = ClipView::parse(&bytes).map_err(|_| Verification)?;
    let h = clip.header();
    check(
        h.joint_count as usize == src.bones.len()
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
        for (f, expected) in root.samples.iter().enumerate() {
            let (t, q) = clip
                .sample_root(SampleTime::new(f as u32, 0))
                .map_err(|_| Verification)?;
            let et = Vec3::new(expected[0], expected[1], expected[2]);
            let eq = Quat::from_xyzw(expected[3], expected[4], expected[5], expected[6]);
            check(
                (t - et).abs().max_element() <= 1e-6
                    && (math::quat_dot(q, eq).abs() - 1.0).abs() <= 1e-5,
            )?;
        }
    }

    let rest_transforms: Vec<Transform> = src.bones.iter().map(|b| b.default).collect();
    let rest_pose = LocalPose::from_transforms(&rest_transforms);
    let mut pose_buf = LocalPose::identity(src.bones.len(), true);
    let mut scalar_buf = vec![0.0_f32; src.scalars.len()];
    let binding = ClipBindingRef::Identity {
        joint_count: src.bones.len(),
    };

    let mut errors = Vec::with_capacity(src.times() * src.bones.len());
    let mut ratio = 0_f64;
    let mut scalar_error = 0_f64;
    let mut failed = vec![false; src.segments()];

    for t in 0..src.times() {
        let frame = (t / 2) as u32;
        let fraction = if t % 2 != 0 { 32_768 } else { 0 };
        let sample_time = SampleTime::new(frame, fraction);

        clip.sample_pose(
            sample_time,
            binding,
            Some(rest_pose.as_ref()),
            &mut pose_buf.as_mut(),
        )
        .map_err(|_| Verification)?;
        if !src.scalars.is_empty() {
            clip.sample_scalars(sample_time, &mut scalar_buf)
                .map_err(|_| Verification)?;
        }

        let mut ok = true;
        let reference = error_metric::fk(src, |j| error_metric::reference(&src.bones[j], t));
        let actual = error_metric::fk(src, |j| pose_buf.as_ref().transform(j));
        for (j, b) in src.bones.iter().enumerate() {
            let e = error_metric::error(reference[j], actual[j], b.shell);
            ok &= e <= b.tolerance;
            errors.push(e);
            ratio = ratio.max(e / b.tolerance);
        }
        for (id, c) in src.scalars.iter().enumerate() {
            let f = t / 2;
            let mut x = c.values[f];
            if t % 2 != 0 && !c.step[f] {
                x = math::lerp_f32(x, c.values[(f + 1) % src.n], 0.5);
            }
            let e = (scalar_buf[id] as f64 - x as f64).abs();
            scalar_error = scalar_error.max(e);
            ok &= e <= c.tolerance;
        }
        if !ok {
            failed[(t / 2) >> src.shift] = true;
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
    ))
}
