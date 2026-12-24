//! Author additive layers from absolute local poses.
use super::*;
use RawKeyframeTrack::Uniform;

/// Build uniform additive joint tracks that reconstruct `target` at its sample
/// times when applied to `base` at weight one by [`prepose::PoseBlender`].
///
/// `target` must be an absolute clip. Missing target channels follow its
/// default pose source. Missing base channels follow the skeleton rest pose.
/// Translation differences and scale ratios are local in both modes. Rotation
/// deltas multiply on the right in local space and on the left in model space.
/// Root motion and scalar tracks pass through unchanged. Interpolation between
/// samples is performed on the resulting deltas, so it can differ from the
/// original target between keys.
pub fn compute_additive_clip(
    skeleton: &RawSkeleton,
    base: &RawAdditiveBase,
    target: &RawClip,
    mode: AdditiveMode,
) -> Result<RawClip> {
    if mode == AdditiveMode::None || target.additive_mode != AdditiveMode::None {
        return Err(CookError::InvalidInput(
            "expected an absolute target and an additive mode",
        ));
    }
    let config = CookConfig {
        scale_floor: prepose::format::SUBNORMAL_CUTOFF,
        ..Default::default()
    };
    let src = preprocess::prepare(skeleton, target, &config)?;
    let samples = preprocess::BaseSamples::new(skeleton, base, target, src.n, false)?;
    let mut models = vec![(Quat::IDENTITY, Quat::IDENTITY); src.bones.len()];
    let mut joints = Vec::with_capacity(src.bones.len());
    let mut rotations: Vec<_> = (0..src.bones.len())
        .map(|_| Vec::with_capacity(src.n))
        .collect();
    for f in 0..src.n {
        for (j, b) in src.bones.iter().enumerate() {
            let a = samples.pose(2 * f)[j].rotation;
            let z = b.samples[f].rotation;
            let delta = if mode == AdditiveMode::MeshSpace {
                let (a, z) = b.parent.map_or((a, z), |p| {
                    let (pa, pz) = models[p];
                    (math::quat_mul(pa, a), math::quat_mul(pz, z))
                });
                models[j] = (a, z);
                math::quat_mul(z, a.conjugate())
            } else {
                math::quat_mul(a.conjugate(), z)
            };
            rotations[j].push(math::quat_safe_norm(delta, Quat::IDENTITY));
        }
    }
    for (j, rotation) in rotations.into_iter().enumerate() {
        let mut translation = Vec::with_capacity(src.n);
        let mut scale = Vec::with_capacity(src.n);
        for (f, z) in src.bones[j].samples.iter().enumerate() {
            let a = samples.pose(2 * f)[j];
            let t = z.translation - a.translation;
            let s = z.scale / a.scale;
            if !t.is_finite() || !s.is_finite() {
                return Err(CookError::Overflow);
            }
            translation.push(t);
            scale.push(s);
        }
        joints.push(RawJointTrack {
            rotation: Some(Uniform(rotation)),
            translation: Some(Uniform(translation)),
            scale: Some(Uniform(scale)),
        });
    }
    Ok(RawClip {
        sample_rate_num: target.sample_rate_num,
        sample_rate_den: target.sample_rate_den,
        duration_sec: target.duration_sec,
        looping: target.looping,
        default_pose_source: DefaultPoseSource::Identity,
        additive_mode: mode,
        additive_base: Some(base.clone()),
        joints,
        root_motion: target.root_motion.clone(),
        scalars: target.scalars.clone(),
    })
}

#[cfg(test)]
mod tests;
