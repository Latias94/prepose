//! Author additive layers from absolute local poses.
use super::*;
use RawKeyframeTrack::Uniform;

/// Build uniform f32 additive deltas for applying `target` over `base` at
/// weight one with [`prepose::PoseBlender`].
///
/// [`cook`] certifies the encoded f32 delta clip against its supplied base.
/// Extreme base translations can cause cancellation when reconstructing small
/// target offsets. [`CookConfig::scale_floor`] acts on the ratios, so choose
/// it below the smallest required magnitude. A nonzero ratio below the wire
/// cutoff returns [`CookError::Overflow`].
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
    let config = CookConfig::default();
    let src = preprocess::prepare_target(skeleton, target, &config)?;
    let samples =
        preprocess::BaseSamples::new(skeleton, base, target, src.n, false).map_err(|error| {
            match error {
                CookError::Invalid(reason) => CookError::InvalidInput(reason),
                other => other,
            }
        })?;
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
            if !t.is_finite()
                || !s.is_finite()
                || (0..3)
                    .any(|i| z.scale[i] != 0. && s[i].abs() < prepose::format::SUBNORMAL_CUTOFF)
            {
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

#[cfg(test)]
#[test]
fn authoring_checks_base_and_delta_scale_range() {
    let sk = RawSkeleton {
        parents: vec![prepose::NO_PARENT],
        rest_pose: vec![Transform::IDENTITY],
        ..Default::default()
    };
    let cutoff = prepose::format::SUBNORMAL_CUTOFF;
    let author = |base: f32, target: f32| {
        let base = RawAdditiveBase::Pose(vec![Transform {
            scale: Vec3::new(base, 1., 1.),
            ..Transform::IDENTITY
        }]);
        let target = RawClip {
            joints: vec![RawJointTrack {
                scale: Some(Uniform(vec![Vec3::splat(target)])),
                ..Default::default()
            }],
            ..Default::default()
        };
        compute_additive_clip(&sk, &base, &target, AdditiveMode::LocalRightMul)
    };
    for base in [0., f32::NAN, f32::INFINITY] {
        assert!(matches!(author(base, 1.), Err(CookError::InvalidInput(_))));
    }
    for (base, target) in [
        (2., cutoff),
        (-2., cutoff),
        (f32::MAX, cutoff),
        (1., cutoff * 0.5),
    ] {
        assert!(matches!(author(base, target), Err(CookError::Overflow)));
    }
    assert!(author(2., 2. * cutoff).is_ok());
    assert!(author(2., 0.).is_ok());
}
