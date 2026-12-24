use super::*;
use CookError::{Invalid, Overflow};
use error_metric::{Affine, Point};
use prepose::format::{
    MAX_JOINTS, MAX_SCALAR_TRACKS, NO_PARENT, SUBNORMAL_CUTOFF, ValidationLimits,
};

pub(crate) struct Bone {
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    pub raw_default: Transform,
    pub scale_default_floored: bool,
    pub default: Transform,
    pub samples: Vec<Transform>,
    pub step: [bool; 3],
    pub radius: f64,
    pub shell: f64,
    pub tolerance: f64,
}
pub(crate) struct Scalar {
    pub values: Vec<f32>,
    pub step: Vec<bool>,
    pub tolerance: f64,
}
pub(crate) struct Root {
    pub samples: Vec<[f32; 7]>,
    pub cycle: [f32; 7],
    pub step: bool,
}
pub(crate) fn root_transform([x, y, z, a, b, c, d]: [f32; 7]) -> Transform {
    Transform::new(
        Vec3::new(x, y, z),
        math::quat_safe_norm(Quat::from_xyzw(a, b, c, d), Quat::IDENTITY),
        Vec3::ONE,
    )
}

pub(crate) fn root_matches(a: Transform, b: Transform) -> bool {
    let q = if math::quat_dot(a.rotation, b.rotation) < 0. {
        -b.rotation
    } else {
        b.rotation
    };
    let d = a.rotation - q;
    a.is_finite()
        && b.is_finite()
        && (Point::from(a.translation) - Point::from(b.translation)).norm() <= 1e-5
        && math::quat_dot(d, d) <= 1e-10
}
impl Root {
    pub fn seam(&self) -> Transform {
        let first = root_transform(self.samples[0]);
        let cycle = root_transform(self.cycle);
        Transform::new(
            first.translation + math::quat_mul_vec3(first.rotation, cycle.translation),
            math::quat_safe_norm(
                math::quat_mul(first.rotation, cycle.rotation),
                Quat::IDENTITY,
            ),
            Vec3::ONE,
        )
    }
    fn can_trim(&self) -> bool {
        let n = self.samples.len();
        if n == 2 && !self.step {
            return false;
        }
        let end = root_transform(self.samples[n - 1]);
        let seam = self.seam();
        let mid =
            |b| error_metric::blend(root_transform(self.samples[n - 2]), b, 0.5, [self.step; 3]);
        root_matches(end, seam) && root_matches(mid(end), mid(seam))
    }
}

impl Scalar {
    fn can_trim(&self) -> bool {
        let last = self.values.len() - 1;
        let mid = |x| {
            if self.step[last - 1] {
                self.values[last - 1]
            } else {
                math::lerp_f32(self.values[last - 1], x, 0.5)
            }
        };
        let close = |a: f32, b: f32| a == b || (a as f64 - b as f64).abs() < 0.25 * self.tolerance;
        self.step[0] == self.step[last]
            && close(self.values[0], self.values[last])
            && close(mid(self.values[0]), mid(self.values[last]))
    }
}
/// Authored endpoint retained for certification of the shortened closing interval.
pub(crate) struct ClosingFrame {
    pub bones: Vec<Transform>,
    pub scalars: Vec<f32>,
    pub root: Option<[f32; 7]>,
}
pub(crate) struct SourceClip<'a> {
    pub closing: Option<ClosingFrame>,
    pub raw: &'a RawClip,
    pub config: &'a CookConfig,
    pub n: usize,
    pub shift: u8,
    pub hash: u64,
    pub bones: Vec<Bone>,
    pub scalars: Vec<Scalar>,
    pub root: Option<Root>,
    pub uniform: bool,
    pub diagnostics: Vec<CookDiagnostic>,
}
impl SourceClip<'_> {
    pub fn segments(&self) -> usize {
        self.n.div_ceil(1 << self.shift)
    }
    pub fn span(&self, i: usize) -> core::ops::Range<usize> {
        (i << self.shift)..self.n.min((i + 1) << self.shift)
    }
    pub fn times(&self) -> usize {
        (2 * self.n).saturating_sub(usize::from(!self.raw.looping || self.n < 2))
    }
}

type Rate = (u32, u32);
type Wide = [f64; 4];
trait Key: Copy {
    const ROT: bool = false;
    fn wide(self) -> Wide;
}
impl Key for f32 {
    fn wide(self) -> Wide {
        [self as f64, 0., 0., 0.]
    }
}
impl Key for Vec3 {
    fn wide(self) -> Wide {
        self.extend(0.).to_array().map(f64::from)
    }
}
impl Key for Quat {
    const ROT: bool = true;
    fn wide(self) -> Wide {
        self.to_array().map(f64::from)
    }
}
fn dot(a: Wide, b: Wide) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + (a[2] * b[2] + a[3] * b[3])
}
fn unit(v: Wide) -> Result<Wide> {
    let len = math::sqrt_f64(dot(v, v));
    if len == 0. || !len.is_finite() {
        return Err(Invalid("degenerate rotation"));
    }
    Ok(v.map(|x| x / len))
}
fn frames(seconds: f64, rate: Rate) -> Result<usize> {
    if !seconds.is_finite() || seconds < 0. {
        return Err(Invalid("invalid duration"));
    }
    let last = (seconds * rate.0 as f64 / rate.1 as f64).round();
    if last >= ValidationLimits::default().max_frames as f64 {
        return Err(Overflow);
    }
    Ok(last as usize + 1)
}
fn validate<K: Key>(track: &RawKeyframeTrack<K>, rate: Rate) -> Result<usize> {
    use RawKeyframeTrack::*;
    let (keys, n) = match track {
        Uniform(v) => (v, v.len()),
        Sparse {
            times_sec,
            values,
            in_tangents,
            out_tangents,
            interpolation,
        } => {
            if times_sec.is_empty()
                || times_sec.len() != values.len()
                || times_sec.iter().any(|&t| !t.is_finite() || t < 0.)
                || times_sec.windows(2).any(|w| w[0] >= w[1])
            {
                return Err(Invalid("invalid key times"));
            }
            for tangent in [in_tangents, out_tangents] {
                if let Some(v) = tangent {
                    if v.len() != values.len()
                        || v.iter().any(|k| !k.wide().into_iter().all(f64::is_finite))
                    {
                        return Err(Invalid("invalid tangents"));
                    }
                } else if *interpolation == RawInterpolation::CubicSpline {
                    return Err(Invalid("missing cubic tangents"));
                }
            }
            (values, frames(times_sec[times_sec.len() - 1], rate)?)
        }
    };
    if keys.iter().any(|k| {
        !k.wide().into_iter().all(f64::is_finite) || (K::ROT && dot(k.wide(), k.wide()) == 0.)
    }) {
        return Err(Invalid("invalid key value"));
    }
    Ok(n)
}
fn sample<K: Key>(track: &RawKeyframeTrack<K>, frame: usize, rate: Rate) -> Result<Wide> {
    use RawKeyframeTrack::*;
    let v = match track {
        Uniform(v) => v
            .get(frame)
            .or(v.last())
            .ok_or(Invalid("empty channel on nonempty grid"))?
            .wide(),
        Sparse {
            times_sec,
            values,
            in_tangents,
            out_tangents,
            interpolation,
        } => {
            let time = (frame as f64 * rate.1 as f64) / rate.0 as f64;
            let i = times_sec.partition_point(|&t| t <= time).saturating_sub(1);
            let a = values[i].wide();
            if time <= times_sec[i]
                || i + 1 == values.len()
                || *interpolation == RawInterpolation::Step
            {
                a
            } else {
                let b = values[i + 1].wide();
                let dt = times_sec[i + 1] - times_sec[i];
                let u = (time - times_sec[i]) / dt;
                if *interpolation == RawInterpolation::CubicSpline {
                    // Derivatives and values must stay in the author's hemisphere until evaluation.
                    let left = out_tangents.as_ref().unwrap()[i].wide();
                    let right = in_tangents.as_ref().unwrap()[i + 1].wide();
                    let u2 = u * u;
                    let u3 = u2 * u;
                    core::array::from_fn(|k| {
                        if a[k].to_bits() == b[k].to_bits() && left[k] == 0. && right[k] == 0. {
                            return a[k];
                        }
                        (2. * u3 - 3. * u2 + 1.) * a[k]
                            + (u3 - 2. * u2 + u) * dt * left[k]
                            + (-2. * u3 + 3. * u2) * b[k]
                            + (u3 - u2) * dt * right[k]
                    })
                } else {
                    let (a, b) = if K::ROT { (unit(a)?, unit(b)?) } else { (a, b) };
                    let sign = if K::ROT && dot(a, b) < 0. { -1. } else { 1. };
                    core::array::from_fn(|k| (1. - u) * a[k] + u * sign * b[k])
                }
            }
        }
    };
    if K::ROT { unit(v) } else { Ok(v) }
}
fn step<K>(t: &RawKeyframeTrack<K>) -> bool {
    matches!(
        t,
        RawKeyframeTrack::Sparse {
            interpolation: RawInterpolation::Step,
            ..
        }
    )
}
fn narrow(a: Wide) -> Result<Value> {
    let v = a.map(|x| x as f32);
    if !v.into_iter().all(f32::is_finite) {
        Err(Overflow)
    } else {
        Ok(v)
    }
}
fn floor(v: Vec3, min: f32, changed: &mut bool) -> Vec3 {
    Vec3::from_array(v.to_array().map(|x| {
        if x.abs() < min {
            *changed = true;
            min.copysign(x)
        } else {
            x
        }
    }))
}
fn positions(
    track: Option<&RawKeyframeTrack<Vec3>>,
    default: Vec3,
    joint: Option<u16>,
    n: usize,
    rate: Rate,
    cfg: &CookConfig,
    log: &mut Vec<CookDiagnostic>,
) -> Result<Vec<Point>> {
    let mut out = Vec::with_capacity(n);
    let mut distance = 0_f64;
    for i in 0..n {
        let p = match track {
            Some(t) => Point(sample(t, i, rate)?[..3].try_into().unwrap()),
            None => Point::from(default),
        };
        if !p.finite() {
            return Err(Overflow);
        }
        distance = distance.max(p.norm());
        out.push(p);
    }
    if distance > cfg.rebase_extreme_translation_threshold {
        let origin = if cfg.rebase_extreme_translations {
            out[0]
        } else {
            Point::default()
        };
        log.push(CookDiagnostic::ExtremeTranslation {
            joint,
            distance_m: distance,
            origin: origin.0,
        });
        for p in &mut out {
            *p = *p - origin;
        }
    }
    Ok(out)
}
fn root_sample(p: Point, q: Wide) -> Result<[f32; 7]> {
    let [x, y, z, w] = narrow(unit(q)?)?;
    let [a, b, c] = p.narrow().to_array();
    if !p.narrow().is_finite() {
        return Err(Overflow);
    }
    Ok([a, b, c, x, y, z, w].map(math::sanitize_zero_subnormal))
}
fn trajectory(
    root: &RawRootMotion,
    n: usize,
    rate: Rate,
    cfg: &CookConfig,
    log: &mut Vec<CookDiagnostic>,
) -> Result<Root> {
    let p = positions(
        Some(&root.translations),
        Vec3::ZERO,
        None,
        n,
        rate,
        cfg,
        log,
    )?;
    let mut rotations = Vec::with_capacity(n);
    let mut samples = Vec::with_capacity(n);
    for (i, &pos) in p.iter().enumerate() {
        let mut q = sample(&root.rotations, i, rate)?;
        if i > 0 && dot(rotations[i - 1], q) < 0. {
            q = q.map(|x| -x)
        }
        rotations.push(q);
        samples.push(root_sample(pos, q)?);
    }
    let cycle = if let Some((t, q)) = root.cycle_override {
        root_sample(Point::from(t), q.wide())?
    } else {
        let [x, y, z, w] = rotations[0];
        let [a, b, c, d] = rotations[n - 1];
        let delta = [
            w * a - x * d - y * c + z * b,
            w * b - y * d - z * a + x * c,
            w * c - z * d - x * b + y * a,
            w * d + x * a + y * b + z * c,
        ];
        root_sample(
            Affine::rotation([-x, -y, -z, w]).apply(p[n - 1] - p[0]),
            delta,
        )?
    };
    Ok(Root {
        samples,
        cycle,
        step: root.step,
    })
}
/// Compute the default FNV-1a binding digest from the original parents and rest pose.
/// Ignores the optional override, precision settings and scale floor. Equivalent
/// quaternion hemispheres and signed zeros share a canonical representation.
pub fn compute_skeleton_hash(skeleton: &RawSkeleton) -> u64 {
    let mut hash = 0xcbf29ce484222325_u64;
    let mut feed = |byte: u8| hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
    for p in &skeleton.parents {
        p.to_le_bytes().into_iter().for_each(&mut feed);
    }
    for x in &skeleton.rest_pose {
        let q = x.rotation.to_array();
        let sign = if q.iter().rev().find(|&&v| v != 0.).is_some_and(|&v| v < 0.) {
            -1.
        } else {
            1.
        };
        for v in x
            .translation
            .to_array()
            .into_iter()
            .chain(q.map(|v| v * sign))
            .chain(x.scale.to_array())
        {
            math::sanitize_zero_subnormal(v)
                .to_le_bytes()
                .into_iter()
                .for_each(&mut feed);
        }
    }
    hash
}
fn grid(clip: &RawClip, rate: Rate) -> Result<usize> {
    let mut n = 0;
    for j in &clip.joints {
        if let Some(t) = &j.rotation {
            n = n.max(validate(t, rate)?)
        }
        for t in [&j.translation, &j.scale].into_iter().flatten() {
            n = n.max(validate(t, rate)?)
        }
    }
    if let Some(root) = &clip.root_motion {
        n = n
            .max(validate(&root.rotations, rate)?)
            .max(validate(&root.translations, rate)?);
        if let Some((p, q)) = root.cycle_override {
            root_sample(Point::from(p), q.wide())?;
        }
    }
    for t in &clip.scalars {
        n = n.max(validate(&t.values, rate)?);
    }
    if let Some(time) = clip.duration_sec {
        n = frames(time, rate)?;
    }
    if n > ValidationLimits::default().max_frames as usize {
        return Err(Overflow);
    }
    Ok(n)
}
fn scalar(t: &RawScalarTrack, n: usize, rate: Rate) -> Result<Scalar> {
    let tolerance = t.error_tolerance.unwrap_or(1e-4);
    if !tolerance.is_finite() || tolerance < 0. {
        return Err(Invalid("invalid scalar tolerance"));
    }
    let mut steps = vec![step(&t.values); n];
    if let Some(mask) = &t.per_interval_step {
        if mask.len() != n && mask.len() != n.saturating_sub(1) {
            return Err(Invalid("invalid scalar interval count"));
        }
        steps[..mask.len()].copy_from_slice(mask);
        // An omitted wrap interval inherits the first interval's mode, so a
        // uniform STEP curve remains static and duplicate closures agree.
        if !mask.is_empty() && mask.len() < n {
            steps[n - 1] = mask[0];
        }
    }
    let values = (0..n)
        .map(|i| Ok(narrow(sample(&t.values, i, rate)?)?[0]))
        .collect::<Result<_>>()?;
    Ok(Scalar {
        values,
        step: steps,
        tolerance: tolerance as f64,
    })
}
fn validate_rule(rule: BonePrecisionRule) -> Result<()> {
    if !rule.error_tolerance.is_finite()
        || rule.error_tolerance <= 0.
        || !rule.shell_radius.is_finite()
        || rule.shell_radius < 0.
    {
        return Err(Invalid("invalid shell or tolerance"));
    }
    Ok(())
}
fn check_working_set(raw: &RawClip, frames: usize, limit: usize) -> Result<()> {
    // Global folding retains both the reference grid and a subtree cache at
    // integer and half frames. Include local poses, track values and scratch.
    let bone_bytes = error_metric::working_bytes_per_bone_frame();
    let scalar_bytes = size_of::<(f32, bool)>() + 2 * size_of::<Value>();
    let root_bytes = if raw.root_motion.is_some() {
        size_of::<(Point, Wide, [f32; 7])>()
    } else {
        0
    };
    let per_frame = (raw.joints.len() as u64)
        .checked_mul(bone_bytes as u64)
        .and_then(|v| v.checked_add((raw.scalars.len() as u64).checked_mul(scalar_bytes as u64)?))
        .and_then(|v| v.checked_add(root_bytes as u64))
        .ok_or(Overflow)?;
    let estimated_bytes = per_frame.checked_mul(frames as u64).ok_or(Overflow)?;
    if estimated_bytes > limit as u64 {
        return Err(CookError::WorkingSetExceeded {
            estimated_bytes,
            max_bytes: limit as u64,
        });
    }
    Ok(())
}

pub(crate) fn prepare<'a>(
    sk: &RawSkeleton,
    raw: &'a RawClip,
    config: &'a CookConfig,
) -> Result<SourceClip<'a>> {
    let count = sk.parents.len();
    if count > MAX_JOINTS
        || raw.scalars.len() > MAX_SCALAR_TRACKS
        || count != raw.joints.len()
        || count != sk.rest_pose.len()
        || sk
            .bone_shell_radii
            .as_ref()
            .is_some_and(|v| v.len() != count)
        || sk
            .parents
            .iter()
            .enumerate()
            .any(|(i, &p)| p != NO_PARENT && p as usize >= i)
    {
        return Err(Invalid("invalid skeleton topology or track count"));
    }
    if raw.sample_rate_den == 0
        || raw.sample_rate_num == 0
        || !matches!(config.segment_shift, None | Some(4 | 5))
        || !(SUBNORMAL_CUTOFF..=1.).contains(&config.scale_floor)
        || !(0.0..=1.).contains(&config.strip_tolerance_factor)
        || !config.rebase_extreme_translation_threshold.is_finite()
        || config.rebase_extreme_translation_threshold < 0.
    {
        return Err(Invalid("invalid sample rate or cook settings"));
    }
    validate_rule(config.default_precision.rule())?;
    let mut rules = vec![config.default_precision.rule(); count];
    for &(i, preset) in &config.per_bone_precision {
        validate_rule(preset.rule())?;
        *rules
            .get_mut(i as usize)
            .ok_or(Invalid("unknown precision joint"))? = preset.rule();
    }
    let rate = (raw.sample_rate_num, raw.sample_rate_den);
    let n = grid(raw, rate)?;
    check_working_set(raw, n, config.max_working_bytes)?;
    let mut diagnostics = vec![];
    let mut rest = sk.rest_pose.clone();
    let mut bones: Vec<Bone> = Vec::with_capacity(count);
    let mut uniform = true;
    for (i, joint) in raw.joints.iter().enumerate() {
        let mut changed = false;
        let x = &mut rest[i];
        if !x.is_finite() {
            return Err(Invalid("nonfinite rest transform"));
        }
        x.rotation = Quat::from_array(narrow(unit(x.rotation.wide())?)?);
        x.scale = floor(x.scale, config.scale_floor, &mut changed);
        let (raw_default, default) =
            if raw.default_pose_source == DefaultPoseSource::SkeletonBindPose {
                (sk.rest_pose[i], *x)
            } else {
                (Transform::IDENTITY, Transform::IDENTITY)
            };
        let mut samples: Vec<Transform> = Vec::with_capacity(n);
        let positions = positions(
            joint.translation.as_ref(),
            default.translation,
            Some(i as u16),
            n,
            rate,
            config,
            &mut diagnostics,
        )?;
        for (f, p) in positions.into_iter().enumerate() {
            let mut q = match &joint.rotation {
                Some(t) => Quat::from_array(narrow(sample(t, f, rate)?)?),
                None => default.rotation,
            };
            // At an additive half-turn the authored hemisphere determines the
            // direction at partial weight, even if the previous key disagrees.
            if raw.additive_mode == AdditiveMode::None
                && f > 0
                && math::quat_dot(samples[f - 1].rotation, q) < 0.
            {
                q = -q;
            }
            let scale = match &joint.scale {
                Some(t) => Vec3::from_slice(&narrow(sample(t, f, rate)?)?),
                None => default.scale,
            };
            let scale = floor(scale, config.scale_floor, &mut changed);
            uniform &= scale.x == scale.y && scale.y == scale.z;
            if !p.narrow().is_finite() {
                return Err(Overflow);
            }
            samples.push(Transform::new(p.narrow(), q, scale));
        }
        if changed {
            diagnostics.push(CookDiagnostic::ScaleFloored(i as u16))
        }
        let parent = (sk.parents[i] != NO_PARENT).then_some(sk.parents[i] as usize);
        if let Some(p) = parent {
            bones[p].children.push(i);
        }
        let mut rule = rules[i];
        if let Some(r) = &sk.bone_shell_radii {
            rule.shell_radius = r[i];
        }
        validate_rule(rule)?;
        let radius = rule.shell_radius as f64;
        bones.push(Bone {
            raw_default,
            scale_default_floored: raw_default.scale != default.scale,
            default,
            parent,
            children: vec![],
            samples,
            step: [
                joint.rotation.as_ref().is_some_and(step),
                joint.translation.as_ref().is_some_and(step),
                joint.scale.as_ref().is_some_and(step),
            ],
            radius,
            shell: radius,
            tolerance: rule.error_tolerance as f64,
        });
    }
    // In compensated FK each local scale acts only on its own shell and
    // immediate child offsets. Propagate the remaining reach in rigid axes.
    let max_scale: Vec<_> = bones
        .iter()
        .zip(&rest)
        .map(|(b, x)| {
            b.samples
                .iter()
                .chain([x])
                .map(|x| x.scale.abs().max_element() as f64)
                .fold(0., f64::max)
        })
        .collect();
    for i in (0..count).rev() {
        if let Some(p) = bones[i].parent {
            let mut reach = 0.0_f64;
            for x in bones[i].samples.iter().chain([&rest[i]]) {
                let offset = Point::from(x.translation).norm();
                let scale = x.scale.abs().max_element() as f64;
                let extent = match config.scale_inheritance {
                    ScaleInheritance::FullAffine => offset + bones[i].shell * scale,
                    ScaleInheritance::IgnoreParentScale => {
                        let tail = (bones[i].radius * scale).max(bones[i].shell);
                        max_scale[p] * offset + tail
                    }
                };
                reach = reach.max(extent);
            }
            if !reach.is_finite() {
                return Err(Overflow);
            }
            bones[p].shell = bones[p].shell.max(reach);
        }
    }
    let root = raw
        .root_motion
        .as_ref()
        .filter(|_| n > 0)
        .map(|r| trajectory(r, n, rate, config, &mut diagnostics))
        .transpose()?;
    let scalars = raw
        .scalars
        .iter()
        .map(|t| scalar(t, n, rate))
        .collect::<Result<Vec<_>>>()?;
    let hash = sk
        .skeleton_hash
        .unwrap_or_else(|| compute_skeleton_hash(sk));
    let mut source = SourceClip {
        closing: None,
        raw,
        config,
        n,
        shift: 0,
        hash,
        bones,
        scalars,
        root,
        uniform,
        diagnostics,
    };
    if raw.looping
        && config.deduplicate_loop_end_frame
        && n >= 2
        && source.scalars.iter().all(Scalar::can_trim)
        && source.root.as_ref().is_none_or(Root::can_trim)
        && error_metric::matching_endpoints(&source)
    {
        source.n -= 1;
        source.closing = Some(ClosingFrame {
            bones: source
                .bones
                .iter_mut()
                .map(|b| b.samples.pop().unwrap())
                .collect(),
            scalars: source
                .scalars
                .iter_mut()
                .map(|s| {
                    s.step.pop();
                    s.values.pop().unwrap()
                })
                .collect(),
            root: source.root.as_mut().and_then(|r| r.samples.pop()),
        });
        source.diagnostics.push(CookDiagnostic::LoopEndRemoved);
    }
    source.shift = config
        .segment_shift
        .unwrap_or(if source.n <= 32 { 5 } else { 4 });
    Ok(source)
}
