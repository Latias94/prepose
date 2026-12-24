//! Wide-SIMD 5-backend bit-exact pose blending, additive/subtractive layers, and root blending.
//!
//! [`PoseBlender`] operates directly on `AoSoA<8>` buffers (`LocalPoseRef`, `LocalPoseMut`,
//! `PoseAccumulatorMut`) with zero heap allocations, skipping scale streams completely for
//! rigid rigs and aligning quaternion hemispheres canonically across `Scalar4`, `SSE2`,
//! `AVX2`, `NEON`, and `Wasm128`.
//!
//! [`blend_root_motion`] combines per-layer [`RootMotionDelta`] displacements using either
//! linear averaging or `DirectionAndLength` blending with deterministic cancellation fallback.

use crate::error::BlendError;
use crate::types::{
    AdditivePoseRef, LocalPoseMut, LocalPoseRef, PoseAccumulatorMut, RootMotionDelta,
    RootTranslationBlend,
};
use crate::{NO_PARENT, ScaleBlock8, SkeletonView, TrBlock8, math, pose::check_count};
use glam::{Quat, Vec3};
use verim::simd::{Simd, SimdDispatch, SimdLevel, SimdMode, dispatch_simd};

/// Configuration for multi-layer pose blending.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BlendModeConfig {
    /// Minimum accumulated weight threshold before blending in rest pose (default `0.1`;
    /// use `1.0` for linear fade-to-rest).
    pub threshold: f32,
    /// SIMD backend execution mode (`Auto` selects fastest bit-exact backend).
    pub simd_mode: SimdMode,
    /// Clamp additive/subtractive effective weights to `[-1.0, 1.0]` when `true`.
    pub clamp_additive_weight: bool,
}

impl Default for BlendModeConfig {
    fn default() -> Self {
        Self {
            threshold: 0.1,
            simd_mode: SimdMode::Auto,
            clamp_additive_weight: false,
        }
    }
}

/// Single layer descriptor for batch pose blending.
#[derive(Copy, Clone, Debug)]
pub struct BlendLayer<'a> {
    /// Sampled pose for this layer.
    pub pose: LocalPoseRef<'a>,
    /// Global layer weight (non-positive weights are skipped for normal layers).
    pub weight: f32,
    /// Optional per-joint weight mask (`len == pose.joint_count()`).
    pub joint_mask: Option<&'a [f32]>,
    /// Optional coverage mask from [`crate::binding::ClipBinding`].
    pub coverage_mask: Option<&'a [f32]>,
}

/// Stateless wide-SIMD pose blending engine supporting both streaming and batch blending.
#[derive(Copy, Clone, Debug, Default)]
pub struct PoseBlender;

impl PoseBlender {
    /// Reset an accumulator to zero before streaming layers.
    pub fn begin(acc: &mut PoseAccumulatorMut<'_>) {
        acc.reset();
    }

    /// Accumulate a positive-weight layer, promoting global sums to per-joint
    /// weight and scale streams only when the first layer needs them.
    pub fn accumulate_layer(
        acc: &mut PoseAccumulatorMut<'_>,
        layer: BlendLayer<'_>,
        mode: SimdMode,
    ) -> Result<(), BlendError> {
        layer.validate(acc.joint_count, false)?;
        let meta = &mut *acc.meta;
        if meta.num_passes == u32::MAX {
            return Err(BlendError::InvalidWeight);
        }
        if layer.weight <= 0.0 {
            return Ok(());
        }
        // Caller-owned metadata can be reborrowed with a different storage set.
        if meta.has_non_unit_scale && acc.scale.is_none() {
            return Err(BlendError::MissingScaleStorage);
        }
        if !layer.pose.all_scales_unit() && !meta.has_non_unit_scale {
            let scales = acc
                .scale
                .as_deref_mut()
                .ok_or(BlendError::MissingScaleStorage)?;
            if meta.num_passes > 0 {
                for (b, block) in scales.iter_mut().enumerate() {
                    let mut prev = if meta.has_partial_pass {
                        acc.weights[b]
                    } else {
                        [meta.global_weight; 8]
                    };
                    prev[(acc.joint_count - b * 8).min(8)..].fill(0.0);
                    *block = ScaleBlock8 {
                        sx: prev,
                        sy: prev,
                        sz: prev,
                    };
                }
            }
            meta.has_non_unit_scale = true;
        }
        let masked = layer.joint_mask.is_some() || layer.coverage_mask.is_some();
        if masked && !meta.has_partial_pass {
            if meta.num_passes > 0 {
                acc.weights.fill([meta.global_weight; 8]);
                let rem = acc.joint_count % 8;
                if rem != 0 {
                    acc.weights[acc.joint_count / 8][rem..].fill(0.0);
                }
            }
            meta.has_partial_pass = true;
        }
        if !masked && !(acc.meta.global_weight + layer.weight).is_finite() {
            return Err(BlendError::InvalidWeight);
        }
        dispatch_simd(SimdLevel::resolve(mode), Accumulate { acc, layer });
        if !masked {
            acc.meta.global_weight += layer.weight;
        }
        acc.meta.num_passes += 1;
        Ok(())
    }

    /// Complete underweight joints with rest contributions and normalize the result.
    pub fn finalize(
        acc: &PoseAccumulatorMut<'_>,
        rest: LocalPoseRef<'_>,
        config: &BlendModeConfig,
        out: &mut LocalPoseMut<'_>,
    ) -> Result<(), BlendError> {
        if !config.threshold.is_finite() || config.threshold <= 0.0 {
            return Err(BlendError::InvalidThreshold);
        }
        check_count(acc.joint_count, rest.joint_count())?;
        check_count(acc.joint_count, out.joint_count())?;
        let scaled = acc.has_non_unit_scale() || !rest.all_scales_unit();
        if (scaled && !out.has_scale_storage()) || (acc.has_non_unit_scale() && acc.scale.is_none())
        {
            return Err(BlendError::MissingScaleStorage);
        }
        out.set_all_scales_unit(!scaled);
        let all_finite = dispatch_simd(
            SimdLevel::resolve(config.simd_mode),
            Finalize {
                acc,
                rest,
                threshold: config.threshold,
                out,
            },
        );
        out.restore_padding_lanes();
        if !all_finite {
            return Err(BlendError::InvalidWeight);
        }
        Ok(())
    }

    /// Reset, accumulate in slice order, and finalize a batch of layers.
    pub fn blend_layers(
        layers: &[BlendLayer<'_>],
        rest: LocalPoseRef<'_>,
        config: &BlendModeConfig,
        acc: &mut PoseAccumulatorMut<'_>,
        out: &mut LocalPoseMut<'_>,
    ) -> Result<(), BlendError> {
        Self::begin(acc);
        for &layer in layers {
            Self::accumulate_layer(acc, layer, config.simd_mode)?;
        }
        Self::finalize(acc, rest, config, out)
    }

    /// Apply a local right-multiplied additive or subtractive layer.
    pub fn apply_additive_local(
        base: &mut LocalPoseMut<'_>,
        additive: AdditivePoseRef<'_>,
        weight: f32,
        joint_mask: Option<&[f32]>,
        coverage_mask: Option<&[f32]>,
        config: &BlendModeConfig,
    ) -> Result<(), BlendError> {
        let layer = BlendLayer {
            pose: additive.as_local_ref(),
            weight,
            joint_mask,
            coverage_mask,
        };
        layer.validate_additive(base, config.clamp_additive_weight)?;
        if weight != 0.0 {
            layer.apply(base, config, true);
        }
        Ok(())
    }

    /// Apply rotations in model axes and translations and scales in local axes.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_additive_mesh_space(
        skeleton: &SkeletonView<'_>,
        base: &mut LocalPoseMut<'_>,
        additive: AdditivePoseRef<'_>,
        weight: f32,
        joint_mask: Option<&[f32]>,
        coverage_mask: Option<&[f32]>,
        config: &BlendModeConfig,
        model_rot_scratch: &mut [Quat],
    ) -> Result<(), BlendError> {
        let n = base.joint_count();
        check_count(n, skeleton.parents.len())?;
        check_count(n, model_rot_scratch.len())?;
        for (j, &parent) in skeleton.parents.iter().enumerate() {
            if parent != NO_PARENT && parent as usize >= j {
                return Err(BlendError::InvalidTopology { joint: j, parent });
            }
        }
        let layer = BlendLayer {
            pose: additive.as_local_ref(),
            weight,
            joint_mask,
            coverage_mask,
        };
        layer.validate_additive(base, config.clamp_additive_weight)?;
        if weight == 0.0 {
            return Ok(());
        }
        // Finish all parent dependencies before replacing any model rotation.
        for (j, &parent) in skeleton.parents.iter().enumerate() {
            let local = base.as_ref().rotation(j);
            model_rot_scratch[j] = if parent == NO_PARENT {
                local
            } else {
                math::quat_mul(model_rot_scratch[parent as usize], local)
            };
        }
        for (j, model) in model_rot_scratch.iter_mut().enumerate() {
            let eff = layer.signed_weight(j, config.clamp_additive_weight);
            if eff != 0.0 {
                let dq = math::quat_nlerp(Quat::IDENTITY, layer.pose.rotation(j), eff.abs());
                *model = math::quat_mul(if eff < 0.0 { dq.conjugate() } else { dq }, *model);
            }
        }
        for (j, &parent) in skeleton.parents.iter().enumerate() {
            // An unchanged child still needs compensation if its parent moved.
            if (joint_mask.is_some() || coverage_mask.is_some())
                && layer.signed_weight(j, config.clamp_additive_weight) == 0.0
                && (parent == NO_PARENT
                    || layer.signed_weight(parent as usize, config.clamp_additive_weight) == 0.0)
            {
                continue;
            }
            let model = model_rot_scratch[j];
            let local = if parent == NO_PARENT {
                model
            } else {
                math::quat_mul(model_rot_scratch[parent as usize].conjugate(), model)
            };
            base.set_rotation(j, math::quat_safe_norm(local, base.as_ref().rotation(j)));
        }
        layer.apply(base, config, false);
        Ok(())
    }
}

impl BlendLayer<'_> {
    fn validate(&self, n: usize, signed: bool) -> Result<(), BlendError> {
        if !self.weight.is_finite() {
            return Err(BlendError::InvalidWeight);
        }
        check_count(n, self.pose.joint_count())?;
        for mask in [self.joint_mask, self.coverage_mask].into_iter().flatten() {
            if mask.len() != n {
                return Err(BlendError::MaskLengthMismatch {
                    expected: n,
                    actual: mask.len(),
                });
            }
        }
        if self.joint_mask.is_some() || self.coverage_mask.is_some() {
            for j in 0..n {
                let [joint, coverage] = self.factors(j);
                if !joint.is_finite()
                    || !coverage.is_finite()
                    || !self.product(joint, coverage, signed).is_finite()
                {
                    return Err(BlendError::InvalidWeight);
                }
            }
        }
        Ok(())
    }

    fn factors(&self, j: usize) -> [f32; 2] {
        [self.joint_mask, self.coverage_mask].map(|mask| mask.map_or(1.0, |m| m[j]))
    }

    fn product(&self, joint: f32, coverage: f32, signed: bool) -> f32 {
        let inactive = |v| if signed { v == 0.0 } else { v <= 0.0 };
        if inactive(self.weight) || inactive(joint) || inactive(coverage) {
            return 0.0;
        }
        self.weight * joint * coverage
    }

    fn signed_weight(&self, j: usize, clamp: bool) -> f32 {
        let [joint, coverage] = self.factors(j);
        let w = self.product(joint, coverage, true);
        if clamp { w.clamp(-1.0, 1.0) } else { w }
    }

    fn validate_additive(&self, base: &LocalPoseMut<'_>, clamp: bool) -> Result<(), BlendError> {
        self.validate(base.joint_count(), true)?;
        if self.weight == 0.0 || self.pose.all_scales_unit() {
            return Ok(());
        }
        if !base.has_scale_storage() {
            return Err(BlendError::MissingScaleStorage);
        }
        // Preflight the same signed mask product and interpolation as the wide pass.
        if self.weight < 0.0 || self.joint_mask.is_some() || self.coverage_mask.is_some() {
            for joint in 0..base.joint_count() {
                let eff = self.signed_weight(joint, clamp);
                if eff < 0.0 {
                    let denom = math::vec3_lerp(Vec3::ONE, self.pose.scale(joint), -eff);
                    if denom.abs().min_element() < 1e-6 {
                        return Err(BlendError::SingularSubtractiveScale { joint });
                    }
                }
            }
        }
        Ok(())
    }

    fn apply(self, base: &mut LocalPoseMut<'_>, config: &BlendModeConfig, local_rotation: bool) {
        dispatch_simd(
            SimdLevel::resolve(config.simd_mode),
            Additive {
                base,
                layer: self,
                clamp: config.clamp_additive_weight,
                local_rotation,
            },
        );
        if !self.pose.all_scales_unit() {
            base.set_all_scales_unit(false);
        }
        base.restore_padding_lanes();
    }

    #[inline(always)]
    fn weights<S: Simd>(&self, s: S, start: usize, signed: bool) -> S::F32s {
        let count = self.pose.joint_count().saturating_sub(start);
        let zero = s.splat_f32(0.0);
        let mut w = s.splat_f32(self.weight);
        let load = |mask: &[f32]| {
            if count >= S::LANES {
                s.load_f32s(&mask[start..])
            } else {
                let mut tail = [0.0; 8];
                tail[..count].copy_from_slice(&mask[mask.len() - count..]);
                s.load_f32s(&tail)
            }
        };
        if self.joint_mask.is_some() || self.coverage_mask.is_some() {
            let [joint, coverage] = [self.joint_mask, self.coverage_mask]
                .map(|m| m.map_or_else(|| s.splat_f32(1.0), load));
            let inactive = |v| {
                if signed {
                    s.cmp_eq(v, zero)
                } else {
                    s.cmp_le(v, zero)
                }
            };
            let skip = s.mask_or(inactive(w), s.mask_or(inactive(joint), inactive(coverage)));
            // Suppress the first multiply too: MAX * 2 * 0 must never form Inf * 0.
            let active = s.select(skip, zero, w);
            w = s.select(skip, zero, s.mul(s.mul(active, joint), coverage));
        }
        if count < S::LANES {
            s.select(s.active_lanes_mask(count), w, s.splat_f32(0.0))
        } else {
            w
        }
    }
}

// Quaternion registers in XYZW order, each spanning independent joints.
#[inline(always)]
fn rotation<S: Simd>(s: S, block: &TrBlock8, sub: usize) -> [S::F32s; 4] {
    [&block.rx, &block.ry, &block.rz, &block.rw].map(|v| s.load_f32s(&v[sub..]))
}

#[inline(always)]
fn store_rotation<S: Simd>(s: S, block: &mut TrBlock8, sub: usize, q: [S::F32s; 4]) {
    for (dst, v) in [&mut block.rx, &mut block.ry, &mut block.rz, &mut block.rw]
        .into_iter()
        .zip(q)
    {
        s.store_f32s(v, &mut dst[sub..]);
    }
}

#[inline(always)]
fn add_aligned<S: Simd>(s: S, a: [S::F32s; 4], b: [S::F32s; 4], w: S::F32s) -> [S::F32s; 4] {
    let dot = math::simd_quat_dot(s, a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]);
    let flip = s.cmp_lt(dot, s.splat_f32(0.0));
    core::array::from_fn(|i| s.add(a[i], s.mul(s.neg_if(flip, b[i]), w)))
}

#[inline(always)]
fn normalize<S: Simd>(s: S, q: [S::F32s; 4], fallback: [S::F32s; 4]) -> [S::F32s; 4] {
    let [x, y, z, w] = fallback;
    math::simd_quat_safe_norm(s, q[0], q[1], q[2], q[3], x, y, z, w).into()
}

#[inline(always)]
fn scales<S: Simd>(s: S, pose: LocalPoseRef<'_>, b: usize, sub: usize) -> [S::F32s; 3] {
    if pose.all_scales_unit() {
        return [s.splat_f32(1.0); 3];
    }
    let block = &pose.scale.unwrap()[b];
    [&block.sx, &block.sy, &block.sz].map(|v| s.load_f32s(&v[sub..]))
}

struct Accumulate<'a, 'b> {
    acc: &'a mut PoseAccumulatorMut<'b>,
    layer: BlendLayer<'a>,
}

impl SimdDispatch for Accumulate<'_, '_> {
    type Output = ();
    #[inline(always)]
    fn call<S: Simd>(self, s: S) {
        let Self { acc, layer } = self;
        for (b, (dst, src)) in acc.tr.iter_mut().zip(layer.pose.tr).enumerate() {
            let mut sub = 0;
            while sub < 8 {
                let w = layer.weights(s, b * 8 + sub, false);
                let zero_w = s.cmp_eq(w, s.splat_f32(0.0));
                let accumulate = |dst: &mut [f32; 8], v| {
                    let old = s.load_f32s(&dst[sub..]);
                    let sum = s.add(old, s.mul(v, w));
                    s.store_f32s(s.select(zero_w, old, sum), &mut dst[sub..]);
                };
                accumulate(&mut dst.tx, s.load_f32s(&src.tx[sub..]));
                accumulate(&mut dst.ty, s.load_f32s(&src.ty[sub..]));
                accumulate(&mut dst.tz, s.load_f32s(&src.tz[sub..]));
                let old = rotation(s, dst, sub);
                let q = add_aligned(s, old, rotation(s, src, sub), w);
                store_rotation(
                    s,
                    dst,
                    sub,
                    core::array::from_fn(|i| s.select(zero_w, old[i], q[i])),
                );
                if acc.meta.has_partial_pass {
                    let weights = &mut acc.weights[b][sub..];
                    s.store_f32s(s.add(s.load_f32s(weights), w), weights);
                }
                if acc.meta.has_non_unit_scale {
                    let scale = &mut acc.scale.as_deref_mut().unwrap()[b];
                    let [x, y, z] = scales(s, layer.pose, b, sub);
                    accumulate(&mut scale.sx, x);
                    accumulate(&mut scale.sy, y);
                    accumulate(&mut scale.sz, z);
                }
                sub += S::LANES;
            }
        }
    }
}

struct Finalize<'a, 'b, 'c> {
    acc: &'a PoseAccumulatorMut<'b>,
    rest: LocalPoseRef<'a>,
    threshold: f32,
    out: &'a mut LocalPoseMut<'c>,
}

impl SimdDispatch for Finalize<'_, '_, '_> {
    type Output = bool;
    #[inline(always)]
    fn call<S: Simd>(self, s: S) -> bool {
        let Self {
            acc,
            rest,
            threshold,
            out,
        } = self;
        let zero = s.splat_f32(0.0);
        let threshold = s.splat_f32(threshold);
        let global = if acc.num_passes() == 0 {
            zero
        } else {
            s.splat_f32(acc.global_weight())
        };
        let full_mask = (1_u32 << S::LANES) - 1;
        let mut all_ok = s.cmp_eq(zero, zero);
        for b in 0..out.block_count() {
            let src = &acc.tr[b];
            let r = &rest.tr[b];
            let mut sub = 0;
            while sub < 8 {
                let dst = &mut out.tr[b];
                let load = |v: &[f32; 8]| s.load_f32s(&v[sub..]);
                let w = if acc.has_partial_pass() && acc.num_passes() != 0 {
                    load(&acc.weights[b])
                } else {
                    global
                };
                all_ok = s.mask_and(all_ok, math::simd_is_finite(s, w));
                let empty = s.cmp_eq(w, zero);
                let rest_w = s.max_zero(s.sub(threshold, w));
                let denom = s.max(w, threshold);
                let mut finish = |dst: &mut [f32; 8], sum, fallback| {
                    let value = s.div(s.add(sum, s.mul(fallback, rest_w)), denom);
                    let result = s.select(empty, fallback, s.canonicalize_zero(value));
                    all_ok = s.mask_and(all_ok, math::simd_is_finite(s, result));
                    s.store_f32s(result, &mut dst[sub..]);
                };
                finish(&mut dst.tx, load(&src.tx), load(&r.tx));
                finish(&mut dst.ty, load(&src.ty), load(&r.ty));
                finish(&mut dst.tz, load(&src.tz), load(&r.tz));
                let rq = rotation(s, r, sub);
                let q = normalize(s, add_aligned(s, rotation(s, src, sub), rq, rest_w), rq);
                store_rotation(
                    s,
                    dst,
                    sub,
                    core::array::from_fn(|i| s.select(empty, rq[i], q[i])),
                );
                if !out.all_scales_unit.get() {
                    let sums = if acc.has_non_unit_scale() {
                        let block = &acc.scale.as_deref().unwrap()[b];
                        [load(&block.sx), load(&block.sy), load(&block.sz)]
                    } else {
                        [w; 3]
                    };
                    let scale = &mut out.scale_blocks_mut_raw().unwrap()[b];
                    let rs = scales(s, rest, b, sub);
                    finish(&mut scale.sx, sums[0], rs[0]);
                    finish(&mut scale.sy, sums[1], rs[1]);
                    finish(&mut scale.sz, sums[2], rs[2]);
                }
                sub += S::LANES;
            }
        }
        s.bitmask(all_ok) == full_mask
    }
}

struct Additive<'a, 'b> {
    base: &'a mut LocalPoseMut<'b>,
    layer: BlendLayer<'a>,
    clamp: bool,
    local_rotation: bool,
}

impl SimdDispatch for Additive<'_, '_> {
    type Output = ();
    #[inline(always)]
    fn call<S: Simd>(self, s: S) {
        let Self {
            base,
            layer,
            clamp,
            local_rotation,
        } = self;
        let zero = s.splat_f32(0.0);
        let one = s.splat_f32(1.0);
        for (b, (dst, src)) in base.tr.iter_mut().zip(layer.pose.tr).enumerate() {
            let mut sub = 0;
            while sub < 8 {
                let mut eff = layer.weights(s, b * 8 + sub, true);
                if clamp {
                    eff = s.max(s.neg(one), s.min(one, eff));
                }
                let subtract = s.cmp_lt(eff, zero);
                let inactive = s.cmp_eq(eff, zero);
                let aw = s.abs(eff);
                let store = |dst: &mut [f32; 8], old, new| {
                    s.store_f32s(
                        s.select(inactive, old, s.canonicalize_zero(new)),
                        &mut dst[sub..],
                    );
                };
                let translate = |dst: &mut [f32; 8], delta: &[f32; 8]| {
                    let old = s.load_f32s(&dst[sub..]);
                    store(dst, old, s.add(old, s.mul(s.load_f32s(&delta[sub..]), eff)));
                };
                translate(&mut dst.tx, &src.tx);
                translate(&mut dst.ty, &src.ty);
                translate(&mut dst.tz, &src.tz);
                if local_rotation {
                    let id = [zero, zero, zero, one];
                    let add = rotation(s, src, sub);
                    let flip = s.cmp_lt(add[3], zero);
                    let interpolated = core::array::from_fn(|i| {
                        math::simd_lerp(s, id[i], s.neg_if(flip, add[i]), aw)
                    });
                    let [x, y, z, w] = normalize(s, interpolated, id);
                    let old = rotation(s, dst, sub);
                    let product = math::simd_quat_mul(
                        s,
                        old[0],
                        old[1],
                        old[2],
                        old[3],
                        s.neg_if(subtract, x),
                        s.neg_if(subtract, y),
                        s.neg_if(subtract, z),
                        w,
                    );
                    let q = normalize(s, product.into(), old);
                    store_rotation(
                        s,
                        dst,
                        sub,
                        core::array::from_fn(|i| s.select(inactive, old[i], q[i])),
                    );
                }
                let base_unit = base.all_scales_unit.get();
                if !layer.pose.all_scales_unit() {
                    let scale = &mut base.scale.as_deref_mut().unwrap()[b];
                    let apply_scale = |dst: &mut [f32; 8], delta| {
                        let old = if base_unit {
                            one
                        } else {
                            s.load_f32s(&dst[sub..])
                        };
                        let factor = math::simd_lerp(s, one, delta, aw);
                        let denom = s.select(subtract, factor, one);
                        store(
                            dst,
                            old,
                            s.select(subtract, s.div(old, denom), s.mul(old, factor)),
                        );
                    };
                    let [x, y, z] = scales(s, layer.pose, b, sub);
                    apply_scale(&mut scale.sx, x);
                    apply_scale(&mut scale.sy, y);
                    apply_scale(&mut scale.sz, z);
                }
                sub += S::LANES;
            }
        }
    }
}

/// Blend positive finite contributions to a rigid root displacement.
///
/// # Example
///
/// ```
/// use glam::{Quat, Vec3};
/// use prepose::{RootMotionDelta, RootTranslationBlend, blend_root_motion};
///
/// let walk = RootMotionDelta { translation: Vec3::new(0.0, 0.0, 1.0), rotation: Quat::IDENTITY };
/// let run = RootMotionDelta { translation: Vec3::new(0.0, 0.0, 3.0), rotation: Quat::IDENTITY };
/// let blended = blend_root_motion(
///     &[(walk, 0.5), (run, 0.5)],
///     RootTranslationBlend::DirectionAndLength { cancel_eps: 1e-4 },
/// );
/// assert!((blended.translation.z - 2.0).abs() < 1e-6);
/// ```
pub fn blend_root_motion(
    layers: &[(RootMotionDelta, f32)],
    policy: RootTranslationBlend,
) -> RootMotionDelta {
    let valid = |(delta, w): &&(RootMotionDelta, f32)| {
        w.is_finite() && *w > 0.0 && delta.translation.is_finite() && delta.rotation.is_finite()
    };
    let layers = layers.iter().filter(valid);
    let max_w = layers.clone().map(|&(_, w)| w).fold(0.0, f32::max);
    if max_w == 0.0 {
        return RootMotionDelta::IDENTITY;
    }
    let mut total = 0.0;
    let mut sum = [0.0; 3];
    let mut rotation = Quat::from_xyzw(0.0, 0.0, 0.0, 0.0);
    let mut dir = Vec3::ZERO;
    let mut length = 0.0;
    for &(delta, weight) in layers {
        let w = weight / max_w;
        total += f64::from(w);
        let t = delta.translation;
        for (component, value) in sum.iter_mut().zip(t.to_array()) {
            *component += f64::from(value) * f64::from(w);
        }
        let q = delta.rotation;
        let aligned = if math::quat_dot(rotation, q) < 0.0 {
            -q
        } else {
            q
        };
        rotation += aligned * w;
        if matches!(policy, RootTranslationBlend::DirectionAndLength { .. }) {
            dir += math::vec3_normalize_or(t, Vec3::ZERO) * w;
            length += f64::from(math::vec3_length(t)) * f64::from(w);
        }
    }
    let mut translation = Vec3::from_array(sum.map(|v| (v / total) as f32));
    if let RootTranslationBlend::DirectionAndLength { cancel_eps } = policy {
        let dir_len = math::vec3_length(dir);
        let weighted_len = (length / total) as f32;
        if weighted_len.is_finite()
            && weighted_len > 1e-12
            && dir_len > cancel_eps.max(0.0) * total as f32
        {
            translation = (dir / dir_len) * weighted_len;
        }
    }
    RootMotionDelta {
        translation,
        rotation: math::quat_safe_norm(rotation, Quat::IDENTITY),
    }
}

#[cfg(test)]
mod borrowed_tests {
    use super::*;
    use crate::AccumulatorMeta;

    #[test]
    fn scale_free_blend_keeps_tiny_values_and_skips_reserved_scale() {
        let mut src = TrBlock8::IDENTITY;
        src.tx[0] = 1e-25;
        let src = [src];
        let pose = LocalPoseRef::try_new(1, &src, None, true).unwrap();
        let mut sums = [TrBlock8::ZERO];
        let mut weights = [[0.0; 8]];
        let mut meta = AccumulatorMeta::default();
        let mut scale = [ScaleBlock8::IDENTITY];
        let mut acc =
            PoseAccumulatorMut::try_new(1, &mut sums, Some(&mut scale), &mut weights, &mut meta)
                .unwrap();
        let layer = BlendLayer {
            pose,
            weight: 1.0,
            joint_mask: None,
            coverage_mask: None,
        };
        PoseBlender::accumulate_layer(&mut acc, layer, SimdMode::Auto).unwrap();
        assert_eq!(acc.scale_blocks().unwrap(), &[ScaleBlock8::IDENTITY]);
        assert_eq!(
            acc.tr_blocks()[0].rw,
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        );
        let mut out = [TrBlock8::ZERO];
        let mut view = LocalPoseMut::try_new(1, &mut out, None).unwrap();
        PoseBlender::finalize(&acc, pose, &BlendModeConfig::default(), &mut view).unwrap();
        assert_eq!(view.as_ref().tr_blocks(), &src);
    }
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;
    use crate::{LocalPose, PoseAccumulator, Transform};
    use alloc::vec::Vec;

    fn layer(pose: &LocalPose, weight: f32) -> BlendLayer<'_> {
        BlendLayer {
            pose: pose.as_ref(),
            weight,
            joint_mask: None,
            coverage_mask: None,
        }
    }

    fn delta(pose: &LocalPose) -> AdditivePoseRef<'_> {
        AdditivePoseRef::from_local_ref(pose.as_ref())
    }

    fn snapshot(pose: &LocalPose, bits: &mut Vec<u32>) {
        for (b, tr) in pose.tr.iter().enumerate() {
            let scale = &pose.scale.as_ref().unwrap()[b];
            for (v, neutral) in [
                (&tr.tx, 0.0f32),
                (&tr.ty, 0.0),
                (&tr.tz, 0.0),
                (&tr.rx, 0.0),
                (&tr.ry, 0.0),
                (&tr.rz, 0.0),
                (&tr.rw, 1.0),
                (&scale.sx, 1.0),
                (&scale.sy, 1.0),
                (&scale.sz, 1.0),
            ] {
                for (l, value) in v.iter().enumerate() {
                    assert!(value.is_finite());
                    if b * 8 + l >= pose.joint_count() {
                        assert_eq!(value.to_bits(), neutral.to_bits());
                    }
                    bits.push(value.to_bits());
                }
            }
        }
    }

    fn run(n: usize, simd_mode: SimdMode) -> Vec<u32> {
        let make_pose = |offset: f32, scaled: bool| {
            let transforms: Vec<_> = (0..n)
                .map(|j| {
                    let x = j as f32 * 0.07 + offset;
                    let q = math::quat_safe_norm(
                        Quat::from_xyzw(0.1 - x, 0.25, x * 0.5, 0.7),
                        Quat::IDENTITY,
                    );
                    Transform::new(
                        Vec3::new(x, -2.0 * x, x - 0.1),
                        if j % 2 == 0 { -q } else { q },
                        if scaled {
                            Vec3::new(0.7 + x * 0.2, 1.4, 0.9)
                        } else {
                            Vec3::ONE
                        },
                    )
                })
                .collect();
            LocalPose::from_transforms(&transforms)
        };
        let a = make_pose(0.1, false);
        let b = make_pose(1.3, false);
        let c = make_pose(0.3, true);
        let rest = make_pose(0.75, true);
        let mask: Vec<_> = (0..n).map(|j| [0.75, -0.2, 0.0, 1.0, 0.4][j % 5]).collect();
        let coverage: Vec<_> = (0..n).map(|j| if j % 3 == 1 { 0.0 } else { 1.0 }).collect();
        let layers = [
            layer(&a, 0.15),
            layer(&b, 0.1),
            BlendLayer {
                joint_mask: Some(&mask),
                ..layer(&b, 0.27)
            },
            BlendLayer {
                coverage_mask: Some(&coverage),
                ..layer(&c, 0.8)
            },
            layer(&a, 0.03),
        ];
        let config = BlendModeConfig {
            threshold: 1.0,
            simd_mode,
            clamp_additive_weight: true,
        };
        let mut acc = PoseAccumulator::new(n, true);
        let mut out = LocalPose::identity(n, true);
        let mut bits = Vec::new();
        for count in [2, 3, 4, 5] {
            out.with_mut(|dst| {
                PoseBlender::blend_layers(
                    &layers[..count],
                    rest.as_ref(),
                    &config,
                    &mut acc.as_mut(),
                    dst,
                )
            })
            .unwrap();
            snapshot(&out, &mut bits);
        }
        for w in [1.7, -0.63] {
            out.with_mut(|dst| {
                PoseBlender::apply_additive_local(
                    dst,
                    delta(&c),
                    w,
                    Some(&mask),
                    Some(&coverage),
                    &config,
                )
            })
            .unwrap();
            snapshot(&out, &mut bits);
        }
        bits
    }

    #[test]
    fn bit_exact_across_available_backends() {
        #[cfg(feature = "std")]
        std::println!(
            "Wide4={:?}, Auto={:?}",
            SimdLevel::resolve(SimdMode::Wide4),
            SimdLevel::detect()
        );
        // Pin the scalar stream across hosts in addition to comparing each native lane.
        let mut checksum = 0xcbf2_9ce4_8422_2325u64;
        for n in [0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 64, 65, 128] {
            let reference = run(n, SimdMode::Scalar4);
            for byte in reference.iter().flat_map(|v| v.to_le_bytes()) {
                checksum = (checksum ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
            }
            for mode in [SimdMode::Wide4, SimdMode::Auto] {
                let actual = run(n, mode);
                assert_eq!(reference.len(), actual.len());
                for (i, (a, b)) in reference.iter().zip(actual).enumerate() {
                    assert_eq!(*a, b, "{mode:?} joints={n} word={i}");
                }
            }
        }
        assert_eq!(checksum, 0xa577_97ee_5339_5ccb);
    }

    #[test]
    fn antipodes_threshold_and_exact_rest() {
        let q = Quat::from_xyzw(0.0, 0.6, 0.0, 0.8);
        let a = LocalPose::from_transforms(&[Transform::new(Vec3::X, q, Vec3::ONE); 2]);
        let b = LocalPose::from_transforms(&[Transform::new(Vec3::X, -q, Vec3::ONE); 2]);
        let r = Transform::new(Vec3::new(3.0, -0.0, 0.0), -q, Vec3::splat(3.0));
        let rest = LocalPose::from_transforms(&[r; 2]);
        let mut acc = PoseAccumulator::new(2, false);
        let mut out = LocalPose::identity(2, true);
        let cfg = BlendModeConfig {
            threshold: 1.0,
            ..Default::default()
        };
        let layers = [
            BlendLayer {
                joint_mask: Some(&[1.0, 0.0]),
                ..layer(&a, 0.25)
            },
            BlendLayer {
                coverage_mask: Some(&[1.0, 0.0]),
                ..layer(&b, 0.25)
            },
            layer(&b, -1.0),
        ];
        out.with_mut(|dst| {
            PoseBlender::blend_layers(&layers, rest.as_ref(), &cfg, &mut acc.as_mut(), dst)
        })
        .unwrap();
        assert_eq!(
            out.as_ref().transform(0),
            Transform::new(2.0 * Vec3::X, q, Vec3::splat(2.0))
        );
        let actual = out.as_ref().transform(1);
        assert_eq!(actual, r);
        assert_eq!(actual.translation.y.to_bits(), (-0.0f32).to_bits());
        assert_eq!(actual.rotation.x.to_bits(), (-0.0f32).to_bits());
        acc.reset();
        out.with_mut(|dst| PoseBlender::finalize(&acc.as_mut(), rest.as_ref(), &cfg, dst))
            .unwrap();
        assert_eq!(out, rest);
    }

    #[test]
    fn lazy_backfill_before_and_after_first_mask() {
        let unit = LocalPose::identity(3, false);
        let scaled = LocalPose::from_transforms(
            &[Transform::new(Vec3::ZERO, Quat::IDENTITY, Vec3::splat(3.0)); 3],
        );
        let mut storage = PoseAccumulator::new(3, true);
        for mask_first in [false, true] {
            let mut acc = storage.as_mut();
            PoseBlender::begin(&mut acc);
            let masked = BlendLayer {
                joint_mask: Some(&[-1.0, 0.5, 1.0]),
                coverage_mask: Some(&[-1.0, 1.0, 0.0]),
                ..layer(&unit, 2.0)
            };
            let scaled = layer(&scaled, 1.0);
            let mut layers = [layer(&unit, 0.5), masked, scaled];
            if !mask_first {
                layers.swap(1, 2);
            }
            for l in layers {
                PoseBlender::accumulate_layer(&mut acc, l, SimdMode::Auto).unwrap();
            }
            assert_eq!(acc.num_passes(), 3);
            assert_eq!(acc.global_weight(), 1.5);
            assert_eq!(
                acc.weight_blocks()[0],
                [1.5, 2.5, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0]
            );
            assert_eq!(
                acc.scale_blocks().unwrap()[0].sx,
                [3.5, 4.5, 3.5, 0.0, 0.0, 0.0, 0.0, 0.0]
            );
        }
    }

    #[test]
    fn additive_signed_weights_and_atomic_singularity() {
        let q = Quat::from_xyzw(0.0, 1.0, 0.0, 0.0);
        let t = Transform::new(Vec3::X, q, Vec3::splat(2.0));
        let singular = Transform {
            scale: Vec3::new(1.0, 0.0, 1.0),
            ..t
        };
        let add = LocalPose::from_transforms(&[t, singular, singular]);
        let mut base = LocalPose::identity(3, true);
        let cfg = BlendModeConfig {
            clamp_additive_weight: true,
            ..Default::default()
        };
        let apply = |base: &mut LocalPose, mask: &[f32]| {
            base.with_mut(|dst| {
                PoseBlender::apply_additive_local(dst, delta(&add), 2.0, Some(mask), None, &cfg)
            })
        };
        assert_eq!(
            apply(&mut base, &[0.5, -1.0, -1.0]),
            Err(BlendError::SingularSubtractiveScale { joint: 1 })
        );
        assert_eq!(base, LocalPose::identity(3, true));
        apply(&mut base, &[-1.0, 0.0, 0.0]).unwrap();
        assert_eq!(
            base.as_ref().transform(0),
            Transform::new(-Vec3::X, q.conjugate(), Vec3::splat(0.5))
        );
        apply(&mut base, &[1.0, 0.0, 0.0]).unwrap();
        assert_eq!(base.as_ref().transform(0), Transform::IDENTITY);
    }

    #[test]
    fn mesh_rotations_use_original_parent_chain() {
        let roll = Quat::from_xyzw(0.6, 0.0, 0.0, 0.8);
        let twist = Quat::from_xyzw(0.0, 0.8, 0.0, 0.6);
        let rot = |q| Transform::new(Vec3::ZERO, q, Vec3::ONE);
        let original = LocalPose::from_transforms(&[rot(roll), rot(roll), rot(twist)]);
        let add = LocalPose::from_transforms(&[rot(twist), rot(twist), rot(roll)]);
        let sk = SkeletonView {
            parents: &[NO_PARENT, 0, 1],
            rest_pose: original.as_ref(),
            skeleton_hash: 0,
        };
        let mut base = original.clone();
        let mut scratch = [Quat::IDENTITY; 3];
        let cfg = BlendModeConfig::default();
        let apply = |dst: &mut LocalPoseMut<'_>, scratch: &mut [Quat]| {
            PoseBlender::apply_additive_mesh_space(
                &sk,
                dst,
                delta(&add),
                1.0,
                Some(&[1.0, 0.0, 1.0]),
                None,
                &cfg,
                scratch,
            )
        };
        assert!(apply(&mut base.as_mut(), &mut scratch[..2]).is_err());
        apply(&mut base.as_mut(), &mut scratch).unwrap();
        let mut old = Quat::IDENTITY;
        let mut new = Quat::IDENTITY;
        for (j, dq) in [twist, Quat::IDENTITY, roll].into_iter().enumerate() {
            old = math::quat_mul(old, original.as_ref().rotation(j));
            new = math::quat_mul(new, base.as_ref().rotation(j));
            assert!((math::quat_dot(new, math::quat_mul(dq, old)) - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn additive_validation_preserves_base() {
        let source = LocalPose::from_transforms(&[Transform::new(
            Vec3::X,
            Quat::IDENTITY,
            Vec3::splat(2.0),
        )]);
        let cfg = BlendModeConfig::default();
        let mut base = LocalPose::identity(1, false);
        let sk = SkeletonView {
            parents: &[0],
            rest_pose: source.as_ref(),
            skeleton_hash: 0,
        };
        let mut scratch = [Quat::IDENTITY];
        assert_eq!(
            PoseBlender::apply_additive_mesh_space(
                &sk,
                &mut base.as_mut(),
                delta(&source),
                1.0,
                None,
                None,
                &cfg,
                &mut scratch
            ),
            Err(BlendError::InvalidTopology {
                joint: 0,
                parent: 0
            })
        );
        assert_eq!(
            PoseBlender::apply_additive_local(
                &mut base.as_mut(),
                delta(&source),
                1.0,
                None,
                None,
                &cfg
            ),
            Err(BlendError::MissingScaleStorage)
        );
        assert_eq!(
            PoseBlender::apply_additive_local(
                &mut base.as_mut(),
                delta(&source),
                1.0,
                None,
                Some(&[f32::INFINITY]),
                &cfg
            ),
            Err(BlendError::InvalidWeight)
        );
        PoseBlender::apply_additive_local(
            &mut base.as_mut(),
            delta(&source),
            0.0,
            None,
            None,
            &cfg,
        )
        .unwrap();
        assert_eq!(base, LocalPose::identity(1, false));
    }

    #[test]
    fn invalid_inputs_are_rejected_before_accumulation() {
        let mut storage = PoseAccumulator::new(1, false);
        let mut acc = storage.as_mut();
        let unit = LocalPose::identity(1, false);
        let scaled =
            LocalPose::from_transforms(&[Transform::new(Vec3::ZERO, Quat::IDENTITY, Vec3::ZERO)]);
        let mut push = |l| PoseBlender::accumulate_layer(&mut acc, l, SimdMode::Auto);
        assert_eq!(
            push(layer(&unit, f32::INFINITY)),
            Err(BlendError::InvalidWeight)
        );
        assert_eq!(
            push(BlendLayer {
                joint_mask: Some(&[f32::NAN]),
                ..layer(&unit, 1.0)
            }),
            Err(BlendError::InvalidWeight)
        );
        assert_eq!(
            push(BlendLayer {
                coverage_mask: Some(&[]),
                ..layer(&unit, 1.0)
            }),
            Err(BlendError::MaskLengthMismatch {
                expected: 1,
                actual: 0
            })
        );
        assert_eq!(
            push(layer(&scaled, 1.0)),
            Err(BlendError::MissingScaleStorage)
        );
        assert_eq!(acc.num_passes(), 0);
        let mut out = LocalPose::identity(1, false);
        assert_eq!(
            PoseBlender::finalize(
                &acc,
                scaled.as_ref(),
                &BlendModeConfig::default(),
                &mut out.as_mut()
            ),
            Err(BlendError::MissingScaleStorage)
        );
        let bad = BlendModeConfig {
            threshold: 0.0,
            ..Default::default()
        };
        assert_eq!(
            PoseBlender::finalize(&acc, unit.as_ref(), &bad, &mut out.as_mut()),
            Err(BlendError::InvalidThreshold)
        );
    }

    #[test]
    fn zero_factors_precede_overflow_and_pass_limits_are_checked() {
        let pose = LocalPose::identity(1, false);
        let mut base = LocalPose::identity(1, false);
        let mut storage = PoseAccumulator::new(1, false);
        let mut acc = storage.as_mut();
        let masked = BlendLayer {
            joint_mask: Some(&[2.0]),
            coverage_mask: Some(&[0.0]),
            ..layer(&pose, f32::MAX)
        };
        assert_eq!(masked.signed_weight(0, false).to_bits(), 0);
        PoseBlender::accumulate_layer(&mut acc, masked, SimdMode::Auto).unwrap();
        assert_eq!(acc.weight_blocks()[0][0].to_bits(), 0);
        assert_eq!(acc.tr_blocks()[0], TrBlock8::ZERO);
        let apply = |base: &mut LocalPose, l: BlendLayer<'_>| {
            PoseBlender::apply_additive_local(
                &mut base.as_mut(),
                delta(&pose),
                l.weight,
                l.joint_mask,
                l.coverage_mask,
                &BlendModeConfig::default(),
            )
        };
        apply(&mut base, masked).unwrap();
        assert_eq!(base, pose);
        let overflow = BlendLayer {
            coverage_mask: Some(&[1.0]),
            ..masked
        };
        assert_eq!(apply(&mut base, overflow), Err(BlendError::InvalidWeight));
        assert_eq!(
            PoseBlender::accumulate_layer(&mut acc, overflow, SimdMode::Auto),
            Err(BlendError::InvalidWeight)
        );
        let negative = BlendLayer {
            coverage_mask: Some(&[-1.0]),
            ..masked
        };
        PoseBlender::accumulate_layer(&mut acc, negative, SimdMode::Auto).unwrap();
        assert_eq!(acc.weight_blocks()[0][0].to_bits(), 0);
        acc.meta.num_passes = u32::MAX;
        assert_eq!(
            PoseBlender::accumulate_layer(&mut acc, layer(&pose, 1.0), SimdMode::Auto),
            Err(BlendError::InvalidWeight)
        );
        assert_eq!(acc.num_passes(), u32::MAX);
        assert_eq!(acc.tr_blocks()[0], TrBlock8::ZERO);
    }

    #[test]
    fn uncovered_nan_components_cannot_corrupt_previous_sums() {
        let good = Transform::new(Vec3::X, Quat::IDENTITY, Vec3::splat(2.0));
        let bad = Transform::new(
            Vec3::splat(f32::NAN),
            Quat::from_array([f32::NAN; 4]),
            Vec3::splat(f32::NAN),
        );
        let source = LocalPose::from_transforms(&[good, good]);
        let partial = LocalPose::from_transforms(&[bad, good]);
        for mode in [SimdMode::Scalar4, SimdMode::Auto] {
            let mut storage = PoseAccumulator::new(2, true);
            let mut acc = storage.as_mut();
            PoseBlender::accumulate_layer(&mut acc, layer(&source, 1.0), mode).unwrap();
            PoseBlender::accumulate_layer(
                &mut acc,
                BlendLayer {
                    coverage_mask: Some(&[0.0, 1.0]),
                    ..layer(&partial, 1.0)
                },
                mode,
            )
            .unwrap();
            assert_eq!(acc.tr_blocks()[0].tx[..2], [1.0, 2.0]);
            assert_eq!(acc.tr_blocks()[0].rw[..2], [1.0, 2.0]);
            assert_eq!(acc.scale_blocks().unwrap()[0].sx[..2], [2.0, 4.0]);
            let mut out = LocalPose::identity(2, true);
            PoseBlender::finalize(
                &acc,
                source.as_ref(),
                &BlendModeConfig::default(),
                &mut out.as_mut(),
            )
            .unwrap();
            assert_eq!(out, source);
        }
    }

    #[test]
    fn unit_additive_preserves_scaled_base_at_large_negative_weight() {
        let unit = LocalPose::identity(1, true);
        let mut base = LocalPose::from_transforms(&[Transform::new(
            Vec3::ZERO,
            Quat::IDENTITY,
            Vec3::splat(2.0),
        )]);
        PoseBlender::apply_additive_local(
            &mut base.as_mut(),
            delta(&unit),
            -33_554_432.0,
            None,
            None,
            &BlendModeConfig::default(),
        )
        .unwrap();
        assert_eq!(base.as_ref().scale(0), Vec3::splat(2.0));
    }

    #[test]
    fn root_blend_scales_large_weights_and_ignores_invalid_deltas() {
        let valid = RootMotionDelta {
            translation: Vec3::X * 1e20,
            rotation: Quat::IDENTITY,
        };
        let bad_t = RootMotionDelta {
            translation: Vec3::splat(f32::INFINITY),
            ..valid
        };
        let bad_q = RootMotionDelta {
            rotation: Quat::from_array([f32::NAN; 4]),
            ..valid
        };
        for policy in [
            RootTranslationBlend::Linear,
            RootTranslationBlend::default(),
        ] {
            for w in [1e20, f32::MAX] {
                assert_eq!(
                    blend_root_motion(
                        &[(valid, w), (bad_t, f32::MAX), (bad_q, f32::MAX), (valid, w)],
                        policy
                    ),
                    valid
                );
            }
            assert_eq!(
                blend_root_motion(&[(bad_q, 1.0), (bad_t, 1.0)], policy),
                RootMotionDelta::IDENTITY
            );
        }
    }

    #[test]
    fn root_blend_direction_length_and_cancellation() {
        let motion = |translation| RootMotionDelta {
            translation,
            rotation: Quat::IDENTITY,
        };
        let policy = RootTranslationBlend::DirectionAndLength { cancel_eps: 1e-4 };
        let mut layers = [
            (motion(Vec3::X), 1.0),
            (motion(3.0 * Vec3::Y), 1.0),
            (motion(Vec3::Z), f32::NAN),
        ];
        layers[1].0.rotation = -Quat::IDENTITY;
        assert_eq!(
            blend_root_motion(&layers, RootTranslationBlend::Linear),
            motion(Vec3::new(0.5, 1.5, 0.0))
        );
        let v = 2.0 / math::sqrt_f32(2.0);
        assert_eq!(
            blend_root_motion(&layers, policy),
            motion(Vec3::new(v, v, 0.0))
        );
        layers[1].0.translation = -3.0 * Vec3::X;
        assert_eq!(blend_root_motion(&layers, policy), motion(-Vec3::X));
        assert_eq!(
            blend_root_motion(&layers[2..], policy),
            RootMotionDelta::IDENTITY
        );
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn blend_layers_rejects_overflowing_finite_weights_without_nan() {
        use crate::{LocalPose, PoseAccumulator};
        let rest = LocalPose::from_transforms(&[Transform::IDENTITY]);
        let mut layer_pose =
            LocalPose::from_transforms(&[Transform::new(Vec3::X, Quat::IDENTITY, Vec3::ONE)]);
        let cfg = BlendModeConfig::default();
        let mut acc = PoseAccumulator::new(1, false);
        let mut out = LocalPose::identity(1, false);

        // Global weight overflow: f32::MAX + f32::MAX -> Err(InvalidWeight), never Ok(NaN).
        let err = PoseBlender::blend_layers(
            &[
                BlendLayer {
                    pose: layer_pose.as_ref(),
                    weight: f32::MAX,
                    joint_mask: None,
                    coverage_mask: None,
                },
                BlendLayer {
                    pose: layer_pose.as_ref(),
                    weight: f32::MAX,
                    joint_mask: None,
                    coverage_mask: None,
                },
            ],
            rest.as_ref(),
            &cfg,
            &mut acc.as_mut(),
            &mut out.as_mut(),
        );
        assert_eq!(err, Err(BlendError::InvalidWeight));

        // Per-joint masked weight overflow: 1.0 * f32::MAX + 1.0 * f32::MAX -> Err(InvalidWeight).
        let mask = [1.0_f32];
        let err_masked = PoseBlender::blend_layers(
            &[
                BlendLayer {
                    pose: layer_pose.as_ref(),
                    weight: f32::MAX,
                    joint_mask: Some(&mask),
                    coverage_mask: None,
                },
                BlendLayer {
                    pose: layer_pose.as_ref(),
                    weight: f32::MAX,
                    joint_mask: Some(&mask),
                    coverage_mask: None,
                },
            ],
            rest.as_ref(),
            &cfg,
            &mut acc.as_mut(),
            &mut out.as_mut(),
        );
        assert_eq!(err_masked, Err(BlendError::InvalidWeight));

        // Single-layer translation * weight overflow -> Err(InvalidWeight).
        layer_pose.as_mut().set_translation(0, Vec3::X * 1e20);
        let err_mul = PoseBlender::blend_layers(
            &[BlendLayer {
                pose: layer_pose.as_ref(),
                weight: 1e20,
                joint_mask: None,
                coverage_mask: None,
            }],
            rest.as_ref(),
            &cfg,
            &mut acc.as_mut(),
            &mut out.as_mut(),
        );
        assert_eq!(err_mul, Err(BlendError::InvalidWeight));
    }
}
