//! Canonical cross-ISA bit-exact deterministic arithmetic & `verim` SIMD kernels.
//!
//! Every hot-path operation uses zero transcendentals, zero FMA, exact IEEE-754 `div`/`sqrt`
//! (routed through `verim`), fixed dot-product reduction trees `((xx + yy) + (zz + ww))`,
//! and canonical `dot < 0.0` hemisphere alignment.
//!
//! # Worker setup
//!
//! ```
//! use prepose::{DeterministicFpGuard, SimdLevel, SimdMode};
//!
//! let _guard = DeterministicFpGuard::enter();
//! assert_eq!(SimdLevel::resolve(SimdMode::Scalar4), SimdLevel::Scalar4);
//! let _active = SimdLevel::resolve(SimdMode::Auto);
//! ```

use glam::{Affine3A, Mat3A, Mat4, Quat, Vec3, Vec3A};
pub use verim::fp_guard::DeterministicFpGuard;
use verim::simd::Simd;
pub use verim::simd::{SimdLevel, SimdMode};

use crate::format::{DroppedAxis, INV_255_LUT, INV_65535, INV_MAX_TABLE, SUBNORMAL_CUTOFF};
use crate::types::DualQuat;

/// Exact IEEE-754 `f32` square root routed through `verim` (bit-identical across all 5 backends).
#[inline(always)]
pub fn sqrt_f32(x: f32) -> f32 {
    verim::math::sqrt_f32(x)
}

/// Exact IEEE-754 `f64` square root routed through `verim` (`#![no_std]` safe).
#[inline(always)]
pub fn sqrt_f64(x: f64) -> f64 {
    verim::math::sqrt_f64(x)
}

/// Canonicalize `-0.0` to `+0.0` (`x + 0.0`).
#[inline(always)]
pub fn canonicalize_zero_f32(x: f32) -> f32 {
    x + 0.0
}

/// Returns `true` if `x` is finite and either exact zero or at least [`SUBNORMAL_CUTOFF`] (`2^-120`),
/// preventing subnormal/denormal CPU-burn DoS and cross-ISA NaN payload divergence on untrusted clips.
#[inline(always)]
pub fn is_safe_finite_f32(x: f32) -> bool {
    x.is_finite() && (x == 0.0 || x.abs() >= SUBNORMAL_CUTOFF)
}

/// Canonicalize any subnormal or `-0.0` value (`|x| < 2^-120`) to `+0.0`.
#[inline(always)]
pub fn sanitize_zero_subnormal(x: f32) -> f32 {
    if x.abs() < SUBNORMAL_CUTOFF { 0.0 } else { x }
}

/// Non-fused canonical linear interpolation `(1.0 - alpha) * a + alpha * b`.
/// Guarantees exact endpoints (`alpha == 0.0 => a`, `alpha == 1.0 => b`) and avoids `b - a` overflow.
#[inline(always)]
pub fn lerp_f32(a: f32, b: f32, alpha: f32) -> f32 {
    if a == b {
        return a;
    }
    let one_minus = 1.0 - alpha;
    (one_minus * a) + (alpha * b)
}

/// Component-wise canonical [`Vec3`] linear interpolation.
#[inline(always)]
pub fn vec3_lerp(a: Vec3, b: Vec3, alpha: f32) -> Vec3 {
    Vec3::new(
        lerp_f32(a.x, b.x, alpha),
        lerp_f32(a.y, b.y, alpha),
        lerp_f32(a.z, b.z, alpha),
    )
}

/// Fixed left-associative 3D dot product `((a.x*b.x) + (a.y*b.y)) + (a.z*b.z)`.
#[inline(always)]
pub fn vec3_dot(a: Vec3, b: Vec3) -> f32 {
    ((a.x * b.x) + (a.y * b.y)) + (a.z * b.z)
}

/// Squared Euclidean length of `v`.
#[inline(always)]
pub fn vec3_length_sq(v: Vec3) -> f32 {
    vec3_dot(v, v)
}

/// Euclidean length without overflow or underflow in the sum of squares.
#[inline]
pub fn vec3_length(v: Vec3) -> f32 {
    let scale = v.abs().max_element();
    if scale == 0.0 || !scale.is_finite() {
        return scale;
    }
    scale * sqrt_f32(vec3_length_sq(v / scale))
}

/// Strictly non-fused 3D cross product.
#[inline(always)]
pub fn vec3_cross(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(
        (a.y * b.z) - (a.z * b.y),
        (a.z * b.x) - (a.x * b.z),
        (a.x * b.y) - (a.y * b.x),
    )
}

/// Checked deterministic [`Vec3`] normalization returning `None` for zero or non-finite inputs.
#[inline]
pub fn vec3_normalize_checked(v: Vec3) -> Option<Vec3> {
    if !v.is_finite() {
        return None;
    }
    let len_sq = vec3_length_sq(v);
    if !len_sq.is_finite() || len_sq <= 1.0e-12 {
        let max_abs = v.x.abs().max(v.y.abs()).max(v.z.abs());
        if max_abs == 0.0 || !max_abs.is_finite() {
            return None;
        }
        let s = Vec3::new(v.x / max_abs, v.y / max_abs, v.z / max_abs);
        let s_len = sqrt_f32(vec3_length_sq(s));
        if s_len == 0.0 || !s_len.is_finite() {
            return None;
        }
        return Some(Vec3::new(s.x / s_len, s.y / s_len, s.z / s_len));
    }
    let len = sqrt_f32(len_sq);
    Some(Vec3::new(v.x / len, v.y / len, v.z / len))
}

/// Deterministic [`Vec3`] normalization with explicit fallback.
#[inline]
pub fn vec3_normalize_or(v: Vec3, fallback: Vec3) -> Vec3 {
    vec3_normalize_checked(v).unwrap_or(fallback)
}

/// Fixed balanced-tree 4D quaternion dot product `((x0*x1) + (y0*y1)) + ((z0*z1) + (w0*w1))`,
/// with canonicalized zero (`+0.0`).
#[inline(always)]
pub fn quat_dot(a: Quat, b: Quat) -> f32 {
    let xy = (a.x * b.x) + (a.y * b.y);
    let zw = (a.z * b.z) + (a.w * b.w);
    canonicalize_zero_f32(xy + zw)
}

/// Strictly non-fused Hamilton quaternion product `a * b`.
#[inline(always)]
pub fn quat_mul(a: Quat, b: Quat) -> Quat {
    let x = (((a.w * b.x) + (a.x * b.w)) + (a.y * b.z)) - (a.z * b.y);
    let y = (((a.w * b.y) - (a.x * b.z)) + (a.y * b.w)) + (a.z * b.x);
    let z = (((a.w * b.z) + (a.x * b.y)) - (a.y * b.x)) + (a.z * b.w);
    let w = (((a.w * b.w) - (a.x * b.x)) - (a.y * b.y)) - (a.z * b.z);
    Quat::from_xyzw(x, y, z, w)
}

// Root motion keeps its quaternion arithmetic in binary64 across loop powers.
pub(crate) fn lerp_f64(x: f64, y: f64, alpha: f64) -> f64 {
    if x == y {
        x
    } else {
        (1.0 - alpha) * x + alpha * y
    }
}

pub(crate) fn quat_nlerp64(x: [f64; 4], y: [f64; 4], alpha: f64) -> [f64; 4] {
    let sign = if quat_dot64(x, y) < 0.0 { -1.0 } else { 1.0 };
    quat_unit64(core::array::from_fn(|i| lerp_f64(x[i], sign * y[i], alpha)))
}

fn quat_dot64(a: [f64; 4], b: [f64; 4]) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + (a[2] * b[2] + a[3] * b[3])
}

pub(crate) fn quat_unit64(q: [f64; 4]) -> [f64; 4] {
    // Validated f32 inputs and products of unit quaternions fit comfortably in f64.
    let len = sqrt_f64(quat_dot64(q, q));
    q.map(|v| v / len)
}

pub(crate) fn quat_mul64([x, y, z, w]: [f64; 4], [a, b, c, d]: [f64; 4]) -> [f64; 4] {
    [
        ((w * a + x * d) + y * c) - z * b,
        ((w * b - x * c) + y * d) + z * a,
        ((w * c + x * b) - y * a) + z * d,
        ((w * d - x * a) - y * b) - z * c,
    ]
}

/// Strictly non-fused rotation of `v` by unit quaternion `q` (`q * (0, v) * q^-1`).
#[inline(always)]
pub fn quat_mul_vec3(q: Quat, v: Vec3) -> Vec3 {
    let u = Vec3::new(q.x, q.y, q.z);
    let t = vec3_cross(u, v) * 2.0;
    let c = vec3_cross(u, t);
    Vec3::new(
        (v.x + (q.w * t.x)) + c.x,
        (v.y + (q.w * t.y)) + c.y,
        (v.z + (q.w * t.z)) + c.z,
    )
}

/// Deterministic safe quaternion normalization with max-component rescaling and fallback.
#[inline]
pub fn quat_safe_norm(q: Quat, fallback: Quat) -> Quat {
    if !q.is_finite() {
        return fallback;
    }
    let len_sq = quat_dot(q, q);
    if !len_sq.is_finite() || len_sq <= 1.0e-12 {
        let max_abs = q.x.abs().max(q.y.abs()).max(q.z.abs()).max(q.w.abs());
        if max_abs == 0.0 || !max_abs.is_finite() {
            return fallback;
        }
        let s = Quat::from_xyzw(q.x / max_abs, q.y / max_abs, q.z / max_abs, q.w / max_abs);
        let s_len_sq = quat_dot(s, s);
        let s_len = sqrt_f32(s_len_sq);
        if s_len == 0.0 || !s_len.is_finite() {
            return fallback;
        }
        return Quat::from_xyzw(
            canonicalize_zero_f32(s.x / s_len),
            canonicalize_zero_f32(s.y / s_len),
            canonicalize_zero_f32(s.z / s_len),
            canonicalize_zero_f32(s.w / s_len),
        );
    }
    let len = sqrt_f32(len_sq);
    Quat::from_xyzw(
        canonicalize_zero_f32(q.x / len),
        canonicalize_zero_f32(q.y / len),
        canonicalize_zero_f32(q.z / len),
        canonicalize_zero_f32(q.w / len),
    )
}

/// Shortest-arc canonical normalized linear interpolation (NLERP).
/// Flips `b` iff `quat_dot(a, b) < 0.0` (canonical `+0.0` never flips).
#[inline]
pub fn quat_nlerp(a: Quat, b: Quat, alpha: f32) -> Quat {
    let b_aligned = if quat_dot(a, b) < 0.0 {
        Quat::from_xyzw(-b.x, -b.y, -b.z, -b.w)
    } else {
        b
    };
    let one_minus = 1.0 - alpha;
    let h = Quat::from_xyzw(
        (one_minus * a.x) + (alpha * b_aligned.x),
        (one_minus * a.y) + (alpha * b_aligned.y),
        (one_minus * a.z) + (alpha * b_aligned.z),
        (one_minus * a.w) + (alpha * b_aligned.w),
    );
    quat_safe_norm(h, a)
}

/// Evaluate shortest-arc NLERP AND exact analytic parent-frame spatial angular velocity `omega`
/// (rad/s, `q_dot = 0.5 * (0, omega) * q`) over interval `dt_sec > 0.0` without transcendentals.
///
/// Formula: `h = (1 - alpha) * a + alpha * b_aligned`, `dq = b_aligned - a`,
/// `omega = 2 * vec(dq * conj(h)) / (dt_sec * dot4(h, h))`.
#[inline]
pub fn quat_nlerp_with_angular_velocity(a: Quat, b: Quat, alpha: f32, dt_sec: f32) -> (Quat, Vec3) {
    let b_aligned = if quat_dot(a, b) < 0.0 {
        Quat::from_xyzw(-b.x, -b.y, -b.z, -b.w)
    } else {
        b
    };
    let one_minus = 1.0 - alpha;
    let h = Quat::from_xyzw(
        (one_minus * a.x) + (alpha * b_aligned.x),
        (one_minus * a.y) + (alpha * b_aligned.y),
        (one_minus * a.z) + (alpha * b_aligned.z),
        (one_minus * a.w) + (alpha * b_aligned.w),
    );
    let q = quat_safe_norm(h, a);
    if !dt_sec.is_finite() || dt_sec <= 0.0 {
        return (q, Vec3::ZERO);
    }
    let h_sq = quat_dot(h, h);
    if h_sq <= 1.0e-12 || !h_sq.is_finite() {
        return (q, Vec3::ZERO);
    }
    let dq = Quat::from_xyzw(
        b_aligned.x - a.x,
        b_aligned.y - a.y,
        b_aligned.z - a.z,
        b_aligned.w - a.w,
    );
    let h_conj = Quat::from_xyzw(-h.x, -h.y, -h.z, h.w);
    let prod = quat_mul(dq, h_conj);
    let denom = f64::from(dt_sec) * f64::from(h_sq);
    let angular = |v| canonicalize_zero_f32(((2.0 * f64::from(v)) / denom) as f32);
    let omega = Vec3::new(angular(prod.x), angular(prod.y), angular(prod.z));
    (q, omega)
}

/// Sign-normalize quaternion `q` so that `q[axis] >= +0.0`, then return the 3 kept components
/// in canonical XYZW order. Mandatory before computing any Drop-Largest range or quantized sample.
#[inline]
pub fn quat_drop_canonical(q: Quat, axis: DroppedAxis) -> [f32; 3] {
    let mut arr = [q.x, q.y, q.z, q.w];
    let dropped_idx = axis.xyzw_index();
    if arr[dropped_idx] < 0.0 {
        arr[0] = -arr[0];
        arr[1] = -arr[1];
        arr[2] = -arr[2];
        arr[3] = -arr[3];
    }
    let kept = axis.kept_xyzw_indices();
    [
        canonicalize_zero_f32(arr[kept[0]]),
        canonicalize_zero_f32(arr[kept[1]]),
        canonicalize_zero_f32(arr[kept[2]]),
    ]
}

/// Reconstruct a unit quaternion from 3 kept components `(a, b, c)` and [`DroppedAxis`].
/// A positive residual completes the quaternion directly, up to rounding. For a
/// nonpositive or unordered residual, normalize with a zero dropped component
/// and fall back to identity for non-finite inputs.
#[inline(always)]
pub fn quat_reconstruct_dropped([a, b, c]: [f32; 3], axis: DroppedAxis) -> Quat {
    let r = ((1.0 - (a * a)) - (b * b)) - (c * c);
    let scatter = |a, b, c, d| match axis {
        DroppedAxis::W => Quat::from_xyzw(a, b, c, d),
        DroppedAxis::X => Quat::from_xyzw(d, a, b, c),
        DroppedAxis::Y => Quat::from_xyzw(a, d, b, c),
        DroppedAxis::Z => Quat::from_xyzw(a, b, d, c),
    };
    if r > 0.0 {
        let [x, y, z] = [a, b, c].map(canonicalize_zero_f32);
        scatter(x, y, z, sqrt_f32(r))
    } else {
        quat_safe_norm(scatter(a, b, c, 0.0), Quat::IDENTITY)
    }
}

/// Dequantize an `n`-bit unsigned integer (`1..=23`) to `[0.0, 1.0]` via [`INV_MAX_TABLE`].
#[inline(always)]
pub fn dequantize_unorm(u: u32, width: u8) -> f32 {
    (u as f32) * INV_MAX_TABLE[width as usize]
}

/// Dequantize a `u16` segment constant to `[0.0, 1.0]` via [`INV_65535`].
#[inline(always)]
pub fn dequantize_unorm16(u: u16) -> f32 {
    (u as f32) * INV_65535
}

/// Stage-1 multi-segment remap with normative `[0.0, 1.0]` clamp (eliminates the 126 `u8` pairs
/// where `min_u8 * INV_255 + extent_u8 * INV_255` rounds to `1.000000119`).
#[inline(always)]
pub fn remap_segment_u8(norm_sample: f32, seg_min_u8: u8, seg_extent_u8: u8) -> f32 {
    let m = INV_255_LUT[seg_min_u8 as usize];
    let e = INV_255_LUT[seg_extent_u8 as usize];
    let v = (norm_sample * e) + m;
    verim::math::clamp_f32(v, 0.0, 1.0)
}

/// Stage-2 clip-range remap: strictly non-fused `(val * clip_extent) + clip_min`.
#[inline(always)]
pub fn remap_clip_f32(val: f32, clip_min: f32, clip_extent: f32) -> f32 {
    (val * clip_extent) + clip_min
}

/// Deterministic, non-fused construction of [`Affine3A`] from local TRS (`T * R * S`).
#[inline]
pub fn affine_from_trs(translation: Vec3, rotation: Quat, scale: Vec3) -> Affine3A {
    let x = rotation.x;
    let y = rotation.y;
    let z = rotation.z;
    let w = rotation.w;

    let x2 = x + x;
    let y2 = y + y;
    let z2 = z + z;

    let xx = x * x2;
    let xy = x * y2;
    let xz = x * z2;
    let yy = y * y2;
    let yz = y * z2;
    let zz = z * z2;
    let wx = w * x2;
    let wy = w * y2;
    let wz = w * z2;

    let c0 = Vec3A::new(
        (1.0 - (yy + zz)) * scale.x,
        (xy + wz) * scale.x,
        (xz - wy) * scale.x,
    );
    let c1 = Vec3A::new(
        (xy - wz) * scale.y,
        (1.0 - (xx + zz)) * scale.y,
        (yz + wx) * scale.y,
    );
    let c2 = Vec3A::new(
        (xz + wy) * scale.z,
        (yz - wx) * scale.z,
        (1.0 - (xx + yy)) * scale.z,
    );
    Affine3A {
        matrix3: Mat3A::from_cols(c0, c1, c2),
        translation: Vec3A::from(translation),
    }
}

/// Deterministic, non-fused composition of two [`Affine3A`] matrices (`parent * child`).
/// Preserves full 3×3 linear part including non-uniform scale and shear.
#[inline]
pub fn affine_mul(parent: Affine3A, child: Affine3A) -> Affine3A {
    let px = parent.matrix3.x_axis;
    let py = parent.matrix3.y_axis;
    let pz = parent.matrix3.z_axis;
    let pt = parent.translation;

    let mul_vec = |v: Vec3A| -> Vec3A {
        Vec3A::new(
            ((px.x * v.x) + (py.x * v.y)) + (pz.x * v.z),
            ((px.y * v.x) + (py.y * v.y)) + (pz.y * v.z),
            ((px.z * v.x) + (py.z * v.y)) + (pz.z * v.z),
        )
    };

    let cx = mul_vec(child.matrix3.x_axis);
    let cy = mul_vec(child.matrix3.y_axis);
    let cz = mul_vec(child.matrix3.z_axis);
    let ct_lin = mul_vec(child.translation);
    let ct = Vec3A::new(pt.x + ct_lin.x, pt.y + ct_lin.y, pt.z + ct_lin.z);

    Affine3A {
        matrix3: Mat3A::from_cols(cx, cy, cz),
        translation: ct,
    }
}

/// Convert [`Affine3A`] to a 4×4 column-major [`Mat4`].
#[inline(always)]
pub fn affine_to_mat4(a: Affine3A) -> Mat4 {
    Mat4::from(a)
}

/// Construct a unit dual quaternion from a rigid transform `(translation, unit rotation)`.
///
/// `real = q`, `dual = 0.5 * (t_x, t_y, t_z, 0) * q`.
#[inline]
pub fn dual_quat_from_tr(translation: Vec3, rotation: Quat) -> DualQuat {
    let r = quat_safe_norm(rotation, Quat::IDENTITY);
    let tq = Quat::from_xyzw(
        0.5 * translation.x,
        0.5 * translation.y,
        0.5 * translation.z,
        0.0,
    );
    DualQuat {
        real: r,
        dual: quat_mul(tq, r),
    }
}

// ============================================================================
// Wide-SIMD helpers layered cleanly on `verim::simd::Simd` (zero `verim` edits!)
// ============================================================================

/// Wide-SIMD per-lane finiteness mask (true iff lane is neither NaN nor ±Inf).
#[inline(always)]
pub fn simd_is_finite<S: Simd>(s: S, a: S::F32s) -> S::Mask {
    let exp_mask = s.splat_u32(0x7F80_0000);
    let bits = s.f32_to_bits(a);
    s.mask_not(s.cmp_eq_u32(s.bit_and_u32(bits, exp_mask), exp_mask))
}

/// Wide-SIMD mask with lanes `0..count.min(S::LANES)` active and remaining tail lanes inactive.
#[inline(always)]
pub fn simd_active_lanes_mask<S: Simd>(s: S, count: usize) -> S::Mask {
    const RAMP: [f32; 8] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    let lanes = s.load_f32s(&RAMP[..S::LANES]);
    s.cmp_lt(lanes, s.splat_f32(count.min(S::LANES) as f32))
}

/// Wide-SIMD non-fused linear interpolation `(1 - alpha) * a + alpha * b`.
#[inline(always)]
pub fn simd_lerp<S: Simd>(s: S, a: S::F32s, b: S::F32s, alpha: S::F32s) -> S::F32s {
    let one_minus = s.sub(s.splat_f32(1.0), alpha);
    s.select(
        s.cmp_eq(a, b),
        a,
        s.add(s.mul(one_minus, a), s.mul(alpha, b)),
    )
}

/// Wide-SIMD balanced-tree 4D quaternion dot product `((x0*x1)+(y0*y1)) + ((z0*z1)+(w0*w1))`
/// with canonicalized zero (`+0.0`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn simd_quat_dot<S: Simd>(
    s: S,
    ax: S::F32s,
    ay: S::F32s,
    az: S::F32s,
    aw: S::F32s,
    bx: S::F32s,
    by: S::F32s,
    bz: S::F32s,
    bw: S::F32s,
) -> S::F32s {
    let xy = s.add(s.mul(ax, bx), s.mul(ay, by));
    let zw = s.add(s.mul(az, bz), s.mul(aw, bw));
    s.canonicalize_zero(s.add(xy, zw))
}

/// Wide-SIMD strictly non-fused Hamilton quaternion product `(a * b)`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn simd_quat_mul<S: Simd>(
    s: S,
    ax: S::F32s,
    ay: S::F32s,
    az: S::F32s,
    aw: S::F32s,
    bx: S::F32s,
    by: S::F32s,
    bz: S::F32s,
    bw: S::F32s,
) -> (S::F32s, S::F32s, S::F32s, S::F32s) {
    let x = s.sub(
        s.add(s.add(s.mul(aw, bx), s.mul(ax, bw)), s.mul(ay, bz)),
        s.mul(az, by),
    );
    let y = s.add(
        s.add(s.sub(s.mul(aw, by), s.mul(ax, bz)), s.mul(ay, bw)),
        s.mul(az, bx),
    );
    let z = s.add(
        s.sub(s.add(s.mul(aw, bz), s.mul(ax, by)), s.mul(ay, bx)),
        s.mul(az, bw),
    );
    let w = s.sub(
        s.sub(s.sub(s.mul(aw, bw), s.mul(ax, bx)), s.mul(ay, by)),
        s.mul(az, bz),
    );
    (x, y, z, w)
}

/// Wide-SIMD deterministic safe quaternion normalization with max-component rescaling and fallback.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn simd_quat_safe_norm<S: Simd>(
    s: S,
    qx: S::F32s,
    qy: S::F32s,
    qz: S::F32s,
    qw: S::F32s,
    fx: S::F32s,
    fy: S::F32s,
    fz: S::F32s,
    fw: S::F32s,
) -> (S::F32s, S::F32s, S::F32s, S::F32s) {
    let all_finite = s.mask_and(
        s.mask_and(simd_is_finite(s, qx), simd_is_finite(s, qy)),
        s.mask_and(simd_is_finite(s, qz), simd_is_finite(s, qw)),
    );
    let len_sq = simd_quat_dot(s, qx, qy, qz, qw, qx, qy, qz, qw);
    let eps = s.splat_f32(1.0e-12);
    let fast_ok = s.mask_and(
        all_finite,
        s.mask_and(simd_is_finite(s, len_sq), s.cmp_gt(len_sq, eps)),
    );

    if s.bitmask(fast_ok) == ((1_u32 << S::LANES) - 1) {
        let len = s.sqrt(len_sq);
        return (
            s.canonicalize_zero(s.div(qx, len)),
            s.canonicalize_zero(s.div(qy, len)),
            s.canonicalize_zero(s.div(qz, len)),
            s.canonicalize_zero(s.div(qw, len)),
        );
    }

    // Slow path for tiny/huge/degenerate lanes: max-component rescaling.
    let zero = s.splat_f32(0.0);
    let one = s.splat_f32(1.0);
    let max_abs = s.max(s.max(s.abs(qx), s.abs(qy)), s.max(s.abs(qz), s.abs(qw)));
    let rescale_ok = s.mask_and(all_finite, s.cmp_gt(max_abs, zero));
    let safe_scale = s.select(rescale_ok, max_abs, one);
    let sx = s.div(qx, safe_scale);
    let sy = s.div(qy, safe_scale);
    let sz = s.div(qz, safe_scale);
    let sw = s.div(qw, safe_scale);

    let r_len_sq = simd_quat_dot(s, sx, sy, sz, sw, sx, sy, sz, sw);
    let r_ok = s.mask_and(rescale_ok, s.cmp_gt(r_len_sq, zero));
    let safe_r_len_sq = s.select(r_ok, r_len_sq, one);
    let r_len = s.sqrt(safe_r_len_sq);

    let rx = s.canonicalize_zero(s.div(sx, r_len));
    let ry = s.canonicalize_zero(s.div(sy, r_len));
    let rz = s.canonicalize_zero(s.div(sz, r_len));
    let rw = s.canonicalize_zero(s.div(sw, r_len));

    let safe_fast_len_sq = s.select(fast_ok, len_sq, one);
    let f_len = s.sqrt(safe_fast_len_sq);
    let nx = s.select(
        fast_ok,
        s.canonicalize_zero(s.div(qx, f_len)),
        s.select(r_ok, rx, fx),
    );
    let ny = s.select(
        fast_ok,
        s.canonicalize_zero(s.div(qy, f_len)),
        s.select(r_ok, ry, fy),
    );
    let nz = s.select(
        fast_ok,
        s.canonicalize_zero(s.div(qz, f_len)),
        s.select(r_ok, rz, fz),
    );
    let nw = s.select(
        fast_ok,
        s.canonicalize_zero(s.div(qw, f_len)),
        s.select(r_ok, rw, fw),
    );
    (nx, ny, nz, nw)
}

// Decode keeps one quaternion per lane, in physical XYZW order.
pub(crate) type WideQuat<S> = [<S as Simd>::F32s; 4];

#[inline(always)]
pub(crate) fn simd_reconstruct<S: Simd>(
    s: S,
    [a, b, c]: [S::F32s; 3],
    axes: S::U32s,
) -> WideQuat<S> {
    let zero = s.splat_f32(0.0);
    let one = s.splat_f32(1.0);
    let r = s.sub(s.sub(s.sub(one, s.mul(a, a)), s.mul(b, b)), s.mul(c, c));
    let ok = s.cmp_gt(r, zero);
    let [a, b, c] = [a, b, c].map(|v| s.canonicalize_zero(v));
    let scatter = |d| {
        let is = |i| s.cmp_eq_u32(axes, s.splat_u32(i));
        let x = s.select(is(1), d, a);
        let y = s.select(is(1), a, s.select(is(2), d, b));
        let z = s.select(is(0), c, s.select(is(3), d, b));
        let w = s.select(is(0), d, c);
        [x, y, z, w]
    };
    if s.bitmask(ok) == (1_u32 << S::LANES) - 1 {
        return scatter(s.sqrt(r));
    }
    // Good lanes retain their exact bits even beside an out-of-sphere sample.
    let raw = scatter(s.sqrt(s.select(ok, r, zero)));
    let [x, y, z, w] = raw;
    let (x, y, z, w) = simd_quat_safe_norm(s, x, y, z, w, zero, zero, zero, one);
    let normalized = [x, y, z, w];
    core::array::from_fn(|i| s.select(ok, raw[i], normalized[i]))
}

#[inline(always)]
pub(crate) fn simd_decode_nlerp<S: Simd, const VELOCITY: bool>(
    s: S,
    a: WideQuat<S>,
    b: WideQuat<S>,
    alpha: f32,
    dt: f32,
    omega: &mut [Vec3; 8],
) -> WideQuat<S> {
    let [x, y, z, w] = a;
    let dot = simd_quat_dot(s, x, y, z, w, b[0], b[1], b[2], b[3]);
    let flip = s.cmp_lt(dot, s.splat_f32(0.0));
    let b = b.map(|v| s.neg_if(flip, v));
    // Quaternion interpolation always evaluates both products, even for equal endpoints.
    let h: WideQuat<S> = core::array::from_fn(|i| {
        s.add(
            s.mul(s.splat_f32(1.0 - alpha), a[i]),
            s.mul(s.splat_f32(alpha), b[i]),
        )
    });
    let [hx, hy, hz, hw] = h;
    // Reconstruction gives unit endpoints up to rounding. Hemisphere
    // alignment bounds the squared length of their convex combination below
    // by 1/2 (up to rounding), so the rescale and fallback cases cannot occur.
    let sq = simd_quat_dot(s, hx, hy, hz, hw, hx, hy, hz, hw);
    let len = s.sqrt(sq);
    if VELOCITY {
        let (px, py, pz, _) = simd_quat_mul(
            s,
            s.sub(b[0], x),
            s.sub(b[1], y),
            s.sub(b[2], z),
            s.sub(b[3], w),
            s.neg(hx),
            s.neg(hy),
            s.neg(hz),
            hw,
        );
        let [px, py, pz, sq] = [px, py, pz, sq].map(|v| {
            let mut lanes = [0.0; 8];
            s.store_f32s(v, &mut lanes);
            lanes
        });
        for i in 0..S::LANES {
            let denom = f64::from(dt) * f64::from(sq[i]);
            let angular = |v| canonicalize_zero_f32(((2.0 * f64::from(v)) / denom) as f32);
            omega[i] = Vec3::new(angular(px[i]), angular(py[i]), angular(pz[i]));
        }
    }
    h.map(|v| s.canonicalize_zero(s.div(v, len)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use verim::simd::Scalar4Token;

    #[test]
    fn dropped_residual_preserves_kept_bits_only_inside_the_sphere() {
        // This input would change by one ULP under a second normalization.
        let q = quat_reconstruct_dropped([-0.0, 0.2, 0.3], DroppedAxis::W);
        assert_eq!(q.x.to_bits(), 0);
        assert_eq!([q.y, q.z], [0.2, 0.3]);
        assert_eq!(q.w, sqrt_f32((1.0 - 0.2 * 0.2) - 0.3 * 0.3));
        assert_ne!(q, quat_safe_norm(q, Quat::IDENTITY));
        for kept in [[1.0, -0.0, 0.0], [1.0, 0.25, 0.0], [f32::NAN, 0.0, 0.0]] {
            let raw = Quat::from_xyzw(kept[0], kept[1], kept[2], 0.0);
            let expected = quat_safe_norm(raw, Quat::IDENTITY);
            let actual = quat_reconstruct_dropped(kept, DroppedAxis::W);
            assert_eq!(
                actual.to_array().map(f32::to_bits),
                expected.to_array().map(f32::to_bits)
            );
        }
    }

    #[test]
    fn constant_lerp_and_dropped_negative_zero() {
        let s = Scalar4Token;
        let a = [1000.0, -0.0, 1.0, -5.0];
        let b = [1000.0, 0.0, 1.0, 9.0];
        let alpha = [0.058, 0.5, 33_554_432.0, 0.25];
        let mut values = [0.0; 4];
        s.store_f32s(
            simd_lerp(s, s.load_f32s(&a), s.load_f32s(&b), s.load_f32s(&alpha)),
            &mut values,
        );
        for i in 0..4 {
            assert_eq!(
                values[i].to_bits(),
                lerp_f32(a[i], b[i], alpha[i]).to_bits()
            );
        }
        assert_eq!(
            values.map(f32::to_bits),
            [1000.0f32, -0.0, 1.0, -1.5].map(f32::to_bits)
        );
        for w in [-0.0, 0.0] {
            assert_eq!(
                quat_drop_canonical(Quat::from_xyzw(1.0, 0.0, 0.0, w), DroppedAxis::W),
                [1.0, 0.0, 0.0]
            );
        }
    }

    #[test]
    fn tiny_positive_interval_keeps_angular_velocity() {
        let omega = |dt| {
            quat_nlerp_with_angular_velocity(
                Quat::IDENTITY,
                Quat::from_xyzw(0.0, 0.0, 1.0, 0.0),
                0.5,
                dt,
            )
            .1
        };
        assert_eq!(omega(1e-15), Vec3::Z * 4e15);
        assert_eq!(omega(0.0), Vec3::ZERO);
        assert_eq!(omega(f32::NAN), Vec3::ZERO);
    }

    #[test]
    fn large_lengths_and_dual_components_stay_representable() {
        for value in [1e-30, 1e20, f32::MAX] {
            assert_eq!(vec3_length(Vec3::X * value), value);
        }
        assert_eq!(vec3_length(Vec3::ZERO), 0.0);
        let dq = dual_quat_from_tr(Vec3::splat(f32::MAX), Quat::from_xyzw(0.5, 0.5, 0.5, 0.5));
        assert!(dq.dual.is_finite());
        assert_eq!(dq.dual.w, -0.75 * f32::MAX);
    }
}
