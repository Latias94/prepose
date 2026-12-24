//! Root motion sampling and signed multi-cycle SE(3) displacement.

use crate::error::SampleError;
use crate::math;
use crate::time::normalize_time;
use crate::types::{RootMotionDelta, RootTime, SampleTime};
use crate::wire::ClipView;
use glam::{Quat, Vec3};

// Reject unrepresentable displacements before a later rotation can multiply
// an infinite component by zero. Unit quaternions are renormalized on composition.
fn rigid(translation: Vec3, rotation: Quat) -> Result<RootMotionDelta, SampleError> {
    if !translation.is_finite() {
        return Err(SampleError::InvalidTime);
    }
    Ok(RootMotionDelta {
        translation,
        rotation: math::quat_safe_norm(rotation, Quat::IDENTITY),
    })
}
fn compose(a: RootMotionDelta, b: RootMotionDelta) -> Result<RootMotionDelta, SampleError> {
    rigid(
        a.translation + math::quat_mul_vec3(a.rotation, b.translation),
        math::quat_mul(a.rotation, b.rotation),
    )
}
fn inverse(x: RootMotionDelta) -> Result<RootMotionDelta, SampleError> {
    let q = x.rotation.conjugate();
    rigid(math::quat_mul_vec3(q, -x.translation), q)
}
fn power(mut x: RootMotionDelta, n: i64) -> Result<RootMotionDelta, SampleError> {
    if n < 0 {
        x = inverse(x)?;
    }
    let mut steps = n.unsigned_abs();
    let mut acc = RootMotionDelta::IDENTITY;
    while steps != 0 {
        if steps & 1 != 0 {
            acc = compose(acc, x)?;
        }
        steps >>= 1;
        if steps != 0 {
            x = compose(x, x)?;
        }
    }
    Ok(acc)
}

impl ClipView<'_> {
    fn root_at(&self, p: usize) -> RootMotionDelta {
        let q = Quat::from_xyzw(
            self.float(p + 3),
            self.float(p + 4),
            self.float(p + 5),
            self.float(p + 6),
        );
        RootMotionDelta {
            translation: Vec3::new(self.float(p), self.float(p + 1), self.float(p + 2)),
            rotation: math::quat_safe_norm(q, Quat::IDENTITY),
        }
    }
    fn root_pose(&self, time: SampleTime) -> Result<RootMotionDelta, SampleError> {
        if !self.header.has_root_motion() {
            return Err(SampleError::NoRootMotion);
        }
        let base = self.sections[5].offset_words as usize;
        let t = normalize_time(&self.header, time)?;
        let p = base + 12 + 7 * t.frame as usize;
        let a = self.root_at(p);
        if t.fraction == 0 || self.word(base) & 1 != 0 {
            return Ok(a);
        }
        // Across the seam the next sample is X(N) = X(0) * C in unwrapped SE(3).
        let b = if t.frame + 1 == self.header.logical_frames {
            compose(self.root_at(base + 12), self.root_at(base + 1))?
        } else {
            self.root_at(p + 7)
        };
        let alpha = t.alpha_f32();
        Ok(RootMotionDelta {
            translation: math::vec3_lerp(a.translation, b.translation, alpha),
            rotation: math::quat_nlerp(a.rotation, b.rotation, alpha),
        })
    }
    /// Sample root translation and unit rotation within the primary cycle.
    pub fn sample_root(&self, time: SampleTime) -> Result<(Vec3, Quat), SampleError> {
        let pose = self.root_pose(time)?;
        Ok((pose.translation, pose.rotation))
    }
    /// Compute `R(from)^-1 * C^(to.cycle - from.cycle) * R(to)` in starting root axes,
    /// where `R(t) = X(0)^-1 * X(t)` and `C = X(0)^-1 * X(N)`.
    pub fn sample_root_delta(
        &self,
        from: RootTime,
        to: RootTime,
    ) -> Result<RootMotionDelta, SampleError> {
        let a = self.root_pose(from.time)?;
        let b = self.root_pose(to.time)?;
        let cycles = if self.header.is_loop_wrap() {
            i64::from(to.cycle) - i64::from(from.cycle)
        } else {
            0
        };
        if cycles == 0 {
            if a == b {
                return Ok(RootMotionDelta::IDENTITY);
            }
            let q = a.rotation.conjugate();
            return rigid(
                math::quat_mul_vec3(q, b.translation - a.translation),
                math::quat_mul(q, b.rotation),
            );
        }
        let base = self.sections[5].offset_words as usize;
        let x0_inv = inverse(self.root_at(base + 12))?;
        let r_from = compose(x0_inv, a)?;
        let r_to = compose(x0_inv, b)?;
        let cycle = self.root_at(base + 1);
        let step = compose(power(cycle, cycles)?, r_to)?;
        compose(inverse(r_from)?, step)
    }
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;
    use crate::format::*;
    use crate::wire::ClipView;
    use alloc::vec::Vec;

    #[test]
    fn non_identity_origin_se3_seam_and_multi_cycle_delta() {
        // X(0) has both translation and 90-deg yaw around Y, so X(0) and C do NOT commute!
        let x0_t = Vec3::new(10.0, 2.0, -5.0);
        let x0_q = math::quat_safe_norm(
            Quat::from_xyzw(0.0, 0.70710677, 0.0, 0.70710677),
            Quat::IDENTITY,
        );
        let c_t = Vec3::new(1.5, 0.0, 0.5);
        let c_q = math::quat_safe_norm(
            Quat::from_xyzw(0.0, 0.38268343, 0.0, 0.9238795),
            Quat::IDENTITY,
        ); // 45 deg Y
        let x0 = RootMotionDelta {
            translation: x0_t,
            rotation: x0_q,
        };
        let c = RootMotionDelta {
            translation: c_t,
            rotation: c_q,
        };
        // Frame 1 is half-way through local cycle: X(1) = X(0) * step1
        let step1 = RootMotionDelta {
            translation: Vec3::new(0.75, 0.25, 0.25),
            rotation: math::quat_safe_norm(
                Quat::from_xyzw(0.0, 0.19509032, 0.0, 0.98078525),
                Quat::IDENTITY,
            ),
        };
        let x1 = compose(x0, step1).unwrap();
        let x_n = compose(x0, c).unwrap();

        // Build minimal valid 2-frame looping clip with Root Motion only (0 joints).
        let sec3_off = FRONT_MATTER_WORDS as u32;
        let sec5_off = sec3_off + 8;
        let raw_words = sec5_off + 12 + 7 * 2;
        let total_words = raw_words.next_multiple_of(4);
        let mut w = alloc::vec![0u32; total_words as usize];
        w[0] = MAGIC;
        w[1] = u32::from(VERSION_MAJOR) | (u32::from(VERSION_MINOR) << 16);
        w[2] = total_words;
        w[3] = required_features::LOOP_WRAP | required_features::HAS_ROOT_MOTION;
        w[6] = 2;
        w[7] = 30;
        w[8] = 1;
        w[9] = 1;
        w[10] = u32::from(SEGMENT_SHIFT_32);
        // Section [3]: 1 segment, 2 frames, mask = 0b11
        w[16 + 3 * 2] = sec3_off;
        w[16 + 3 * 2 + 1] = 8;
        w[sec3_off as usize] = 2;
        w[sec3_off as usize + 1] = 0b11;
        // Section [5]: Root Motion
        w[16 + 5 * 2] = sec5_off;
        w[16 + 5 * 2 + 1] = 12 + 14;
        let mut write_rm = |off: usize, d: RootMotionDelta| {
            w[off] = d.translation.x.to_bits();
            w[off + 1] = d.translation.y.to_bits();
            w[off + 2] = d.translation.z.to_bits();
            w[off + 3] = d.rotation.x.to_bits();
            w[off + 4] = d.rotation.y.to_bits();
            w[off + 5] = d.rotation.z.to_bits();
            w[off + 6] = d.rotation.w.to_bits();
        };
        write_rm(sec5_off as usize + 1, c);
        write_rm(sec5_off as usize + 12, x0);
        write_rm(sec5_off as usize + 19, x1);

        let mut bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        let hash = compute_content_hash(&bytes);
        bytes[60..64].copy_from_slice(&hash.to_le_bytes());

        let clip = ClipView::parse(&bytes).unwrap();
        // Seam check: frame 1 + 0.5 must interpolate between X(1) and X(0) * C (NOT C * X(0)!)
        let (mid_t, mid_q) = clip.sample_root(SampleTime::new(1, 32768)).unwrap();
        let expected_mid_t = math::vec3_lerp(x1.translation, x_n.translation, 0.5);
        let expected_mid_q = math::quat_nlerp(x1.rotation, x_n.rotation, 0.5);
        assert!((mid_t - expected_mid_t).length() < 1e-5);
        assert!((math::quat_dot(mid_q, expected_mid_q).abs() - 1.0).abs() < 1e-5);

        // One full cycle from (0, frame 0) -> (1, frame 0) MUST equal C!
        let d_cycle = clip
            .sample_root_delta(RootTime::ZERO, RootTime::new(1, SampleTime::ZERO))
            .unwrap();
        assert!((d_cycle.translation - c.translation).length() < 1e-5);
        assert!((math::quat_dot(d_cycle.rotation, c.rotation).abs() - 1.0).abs() < 1e-5);

        // Cross-seam continuity: delta((0, frame 1, 65535/65536) -> (1, frame 0, 0)) must be tiny!
        let d_seam = clip
            .sample_root_delta(
                RootTime::new(0, SampleTime::new(1, 65535)),
                RootTime::new(1, SampleTime::ZERO),
            )
            .unwrap();
        assert!(d_seam.translation.length() < 1e-3);
        assert!((math::quat_dot(d_seam.rotation, Quat::IDENTITY).abs() - 1.0).abs() < 1e-5);

        // Multi-cycle forward + backward cancellation: delta(0 -> 3) * delta(3 -> 0) == IDENTITY
        let d_fwd = clip
            .sample_root_delta(
                RootTime::new(0, SampleTime::new(1, 16384)),
                RootTime::new(3, SampleTime::new(0, 32768)),
            )
            .unwrap();
        let d_bwd = clip
            .sample_root_delta(
                RootTime::new(3, SampleTime::new(0, 32768)),
                RootTime::new(0, SampleTime::new(1, 16384)),
            )
            .unwrap();
        let roundtrip = compose(d_fwd, d_bwd).unwrap();
        assert!(roundtrip.translation.length() < 1e-4);
        assert!((math::quat_dot(roundtrip.rotation, Quat::IDENTITY).abs() - 1.0).abs() < 1e-5);
    }
}
