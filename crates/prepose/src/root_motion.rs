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
        // Across the seam the next sample is frame zero in the next cycle.
        let b = if t.frame + 1 == self.header.logical_frames {
            compose(self.root_at(base + 1), self.root_at(base + 12))?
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
    /// Compute `R(from)^-1 * C^(to.cycle - from.cycle) * R(to)` in starting root axes.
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
        if cycles == 0 && a == b {
            return Ok(RootMotionDelta::IDENTITY);
        }
        let dest = if cycles == 0 {
            b
        } else {
            let cycle = self.root_at(self.sections[5].offset_words as usize + 1);
            compose(power(cycle, cycles)?, b)?
        };
        let q = a.rotation.conjugate();
        rigid(
            math::quat_mul_vec3(q, dest.translation - a.translation),
            math::quat_mul(q, dest.rotation),
        )
    }
}
