//! Stateless pose, single-joint and parent-frame velocity decompression.

use crate::error::SampleError;
use crate::format::*;
use crate::math;
use crate::time::{normalize_time, resolve_sample_pair};
use crate::types::{
    ClipBindingRef, JointVelocity, LocalPoseMut, LocalPoseRef, MissingJointPolicy, PoseWriter,
    SampleTime, Transform, VelocityWriter,
};
use crate::wire::{ClipView, TrackInfo};
use glam::{Quat, Vec3};

#[derive(Copy, Clone)]
pub(crate) struct Frame {
    pub desc: SegmentDesc,
    start: u32,
}

/// Component coordinates in the frame, fixed-stride segment slot and clip range.
#[derive(Copy, Clone)]
pub(crate) struct Field {
    pub width: u8,
    pub bit: u32,
    pub slot: usize,
    pub components: usize,
    pub range: usize,
    pub axes: usize,
}

impl Frame {
    pub(crate) fn new(desc: SegmentDesc, rank: u32) -> Self {
        Self {
            desc,
            start: rank * desc.bits_per_frame,
        }
    }
    pub(crate) fn format(self, clip: &ClipView<'_>, index: usize) -> u8 {
        clip.byte(self.desc.format_words_offset as usize * 4 + index)
    }
    fn bits(self, clip: &ClipView<'_>, bit: u32, width: u32) -> u32 {
        read_lsb_bits(
            clip.bytes,
            self.desc.animated_words_offset,
            self.desc.animated_logical_bits,
            self.start + bit,
            width,
        )
        .unwrap()
    }
    #[inline]
    pub(crate) fn component(self, clip: &ClipView<'_>, field: Field, i: usize, axis: usize) -> f32 {
        let slot = self.desc.range_words_offset as usize * 4 + field.slot;
        let normalized = match field.width {
            WIDTH_RAW | WIDTH_QUAT_F32 => {
                return f32::from_bits(self.bits(clip, field.bit + 32 * i as u32, 32));
            }
            WIDTH_SEG_CONST => {
                math::dequantize_unorm16(read_u16_le(clip.bytes, slot + 2 * i).unwrap())
            }
            width => {
                let bits = self.bits(clip, field.bit + i as u32 * u32::from(width), width.into());
                let value = math::dequantize_unorm(bits, width);
                if self.desc.range_words_offset == 0 {
                    value
                } else {
                    math::remap_segment_u8(
                        value,
                        clip.byte(slot + i),
                        clip.byte(slot + field.components + i),
                    )
                }
            }
        };
        math::remap_clip_f32(
            normalized,
            clip.float(field.range + axis),
            clip.float(field.range + field.axes + axis),
        )
    }

    // Prefix offsets are global to the frame, but groups restart for each channel.
    fn field(self, clip: &ClipView<'_>, channel: usize, rank: usize) -> (Field, DroppedAxis) {
        let channels = clip.transform_channels();
        let c = channels[channel];
        let mut first = 0;
        let mut prefix = self.desc.prefix_words_offset as usize;
        let mut range = clip.sections[2].offset_words as usize;
        for prior in &channels[..channel] {
            first += prior.count;
            prefix += prior.count.div_ceil(8);
            range += 2 * prior.count * (prior.components + usize::from(prior.rotation));
        }
        let mut bit = clip.word(prefix + rank / 8);
        for i in (rank & !7)..rank {
            bit += format_byte_bits(
                self.format(clip, first + i),
                c.rotation,
                c.components as u32,
                true,
            )
            .unwrap();
        }
        let format = self.format(clip, first + rank);
        let axes = c.components + usize::from(c.rotation);
        let field = Field {
            width: format & 31,
            bit,
            slot: 6 * first + 2 * c.components * rank,
            components: c.components,
            range: range + 2 * axes * rank,
            axes,
        };
        (field, DroppedAxis::from_u8(format >> 5).unwrap())
    }
    fn rotation(self, clip: &ClipView<'_>, (field, axis): (Field, DroppedAxis)) -> Quat {
        if field.width == WIDTH_QUAT_F32 {
            let values = core::array::from_fn(|i| self.component(clip, field, i, i));
            return math::quat_safe_norm(Quat::from_array(values), Quat::IDENTITY);
        }
        let axes = axis.kept_xyzw_indices();
        math::quat_reconstruct_dropped(
            core::array::from_fn(|i| self.component(clip, field, i, axes[i])),
            axis,
        )
    }
    fn vector(self, clip: &ClipView<'_>, field: Field) -> Vec3 {
        if field.components == 1 {
            Vec3::splat(self.component(clip, field, 0, 0))
        } else {
            Vec3::from_array(core::array::from_fn(|i| self.component(clip, field, i, i)))
        }
    }
}

#[derive(Clone, Copy)]
struct Interval {
    left: Frame,
    right: Frame,
    alpha: f32,
    dt: f32,
}

impl ClipView<'_> {
    fn interval(&self, time: SampleTime) -> Result<Interval, SampleError> {
        let segment = |s| self.read_desc(self.sections[3].offset_words, s);
        let pair = resolve_sample_pair(&self.header, segment, time)?;
        let left = Frame::new(segment(pair.seg0), pair.rank0);
        let right = Frame::new(
            if pair.seg0 == pair.seg1 {
                left.desc
            } else {
                segment(pair.seg1)
            },
            pair.rank1,
        );
        Ok(Interval {
            left,
            right,
            alpha: pair.alpha,
            dt: (f64::from(pair.frame_span) / self.header.sample_rate_f64()) as f32,
        })
    }
    fn constant_vec(&self, p: usize, k: usize) -> Vec3 {
        if k == 1 {
            Vec3::splat(self.float(p))
        } else {
            Vec3::new(self.float(p), self.float(p + 1), self.float(p + 2))
        }
    }
    fn decode_joint<const VELOCITY: bool>(
        &self,
        interval: Interval,
        j: usize,
        rest: Option<Transform>,
    ) -> Result<(Transform, JointVelocity), SampleError> {
        use SubTrackClass::*;
        let r = self.rot_track_info(j);
        let t = self.trans_track_info(j);
        let s = self.scale_track_info(j);
        let defaults = if self.header.default_pose_source == DefaultPoseSource::SkeletonBindPose
            && (r.class == Default || t.class == Default || s.class == Default)
        {
            rest.ok_or(SampleError::MissingRestPose)?
        } else {
            Transform::IDENTITY
        };
        let mut velocity = JointVelocity::ZERO;
        let tags = self.sections[1].offset_words as usize;
        let rotations = tags + (self.header.const_rot_count as usize).div_ceil(16);
        let translations = rotations + 3 * self.header.const_rot_count as usize;
        let scales = translations + 3 * self.const_trans_count as usize;
        let Interval {
            left,
            right,
            alpha,
            dt,
        } = interval;
        // Within a segment, both ranks share the same format and frame prefix.
        let right_field = |channel, rank, field| {
            if left.desc.format_words_offset == right.desc.format_words_offset
                && left.desc.prefix_words_offset == right.desc.prefix_words_offset
            {
                field
            } else {
                right.field(self, channel, rank)
            }
        };
        let rotation = match r.class {
            Default => defaults.rotation,
            Constant => {
                let code = (self.word(tags + r.rank / 16) >> (2 * (r.rank % 16))) & 3;
                let kept = self.constant_vec(rotations + 3 * r.rank, 3).to_array();
                math::quat_reconstruct_dropped(kept, DroppedAxis::from_u8(code as u8).unwrap())
            }
            Animated => {
                let field = left.field(self, 0, r.rank);
                let a = left.rotation(self, field);
                if r.step || dt == 0.0 {
                    a
                } else {
                    let b = right.rotation(self, right_field(0, r.rank, field));
                    if VELOCITY {
                        let (q, omega) = math::quat_nlerp_with_angular_velocity(a, b, alpha, dt);
                        velocity.angular = omega;
                        q
                    } else {
                        math::quat_nlerp(a, b, alpha)
                    }
                }
            }
        };
        let mut vector = |info: TrackInfo, channel: usize, base: usize, k: usize, default: Vec3| {
            match info.class {
                Default => default,
                Constant => self.constant_vec(base + k * info.rank, k),
                Animated => {
                    let field = left.field(self, channel, info.rank);
                    let a = left.vector(self, field.0);
                    if info.step || dt == 0.0 {
                        a
                    } else {
                        let b = right.vector(self, right_field(channel, info.rank, field).0);
                        if VELOCITY && channel == 1 {
                            velocity.linear = (b - a) / dt;
                        }
                        math::vec3_lerp(a, b, alpha)
                    }
                }
            }
        };
        let translation = vector(t, 1, translations, 3, defaults.translation);
        let scale = vector(s, 2, scales, self.header.scale_components(), defaults.scale);
        Ok((Transform::new(translation, rotation, scale), velocity))
    }

    /// Decode one clip joint using 32-joint ranks and 8-track bit prefixes.
    pub fn sample_joint(
        &self,
        time: SampleTime,
        track_index: usize,
        default_transform: Option<Transform>,
    ) -> Result<Transform, SampleError> {
        let interval = self.interval(time)?;
        let len = self.header.joint_count as usize;
        if track_index >= len {
            return Err(SampleError::TrackOutOfBounds {
                index: track_index,
                len,
            });
        }
        Ok(self
            .decode_joint::<false>(interval, track_index, default_transform)?
            .0)
    }

    // Centralize mapping so all sinks see the same target indices and missing joints.
    fn visit_binding(
        &self,
        binding: ClipBindingRef<'_>,
        rest: Option<LocalPoseRef<'_>>,
        mut visit: impl FnMut(usize, Option<usize>, Option<Transform>) -> Result<(), SampleError>,
    ) -> Result<(), SampleError> {
        let n = self.header.joint_count as usize;
        let target = target_count(binding);
        if target > MAX_JOINTS || rest.is_some_and(|r| r.joint_count() != target) {
            return Err(SampleError::IncompatibleBinding);
        }
        let default = |j| {
            if self.header.default_pose_source == DefaultPoseSource::SkeletonBindPose {
                rest.map(|r| r.transform(j))
            } else {
                None
            }
        };
        match binding {
            ClipBindingRef::Identity { joint_count } => {
                if joint_count != n {
                    return Err(SampleError::IncompatibleBinding);
                }
                for i in 0..n {
                    visit(i, Some(i), default(i))?;
                }
            }
            ClipBindingRef::Mapped {
                track_to_joint,
                missing_policy,
                coverage_mask,
                ..
            } => {
                if track_to_joint.len() != n || coverage_mask.is_some_and(|m| m.len() != target) {
                    return Err(SampleError::IncompatibleBinding);
                }
                let mut seen = [0u64; 1024];
                for &id in track_to_joint {
                    let j = id as usize;
                    let bit = 1 << (j % 64);
                    if j >= target || seen[j / 64] & bit != 0 {
                        return Err(SampleError::IncompatibleBinding);
                    }
                    seen[j / 64] |= bit;
                }
                if missing_policy != MissingJointPolicy::Preserve && target > n {
                    for j in 0..target {
                        if seen[j / 64] & (1 << (j % 64)) != 0 {
                            continue;
                        }
                        let fill = match missing_policy {
                            MissingJointPolicy::FillRest => {
                                rest.ok_or(SampleError::MissingRestPose)?.transform(j)
                            }
                            MissingJointPolicy::ZeroWeightMask
                            | MissingJointPolicy::IdentityAdditive => Transform::IDENTITY,
                            MissingJointPolicy::Preserve => continue,
                        };
                        visit(j, None, Some(fill))?;
                    }
                }
                for (i, &id) in track_to_joint.iter().enumerate() {
                    let j = id as usize;
                    visit(j, Some(i), default(j))?;
                }
            }
        }
        Ok(())
    }
    fn sample_into<const VELOCITY: bool>(
        &self,
        time: SampleTime,
        binding: ClipBindingRef<'_>,
        rest: Option<LocalPoseRef<'_>>,
        mut emit: impl FnMut(usize, Transform, JointVelocity) -> Result<(), SampleError>,
    ) -> Result<(), SampleError> {
        let interval = self.interval(time)?;
        self.visit_binding(binding, rest, |j, track, default| {
            let (pose, velocity) = match track {
                Some(i) => self.decode_joint::<VELOCITY>(interval, i, default)?,
                None => (default.unwrap_or_default(), JointVelocity::ZERO),
            };
            emit(j, pose, velocity)
        })
    }
    fn write_pose<const VELOCITY: bool>(
        &self,
        time: SampleTime,
        binding: ClipBindingRef<'_>,
        rest: Option<LocalPoseRef<'_>>,
        out: &mut LocalPoseMut<'_>,
        mut velocity: impl FnMut(usize, JointVelocity),
    ) -> Result<(), SampleError> {
        let expected = target_count(binding);
        if out.joint_count() != expected {
            return Err(SampleError::LengthMismatch {
                expected,
                actual: out.joint_count(),
            });
        }
        let preserve = matches!(
            binding,
            ClipBindingRef::Mapped {
                missing_policy: MissingJointPolicy::Preserve,
                ..
            }
        ) && expected > self.header.joint_count as usize;
        let mut unit = !preserve || out.all_scales_unit();
        self.sample_into::<VELOCITY>(time, binding, rest, |j, t, v| {
            unit &= t.scale == Vec3::ONE;
            if !out.set_transform(j, t) {
                return Err(SampleError::MissingScaleStorage);
            }
            velocity(j, v);
            Ok(())
        })?;
        out.set_all_scales_unit(unit);
        out.restore_padding_lanes();
        Ok(())
    }
    /// Sample directly into an allocation-free `AoSoA<8>` pose buffer.
    pub fn sample_pose(
        &self,
        time: SampleTime,
        binding: ClipBindingRef<'_>,
        rest_pose: Option<LocalPoseRef<'_>>,
        out: &mut LocalPoseMut<'_>,
    ) -> Result<(), SampleError> {
        self.write_pose::<false>(time, binding, rest_pose, out, |_, _| {})
    }
    /// Write each target joint through a monomorphized output sink.
    pub fn sample_pose_writer<W: PoseWriter>(
        &self,
        time: SampleTime,
        binding: ClipBindingRef<'_>,
        rest_pose: Option<LocalPoseRef<'_>>,
        writer: &mut W,
    ) -> Result<(), SampleError> {
        self.sample_into::<false>(time, binding, rest_pose, |j, t, _| {
            writer.write_transform(j, t);
            Ok(())
        })
    }
    /// Sample the pose and analytic parent-frame linear and spatial angular velocities.
    pub fn sample_with_velocity<V: VelocityWriter + ?Sized>(
        &self,
        time: SampleTime,
        binding: ClipBindingRef<'_>,
        rest_pose: Option<LocalPoseRef<'_>>,
        out: &mut LocalPoseMut<'_>,
        velocities: &mut V,
    ) -> Result<(), SampleError> {
        self.write_pose::<true>(time, binding, rest_pose, out, |j, v| {
            velocities.write_velocity(j, v)
        })
    }

    /// Central finite differences with a radius of `window_ticks` logical frames.
    /// Clamped boundaries shorten the interval, yielding a backward difference at the end.
    pub fn sample_smoothed_velocity<V: VelocityWriter + ?Sized>(
        &self,
        time: SampleTime,
        window_ticks: u32,
        binding: ClipBindingRef<'_>,
        rest_pose: Option<LocalPoseRef<'_>>,
        velocities: &mut V,
    ) -> Result<(), SampleError> {
        if window_ticks == 0 {
            return Err(SampleError::InvalidTime);
        }
        let t = normalize_time(&self.header, time)?;
        let now = (i64::from(t.frame) << 16) + i64::from(t.fraction);
        let radius = i64::from(window_ticks) << 16;
        let period = i64::from(self.header.logical_frames) << 16;
        let wrap = self.header.is_loop_wrap();
        let bound = |x: i64| if wrap { x } else { x.clamp(0, period - 65536) };
        let a = bound(now - radius);
        let b = bound(now + radius);
        let at = |x: i64| {
            let value = x.rem_euclid(period);
            self.interval(SampleTime::new((value >> 16) as u32, value as u16))
        };
        let (left, right, center) = (at(a)?, at(b)?, self.interval(t)?);
        let dt = ((b - a) as f64 / 65536.0 / self.header.sample_rate_f64()) as f32;
        self.visit_binding(binding, rest_pose, |j, track, default| {
            let mut velocity = JointVelocity::ZERO;
            if let Some(i) = track.filter(|_| dt > 0.0 && self.header.logical_frames > 1) {
                let x = self.decode_joint::<false>(left, i, default)?.0;
                let y = self.decode_joint::<false>(right, i, default)?.0;
                if !self.trans_track_info(i).step {
                    velocity.linear = (y.translation - x.translation) / dt;
                }
                let r = self.rot_track_info(i);
                if r.class == SubTrackClass::Animated && !r.step {
                    let q = self.decode_joint::<false>(center, i, default)?.0.rotation;
                    let align = |v: Quat| if math::quat_dot(q, v) < 0.0 { -v } else { v };
                    let dq = align(y.rotation) - align(x.rotation);
                    let omega = math::quat_mul(dq, q.conjugate());
                    velocity.angular = Vec3::new(omega.x, omega.y, omega.z) * (2.0 / dt);
                }
            }
            velocities.write_velocity(j, velocity);
            Ok(())
        })
    }
}

fn target_count(binding: ClipBindingRef<'_>) -> usize {
    match binding {
        ClipBindingRef::Identity { joint_count } => joint_count,
        ClipBindingRef::Mapped {
            target_joint_count, ..
        } => target_joint_count,
    }
}
