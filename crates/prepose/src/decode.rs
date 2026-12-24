//! Stateless pose, single-joint and parent-frame velocity decompression.

use crate::binding::{check_mapping, with_joint_bitmap};
use crate::error::SampleError;
use crate::format::*;
use crate::math;
use crate::time::{normalize_time, resolve_sample_pair};
use crate::types::{
    ClipBindingRef, JointVelocity, LocalPoseMut, LocalPoseRef, MissingJointPolicy, PoseWriter,
    SampleTime, Transform, VelocityWriter,
};
use crate::wire::{Channel, ClipView, TrackInfo};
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
    #[inline(always)]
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
    #[inline(always)]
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

    // Random access starts at the nearest eight-track bit prefix.
    fn field(self, clip: &ClipView<'_>, layout: Layout, rank: usize) -> (Field, DroppedAxis) {
        let mut bit = clip.word(self.desc.prefix_words_offset as usize + layout.prefix + rank / 8);
        for i in (rank & !7)..rank {
            bit += layout.bits(self.format(clip, layout.first + i));
        }
        layout.field(self.format(clip, layout.first + rank), rank, bit)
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
    #[inline(always)]
    fn vector(self, clip: &ClipView<'_>, field: Field) -> Vec3 {
        if field.components == 1 {
            Vec3::splat(self.component(clip, field, 0, 0))
        } else {
            Vec3::from_array(core::array::from_fn(|i| self.component(clip, field, i, i)))
        }
    }
}

// Prefix offsets are global to a frame, but groups restart for each channel.
#[derive(Clone, Copy)]
struct Layout {
    channel: Channel,
    first: usize,
    prefix: usize,
    range: usize,
}

impl Layout {
    fn channels(clip: &ClipView<'_>) -> [Self; 3] {
        let (mut first, mut prefix, mut range) = (0, 0, clip.sections[2].offset_words as usize);
        clip.transform_channels().map(|channel| {
            let layout = Self {
                channel,
                first,
                prefix,
                range,
            };
            first += channel.count;
            prefix += channel.count.div_ceil(8);
            range += 2 * channel.count * (channel.components + usize::from(channel.rotation));
            layout
        })
    }

    #[inline(always)]
    fn bits(self, format: u8) -> u32 {
        format_byte_bits(
            format,
            self.channel.rotation,
            self.channel.components as u32,
            true,
        )
        .unwrap()
    }

    fn field(self, format: u8, rank: usize, bit: u32) -> (Field, DroppedAxis) {
        let components = self.channel.components;
        let axes = components + usize::from(self.channel.rotation);
        let field = Field {
            width: format & 31,
            bit,
            // Only scale, the final channel, may use fewer than three components.
            slot: 6 * self.first + 2 * components * rank,
            components,
            range: self.range + 2 * axes * rank,
            axes,
        };
        (field, DroppedAxis::from_u8(format >> 5).unwrap())
    }
}

#[derive(Clone, Copy)]
struct Interval {
    left: Frame,
    right: Frame,
    alpha: f32,
    dt: f32,
}

// One cursor per R/T/S stream. Both endpoints advance even on STEP tracks,
// since later tracks can interpolate across a segment boundary.
struct StreamCursor {
    layout: Layout,
    classes: usize,
    steps: usize,
    const_rank: usize,
    anim_rank: usize,
    left_bit: u32,
    right_bit: u32,
}

impl StreamCursor {
    fn channels(clip: &ClipView<'_>, interval: Interval) -> [Self; 3] {
        let n = clip.header.joint_count as usize;
        let base = clip.sections[0].offset_words as usize;
        let cw = n.div_ceil(16);
        let layouts = Layout::channels(clip);
        core::array::from_fn(|i| {
            let layout = layouts[i];
            let start = |frame: Frame| {
                if layout.channel.count == 0 {
                    0
                } else {
                    clip.word(frame.desc.prefix_words_offset as usize + layout.prefix)
                }
            };
            Self {
                layout,
                classes: base + i * cw,
                steps: base + 3 * cw + i * n.div_ceil(32),
                const_rank: 0,
                anim_rank: 0,
                left_bit: start(interval.left),
                right_bit: start(interval.right),
            }
        })
    }

    #[inline(always)]
    fn next(&mut self, clip: &ClipView<'_>, i: usize) -> TrackInfo {
        let code = clip.word(self.classes + i / 16) >> (2 * (i % 16));
        let class = SubTrackClass::from_u8((code & 3) as u8).unwrap();
        let rank = match class {
            SubTrackClass::Default => 0,
            SubTrackClass::Constant => {
                self.const_rank += 1;
                self.const_rank - 1
            }
            SubTrackClass::Animated => {
                self.anim_rank += 1;
                self.anim_rank - 1
            }
        };
        let step = clip.word(self.steps + i / 32) & (1 << (i % 32)) != 0;
        TrackInfo { class, rank, step }
    }

    #[inline(always)]
    fn fields(
        &mut self,
        clip: &ClipView<'_>,
        interval: Interval,
        rank: usize,
    ) -> [(Field, DroppedAxis); 2] {
        let layout = self.layout;
        let advance = |frame: Frame, bit: &mut u32| {
            let format = frame.format(clip, layout.first + rank);
            let field = layout.field(format, rank, *bit);
            *bit += layout.bits(format);
            field
        };
        let left = advance(interval.left, &mut self.left_bit);
        let right =
            if interval.left.desc.format_words_offset == interval.right.desc.format_words_offset {
                left
            } else {
                advance(interval.right, &mut self.right_bit)
            };
        [left, right]
    }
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
    fn decode_joint(
        &self,
        interval: Interval,
        j: usize,
        rest: Option<Transform>,
    ) -> Result<Transform, SampleError> {
        let tracks = [
            self.rot_track_info(j),
            self.trans_track_info(j),
            self.scale_track_info(j),
        ];
        let layouts = Layout::channels(self);
        let (pose, _) = self.decode_tracks::<false>(interval, tracks, rest, |channel, rank| {
            let layout = layouts[channel];
            let a = interval.left.field(self, layout, rank);
            let b = if tracks[channel].step
                || interval.left.desc.format_words_offset == interval.right.desc.format_words_offset
            {
                a
            } else {
                interval.right.field(self, layout, rank)
            };
            [a, b]
        })?;
        Ok(pose)
    }

    #[inline(always)]
    fn decode_tracks<const VELOCITY: bool>(
        &self,
        interval: Interval,
        [r, t, s]: [TrackInfo; 3],
        rest: Option<Transform>,
        mut fields: impl FnMut(usize, usize) -> [(Field, DroppedAxis); 2],
    ) -> Result<(Transform, JointVelocity), SampleError> {
        use SubTrackClass::*;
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
        let rotation = match r.class {
            Default => defaults.rotation,
            Constant => {
                let code = (self.word(tags + r.rank / 16) >> (2 * (r.rank % 16))) & 3;
                let kept = self.constant_vec(rotations + 3 * r.rank, 3).to_array();
                math::quat_reconstruct_dropped(kept, DroppedAxis::from_u8(code as u8).unwrap())
            }
            Animated => {
                let [field, next] = fields(0, r.rank);
                let a = left.rotation(self, field);
                if r.step || dt == 0.0 {
                    a
                } else {
                    let b = right.rotation(self, next);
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
                    let [field, next] = fields(channel, info.rank);
                    let a = left.vector(self, field.0);
                    if info.step || dt == 0.0 {
                        a
                    } else {
                        let b = right.vector(self, next.0);
                        if VELOCITY && channel == 1 {
                            velocity.linear = linear_velocity(a, b, dt);
                        }
                        math::vec3_lerp(a, b, alpha)
                    }
                }
            }
        };
        let translation = vector(t, 1, translations, 3, defaults.translation);
        let scale = vector(s, 2, scales, self.header.scale_components(), defaults.scale);
        if VELOCITY {
            check_velocity(velocity)?;
        }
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
        self.decode_joint(interval, track_index, default_transform)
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
                with_joint_bitmap(target, |seen| {
                    check_mapping(track_to_joint, target, seen)
                        .map_err(|_| SampleError::IncompatibleBinding)?;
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
                    Ok(())
                })?;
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
        let mut streams = StreamCursor::channels(self, interval);
        self.visit_binding(binding, rest, |j, track, default| {
            let (pose, velocity) = match track {
                Some(i) => {
                    // Binding reorders destinations only. Clip tracks always arrive in order.
                    let tracks = streams.each_mut().map(|cursor| cursor.next(self, i));
                    self.decode_tracks::<VELOCITY>(interval, tracks, default, |channel, rank| {
                        streams[channel].fields(self, interval, rank)
                    })?
                }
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
        check_velocity_len(velocities, target_count(binding))?;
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
        check_velocity_len(velocities, target_count(binding))?;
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
                let x = self.decode_joint(left, i, default)?;
                let y = self.decode_joint(right, i, default)?;
                if !self.trans_track_info(i).step {
                    velocity.linear = linear_velocity(x.translation, y.translation, dt);
                }
                let r = self.rot_track_info(i);
                if r.class == SubTrackClass::Animated && !r.step {
                    let q = self.decode_joint(center, i, default)?.rotation;
                    let align = |v: Quat| if math::quat_dot(q, v) < 0.0 { -v } else { v };
                    let dq = align(y.rotation) - align(x.rotation);
                    let omega = math::quat_mul(dq, q.conjugate());
                    velocity.angular = Vec3::new(omega.x, omega.y, omega.z) * (2.0 / dt);
                }
            }
            check_velocity(velocity)?;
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

fn check_velocity_len(
    writer: &(impl VelocityWriter + ?Sized),
    expected: usize,
) -> Result<(), SampleError> {
    if let Some(actual) = writer.expected_len() {
        if actual != expected {
            return Err(SampleError::LengthMismatch { expected, actual });
        }
    }
    Ok(())
}

fn linear_velocity(a: Vec3, b: Vec3, dt: f32) -> Vec3 {
    let diff = |x: f32, y: f32| ((f64::from(y) - f64::from(x)) / f64::from(dt)) as f32;
    Vec3::new(diff(a.x, b.x), diff(a.y, b.y), diff(a.z, b.z))
}

fn check_velocity(v: JointVelocity) -> Result<(), SampleError> {
    if !v.linear.is_finite() || !v.angular.is_finite() {
        return Err(SampleError::InvalidTime);
    }
    Ok(())
}
