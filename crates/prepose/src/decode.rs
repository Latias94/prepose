//! Stateless pose, single-joint and parent-frame velocity decompression.

use crate::binding::{check_mapping, with_joint_bitmap};
use crate::error::SampleError;
use crate::format::*;
use crate::math;
use crate::time::{normalize_time, resolve_sample_pair};
use crate::types::{
    ClipBindingRef, JointVelocity, LocalPoseMut, LocalPoseRef, MissingJointPolicy, PoseWriter,
    SampleTime, TrBlock8, Transform, VelocityWriter,
};
use crate::wire::{ClipView, TrackInfo};
use glam::{Quat, Vec3};
use verim::simd::{Simd, SimdDispatch, SimdLevel, SimdMode, dispatch_simd};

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
        let bits = BitCursor::new(clip.bytes, self, bit).take(width);
        bits as u32 & (u32::MAX >> (32 - width))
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
}

#[derive(Clone, Copy)]
pub(crate) struct Interval<'a> {
    // Classification, constants and clip ranges always belong to the hot clip.
    // The two segment payloads can live in independent immutable buffers.
    bytes: [&'a [u8]; 2],
    mode: SimdMode,
    left: Frame,
    right: Frame,
    alpha: f32,
    dt: f32,
    same: bool,
}

// A sliding little-endian shift register. Rebase on the containing byte so
// the common 3 x 19 bits fit even at bit 7. The short final window is zero
// extended; validation guarantees that none of those extra bits are consumed.
#[derive(Clone, Copy)]
struct BitCursor<'a> {
    bytes: &'a [u8],
    bit: u32,
}

impl<'a> BitCursor<'a> {
    #[inline]
    fn new(bytes: &'a [u8], frame: Frame, offset: u32) -> Self {
        let base = frame.desc.animated_words_offset as usize * 4;
        let start = frame.start + offset;
        // Look ahead across frame boundaries within the validated backing slice.
        // Each extraction masks off all bits past its own field.
        Self {
            bytes: &bytes[base + (start / 8) as usize..],
            bit: start & 7,
        }
    }

    #[inline(always)]
    fn take(&mut self, n: u32) -> u64 {
        let bytes = &self.bytes[(self.bit >> 3) as usize..];
        let shift = self.bit & 7;
        self.bit += n;
        let window = match bytes.first_chunk::<8>() {
            Some(word) => u64::from_le_bytes(*word),
            None => short_window(bytes),
        };
        window >> shift
    }

    #[inline(always)]
    fn codes(&mut self, w: u32, k: usize) -> [u32; 3] {
        if k == 1 {
            [self.take(w) as u32 & ((1 << w) - 1), 0, 0]
        } else {
            self.read_3(w)
        }
    }

    #[inline(always)]
    fn read_3(&mut self, w: u32) -> [u32; 3] {
        let mask = (1 << w) - 1;
        if w > 19 {
            return self.read_wide(w, mask);
        }
        self.read_narrow(w, mask)
    }

    #[inline(always)]
    fn read_narrow(&mut self, w: u32, mask: u32) -> [u32; 3] {
        let bits = self.take(3 * w);
        [
            bits as u32 & mask,
            (bits >> w) as u32 & mask,
            (bits >> (2 * w)) as u32 & mask,
        ]
    }

    // Keep the spill handling outside the unrolled gather for narrower codes.
    #[inline(never)]
    fn read_wide(&mut self, w: u32, mask: u32) -> [u32; 3] {
        let bits = if w <= 21 {
            // At most six high bits spill into a ninth byte. Merge them before
            // extracting the three fields, even for a misaligned 63-bit triple.
            let bit = self.bit;
            let lo = self.take(3 * w);
            let available = 64 - (bit & 7);
            if 3 * w > available {
                lo | (u64::from(self.bytes[(bit >> 3) as usize + 8]) << available)
            } else {
                lo
            }
        } else {
            let pair = self.take(2 * w);
            return [
                pair as u32 & mask,
                (pair >> w) as u32 & mask,
                self.take(w) as u32 & mask,
            ];
        };
        [
            bits as u32 & mask,
            (bits >> w) as u32 & mask,
            (bits >> (2 * w)) as u32 & mask,
        ]
    }
}

#[inline(never)]
fn short_window(bytes: &[u8]) -> u64 {
    let mut word = [0; 8];
    word[..bytes.len()].copy_from_slice(bytes);
    u64::from_le_bytes(word)
}

#[inline(always)]
fn word(bytes: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap())
}

#[inline(always)]
fn float(bytes: &[u8], i: usize) -> f32 {
    f32::from_bits(word(bytes, i))
}

fn constant_vec(bytes: &[u8], k: usize) -> Vec3 {
    if k == 1 {
        Vec3::splat(float(bytes, 0))
    } else {
        Vec3::new(float(bytes, 0), float(bytes, 1), float(bytes, 2))
    }
}

// Clip ranges are physical XYZW, but segment slots are in kept-axis order.
#[derive(Clone, Copy)]
struct Encoding<'a> {
    format: u8,
    slot: &'a [u8],
}

impl Encoding<'_> {
    fn width(self) -> u8 {
        self.format & 31
    }
    fn axis(self) -> DroppedAxis {
        DroppedAxis::from_u8(self.format >> 5).unwrap()
    }

    // Decode one endpoint, or share both remaps for a same-segment pair.
    #[inline(always)]
    fn values<const N: usize>(
        self,
        cursors: &mut [BitCursor<'_>; N],
        range: &[u8],
        k: usize,
        rotation: bool,
    ) -> [[f32; 4]; N] {
        let width = self.width();
        if width >= WIDTH_QUAT_F32 {
            let count = if width == WIDTH_QUAT_F32 { 4 } else { k };
            return core::array::from_fn(|i| {
                let mut v = [0.0; 4];
                for dst in &mut v[..count] {
                    *dst = f32::from_bits(cursors[i].take(32) as u32);
                }
                v
            });
        }
        let mut codes = [[0; 3]; N];
        if width != WIDTH_SEG_CONST {
            for (dst, cursor) in codes.iter_mut().zip(cursors) {
                *dst = cursor.codes(width.into(), k);
            }
        }
        let mut result = [[0.0; 4]; N];
        let axes = if rotation {
            self.axis().kept_xyzw_indices()
        } else {
            [0, 1, 2]
        };
        for (i, &axis) in axes[..k].iter().enumerate() {
            let min = float(range, axis);
            let extent = float(range, axis + k + usize::from(rotation));
            for j in 0..N {
                let value = if width == WIDTH_SEG_CONST {
                    math::dequantize_unorm16(u16::from_le_bytes([
                        self.slot[2 * i],
                        self.slot[2 * i + 1],
                    ]))
                } else {
                    let v = math::dequantize_unorm(codes[j][i], width);
                    if self.slot.is_empty() {
                        v
                    } else {
                        math::remap_segment_u8(v, self.slot[i], self.slot[k + i])
                    }
                };
                result[j][i] = math::remap_clip_f32(value, min, extent);
            }
        }
        result
    }
}

#[derive(Clone, Copy)]
struct Segment<'a> {
    formats: &'a [u8],
    slots: &'a [u8],
}
impl<'a> Segment<'a> {
    fn new(bytes: &'a [u8], frame: Frame, first: usize, count: usize, k: usize) -> Self {
        let d = frame.desc;
        let p = d.format_words_offset as usize * 4 + first;
        let r = d.range_words_offset as usize * 4 + 6 * first;
        Self {
            formats: &bytes[p..p + count],
            slots: if d.range_words_offset == 0 {
                &[]
            } else {
                &bytes[r..r + 2 * k * count]
            },
        }
    }
    fn encoding(self, rank: usize, k: usize) -> Encoding<'a> {
        Encoding {
            format: self.formats[rank],
            slot: if self.slots.is_empty() {
                &[]
            } else {
                &self.slots[rank * 2 * k..][..2 * k]
            },
        }
    }
}

struct Stream<'a> {
    classes: &'a [u8],
    steps: &'a [u8],
    tags: &'a [u8],
    constants: &'a [u8],
    ranges: &'a [u8],
    segments: [Segment<'a>; 2],
    cursors: [BitCursor<'a>; 2],
    animated: usize,
    constant: usize,
    k: usize,
}

impl<'a> Stream<'a> {
    fn new(clip: &ClipView<'a>, interval: Interval<'a>, channel: usize) -> Self {
        let h = &clip.header;
        let n = h.joint_count as usize;
        let cw = n.div_ceil(16) * 4;
        let sw = n.div_ceil(32) * 4;
        let base = clip.sections[0].offset_words as usize * 4;
        let classes = base + channel * cw;
        let steps = base + 3 * cw + channel * sw;
        let cr = h.const_rot_count as usize;
        let ct = clip.const_trans_count as usize;
        let tags = clip.sections[1].offset_words as usize * 4;
        let constants = tags + cr.div_ceil(16) * 4 + [0, 12 * cr, 12 * (cr + ct)][channel];
        let count = [cr, ct, clip.const_scale_count as usize][channel];
        let (first, prefix, range) = layout(clip, channel);
        let c = clip.transform_channels()[channel];
        let k = c.components;
        let left = Segment::new(interval.bytes[0], interval.left, first, c.count, k);
        let right = if interval.same {
            left
        } else {
            Segment::new(interval.bytes[1], interval.right, first, c.count, k)
        };
        let offset = |bytes, frame: Frame| {
            if c.count == 0 || prefix == 0 {
                0
            } else {
                word(bytes, frame.desc.prefix_words_offset as usize + prefix)
            }
        };
        let start = offset(interval.bytes[0], interval.left);
        let a = BitCursor::new(interval.bytes[0], interval.left, start);
        let b = if interval.dt == 0.0 {
            a
        } else {
            BitCursor::new(
                interval.bytes[1],
                interval.right,
                if interval.same {
                    start
                } else {
                    offset(interval.bytes[1], interval.right)
                },
            )
        };
        Self {
            classes: &clip.bytes[classes..classes + cw],
            steps: &clip.bytes[steps..steps + sw],
            tags: &clip.bytes[tags..tags + cr.div_ceil(16) * 4],
            constants: &clip.bytes[constants..constants + 4 * k * count],
            ranges: &clip.bytes[range..range + 8 * (k + usize::from(c.rotation)) * c.count],
            segments: [left, right],
            cursors: [a, b],
            animated: 0,
            constant: 0,
            k,
        }
    }
    // Two class words per rank group, with zero padding in the last group.
    fn codes(&self, group: usize) -> u64 {
        let bytes = &self.classes[8 * group..];
        match bytes.first_chunk::<8>() {
            Some(b) => u64::from_le_bytes(*b),
            None => word(bytes, 0) as u64,
        }
    }
}

// Indexes of the first format, prefix checkpoint and clip range byte.
fn layout(clip: &ClipView<'_>, channel: usize) -> (usize, usize, usize) {
    let base = clip.sections[2].offset_words as usize * 4;
    let r = clip.header.anim_rot_count as usize;
    let t = clip.header.anim_trans_count as usize;
    match channel {
        0 => (0, 0, base),
        1 => (r, r.div_ceil(8), base + 32 * r),
        _ => (r + t, r.div_ceil(8) + t.div_ceil(8), base + 32 * r + 24 * t),
    }
}

struct Pair {
    formats: [u8; 2],
    values: [[f32; 4]; 2],
    interpolate: bool,
}

impl Pair {
    #[inline(always)]
    fn read<'a>(
        enc: [Encoding<'a>; 2],
        cursors: &mut [BitCursor<'a>; 2],
        range: &[u8],
        k: usize,
        rotation: bool,
        interval: Interval,
        step: bool,
    ) -> Self {
        let interpolate = !step && interval.dt != 0.0;
        let values = if interval.same && interpolate {
            enc[0].values(cursors, range, k, rotation)
        } else {
            let [a] = enc[0].values(core::array::from_mut(&mut cursors[0]), range, k, rotation);
            let b = if interpolate {
                enc[1].values(core::array::from_mut(&mut cursors[1]), range, k, rotation)[0]
            } else {
                // A STEP still occupies bits in the right frame, possibly with a different width.
                if interval.dt != 0.0 {
                    cursors[1].bit += track_bits(enc[1].format, k);
                }
                a
            };
            [a, b]
        };
        Self {
            formats: enc.map(|e| e.format),
            values,
            interpolate,
        }
    }
    #[inline(always)]
    fn reconstruct(format: u8, [x, y, z, w]: [f32; 4]) -> Quat {
        if (format & 31) == WIDTH_QUAT_F32 {
            math::quat_safe_norm(Quat::from_xyzw(x, y, z, w), Quat::IDENTITY)
        } else {
            math::quat_reconstruct_dropped([x, y, z], DroppedAxis::from_u8(format >> 5).unwrap())
        }
    }

    #[inline]
    fn rotation<const VELOCITY: bool>(&self, interval: Interval) -> (Quat, Vec3) {
        let a = Self::reconstruct(self.formats[0], self.values[0]);
        // Exact keys retain the reconstructed bits. Velocity still needs the
        // right endpoint to evaluate the derivative at the start of the span.
        if !self.interpolate || (!VELOCITY && interval.alpha == 0.0) {
            return (a, Vec3::ZERO);
        }
        let b = Self::reconstruct(self.formats[1], self.values[1]);
        if VELOCITY {
            let (q, omega) =
                math::quat_nlerp_with_angular_velocity(a, b, interval.alpha, interval.dt);
            (if interval.alpha == 0.0 { a } else { q }, omega)
        } else {
            (math::quat_nlerp(a, b, interval.alpha), Vec3::ZERO)
        }
    }
    fn vectors(&self, k: usize) -> [Vec3; 2] {
        self.values.map(|[x, y, z, _]| {
            if k == 1 {
                Vec3::splat(x)
            } else {
                Vec3::new(x, y, z)
            }
        })
    }
}

// Validated formats: 0 and 1..=23 encode the literal component width.
fn track_bits(format: u8, k: usize) -> u32 {
    let width = format & 31;
    if k == 3 {
        u32::from(BITS_PER_FMT_3[width as usize])
    } else if width == WIDTH_RAW {
        32
    } else {
        u32::from(width)
    }
}

impl<'a> Stream<'a> {
    #[inline(never)]
    fn pair(&mut self, interval: Interval, step: bool, rotation: bool) -> Pair {
        let i = self.animated;
        self.animated += 1;
        let a = self.segments[0].encoding(i, self.k);
        let b = if interval.same {
            a
        } else {
            self.segments[1].encoding(i, self.k)
        };
        let p = 8 * i * (self.k + usize::from(rotation));
        Pair::read(
            [a, b],
            &mut self.cursors,
            &self.ranges[p..],
            self.k,
            rotation,
            interval,
            step,
        )
    }
}

// Groups match the wire rank checkpoints. Scratch space is independent of rig size.
const GROUP: usize = 32;
const EVEN: u64 = 0x5555_5555_5555_5555;

fn pop_joint(mask: &mut u64) -> usize {
    let j = mask.trailing_zeros() as usize / 2;
    *mask &= *mask - 1;
    j
}

#[inline(always)]
fn gather_u32<S: Simd>(s: S, mut f: impl FnMut(usize) -> u32) -> S::U32s {
    let mut lanes = [0; 8];
    for (i, v) in lanes[..S::LANES].iter_mut().enumerate() {
        *v = f(i);
    }
    s.load_u32s(&lanes)
}
#[inline(always)]
fn gather<S: Simd>(s: S, mut f: impl FnMut(usize) -> f32) -> S::F32s {
    let mut lanes = [0.0; 8];
    for (i, v) in lanes[..S::LANES].iter_mut().enumerate() {
        *v = f(i);
    }
    s.load_f32s(&lanes)
}

#[inline(always)]
fn store_rotations<S: Simd>(s: S, tr: &mut [TrBlock8], joints: &[usize], q: math::WideQuat<S>) {
    let j = joints[0];
    let lane = j & 7;
    if joints.len() == S::LANES && lane + S::LANES <= 8 && joints[S::LANES - 1] == j + S::LANES - 1
    {
        let b = &mut tr[j >> 3];
        s.store_f32s(q[0], &mut b.rx[lane..]);
        s.store_f32s(q[1], &mut b.ry[lane..]);
        s.store_f32s(q[2], &mut b.rz[lane..]);
        s.store_f32s(q[3], &mut b.rw[lane..]);
    } else {
        let [x, y, z, w] = q.map(|v| {
            let mut lanes = [0.0; 8];
            s.store_f32s(v, &mut lanes);
            lanes
        });
        for (i, &joint) in joints.iter().enumerate() {
            set_rotation(tr, joint, Quat::from_xyzw(x[i], y[i], z[i], w[i]));
        }
    }
}

fn set_rotation(tr: &mut [TrBlock8], joint: usize, q: Quat) {
    let b = &mut tr[joint >> 3];
    let l = joint & 7;
    b.rx[l] = q.x;
    b.ry[l] = q.y;
    b.rz[l] = q.z;
    b.rw[l] = q.w;
}

// A batch only consumes the stream after checking all widths and STEP flags.
// A rejected batch leaves both cursors ready for the scalar path at the same rank.
struct Batch<S: Simd> {
    count: usize,
    joints: [usize; 8],
    components: [[S::F32s; 2]; 3],
    axes: S::U32s,
    held: bool,
}

impl Stream<'_> {
    #[inline(always)]
    fn batch<S: Simd, const ROTATION: bool>(
        &mut self,
        s: S,
        interval: Interval,
        steps: u32,
        animated: &mut u64,
    ) -> Option<Batch<S>> {
        // Both callers have at least one animated track left. A single bit
        // cannot fill a batch, so avoid counting lanes on this scalar path.
        if !interval.same || animated.is_power_of_two() {
            return None;
        }
        let count = (animated.count_ones() as usize).min(S::LANES);
        let rank = self.animated;
        let seg = self.segments[0];
        let formats = &seg.formats[rank..][..count];
        // A zero axis tag omits W. The entire format byte then equals the
        // width, and three codes through 19 bits fit one unaligned window.
        let xyz = ROTATION
            && count == S::LANES
            && formats[..S::LANES]
                .iter()
                .fold(true, |valid, f| valid & (1..=19).contains(f));
        if !xyz && formats.iter().any(|f| f & 31 > WIDTH_MAX_QUANT) {
            return None;
        }
        let mut remaining = *animated;
        let mut joints = [0; 8];
        // Keep the gather trip count constant in the common full-width case.
        let mut gather_joints = |dst: &mut [usize]| {
            for joint in dst {
                *joint = pop_joint(&mut remaining);
            }
        };
        if xyz {
            gather_joints(&mut joints[..S::LANES]);
        } else {
            gather_joints(&mut joints[..count]);
        }
        let mut held = interval.dt == 0.0;
        if steps != 0 && !held {
            let mask = joints[..count].iter().fold(0, |mask, &j| mask | (1 << j));
            held = steps & mask == mask;
            if !held && steps & mask != 0 {
                return None;
            }
        }
        *animated = remaining;
        let advance_right = interval.dt != 0.0;
        Some(if xyz {
            self.unpack_batch::<S, ROTATION, true>(s, joints, S::LANES, held, advance_right)
        } else {
            self.unpack_batch::<S, ROTATION, false>(s, joints, count, held, advance_right)
        })
    }

    // XYZ specializes full, narrow, W-dropped batches. In the general path,
    // replicate lane zero for the tail without consuming extra bits or slots.
    #[inline(always)]
    fn unpack_batch<S: Simd, const ROTATION: bool, const XYZ: bool>(
        &mut self,
        s: S,
        joints: [usize; 8],
        count: usize,
        held: bool,
        advance_right: bool,
    ) -> Batch<S> {
        let rank = self.animated;
        self.animated += count;
        let seg = self.segments[0];
        let formats = &seg.formats[rank..][..count];
        let k = if ROTATION { 3 } else { self.k };
        let stride = k + usize::from(ROTATION);
        let ranges = &self.ranges[8 * stride * rank..][..8 * stride * count];
        let slots = if seg.slots.is_empty() {
            &[][..]
        } else {
            &seg.slots[2 * k * rank..][..2 * k * count]
        };
        let lane = |i| if XYZ || i < count { i } else { 0 };
        let axes = if XYZ {
            s.splat_u32(0)
        } else {
            gather_u32(s, |i| u32::from(formats[lane(i)] >> 5))
        };
        let mut codes = [[[0; 3]; 8]; 2];
        for (i, &format) in formats.iter().enumerate() {
            let w = u32::from(format & 31);
            if !XYZ && w == 0 {
                // No cursor movement. UNORM16 codes use the identity segment range.
                for (j, code) in codes[0][i][..k].iter_mut().enumerate() {
                    let p = 2 * (k * i + j);
                    *code = u32::from(u16::from_le_bytes([slots[p], slots[p + 1]]));
                }
                codes[1][i] = codes[0][i];
            } else {
                let read = |cursor: &mut BitCursor<'_>| {
                    if XYZ {
                        cursor.read_narrow(w, (1 << w) - 1)
                    } else {
                        cursor.codes(w, k)
                    }
                };
                codes[0][i] = read(&mut self.cursors[0]);
                if !held {
                    codes[1][i] = read(&mut self.cursors[1]);
                } else if advance_right {
                    self.cursors[1].bit += k as u32 * w;
                }
            }
        }
        let inv = gather(s, |i| {
            let w = formats[lane(i)] & 31;
            if !XYZ && w == 0 {
                INV_65535
            } else {
                INV_MAX_TABLE[w as usize]
            }
        });
        let components = core::array::from_fn(|j| {
            let j = if k == 1 { 0 } else { j };
            let index = |i: usize| {
                let i = lane(i);
                // Tags 1, 2 and 3 omit X, Y and Z respectively.
                let drop = formats[i] >> 5;
                let skip = ROTATION && !XYZ && drop != 0 && usize::from(drop) <= j + 1;
                2 * stride * i + j + usize::from(skip)
            };
            let min = gather(s, |i| float(ranges, index(i)));
            let ext = gather(s, |i| float(ranges, index(i) + stride));
            let segment = |offset: usize| {
                if XYZ {
                    // W-dropped batches contain only quantized XYZ slots. Convert
                    // the bytes in parallel with the same multiplier as INV_255_LUT.
                    let bytes = gather_u32(s, |i| u32::from(slots[6 * i + offset]));
                    return s.mul(s.i32_to_f32(bytes), s.splat_f32(INV_255));
                }
                gather(s, |i| {
                    let i = lane(i);
                    if formats[i] & 31 == WIDTH_SEG_CONST {
                        if offset < k { 0.0 } else { 1.0 }
                    } else {
                        INV_255_LUT[slots[2 * k * i + offset] as usize]
                    }
                })
            };
            let (m, e) = if slots.is_empty() {
                (s.splat_f32(0.0), s.splat_f32(1.0))
            } else {
                (segment(j), segment(j + k))
            };
            core::array::from_fn(|endpoint: usize| {
                let u = gather_u32(s, |i| codes[endpoint][lane(i)][j]);
                let mut v = s.mul(s.i32_to_f32(u), inv);
                if !slots.is_empty() {
                    // Only the upper endpoint can exceed the interval by rounding.
                    v = s.min(s.add(s.mul(v, e), m), s.splat_f32(1.0));
                }
                s.add(s.mul(v, ext), min)
            })
        });
        Batch {
            count,
            joints,
            components,
            axes,
            held,
        }
    }

    #[inline(always)]
    fn decode_rotations<S: Simd, const VELOCITY: bool>(
        &mut self,
        s: S,
        interval: Interval,
        group: usize,
        tr: &mut [TrBlock8],
        vel: &mut [JointVelocity],
    ) {
        let codes = self.codes(group);
        let mut constants = codes & EVEN;
        let mut animated = (codes >> 1) & EVEN;
        let mut joints = [0; 8];
        while constants.count_ones() >= 2 {
            let count = (constants.count_ones() as usize).min(S::LANES);
            let rank = self.constant;
            self.constant += count;
            for dst in &mut joints[..count] {
                *dst = pop_joint(&mut constants);
            }
            let lane = |i| if i < count { i } else { 0 };
            let axes = gather_u32(s, |i| {
                let j = rank + lane(i);
                (u32::from(self.tags[j / 4]) >> (2 * (j % 4))) & 3
            });
            let values = &self.constants[12 * rank..][..12 * count];
            let kept = core::array::from_fn(|k| gather(s, |i| float(values, 3 * lane(i) + k)));
            store_rotations(
                s,
                tr,
                &joints[..count],
                math::simd_reconstruct(s, kept, axes),
            );
        }
        if constants != 0 {
            let j = pop_joint(&mut constants);
            let i = self.constant;
            self.constant += 1;
            let axis = DroppedAxis::from_u8((self.tags[i / 4] >> (2 * (i % 4))) & 3).unwrap();
            let v = constant_vec(&self.constants[12 * i..], 3);
            set_rotation(tr, j, math::quat_reconstruct_dropped(v.to_array(), axis));
        }
        if animated == 0 {
            return;
        }
        let steps = word(self.steps, group);
        while animated != 0 {
            if let Some(Batch {
                count,
                joints,
                components,
                axes,
                held,
            }) = self.batch::<S, true>(s, interval, steps, &mut animated)
            {
                let a = math::simd_reconstruct(s, components.map(|c| c[0]), axes);
                let q = if held || (!VELOCITY && interval.alpha == 0.0) {
                    a
                } else {
                    let b = math::simd_reconstruct(s, components.map(|c| c[1]), axes);
                    let mut omega = [Vec3::ZERO; 8];
                    let q = math::simd_decode_nlerp::<S, VELOCITY>(
                        s,
                        a,
                        b,
                        interval.alpha,
                        interval.dt,
                        &mut omega,
                    );
                    if VELOCITY {
                        for i in 0..count {
                            vel[joints[i]].angular = omega[i];
                        }
                    }
                    if interval.alpha == 0.0 { a } else { q }
                };
                store_rotations(s, tr, &joints[..count], q);
                continue;
            }
            let j = pop_joint(&mut animated);
            let pair = self.pair(interval, steps & (1 << j) != 0, true);
            let (q, omega) = pair.rotation::<VELOCITY>(interval);
            set_rotation(tr, j, q);
            if VELOCITY {
                vel[j].angular = omega;
            }
        }
    }
}

struct Decoder<'a> {
    rotations: Stream<'a>,
    translations: Option<Stream<'a>>,
    scales: Option<Stream<'a>>,
    interval: Interval<'a>,
}

impl<'a> Decoder<'a> {
    fn new(clip: &ClipView<'a>, interval: Interval<'a>) -> Self {
        let h = &clip.header;
        Self {
            rotations: Stream::new(clip, interval, 0),
            translations: (h.anim_trans_count != 0 || clip.const_trans_count != 0)
                .then(|| Stream::new(clip, interval, 1)),
            scales: (h.anim_scale_count != 0 || clip.const_scale_count != 0)
                .then(|| Stream::new(clip, interval, 2)),
            interval,
        }
    }
    // Keep the SIMD kernels out of generic writer loops.
    #[inline(never)]
    fn decode<const VELOCITY: bool>(
        &mut self,
        level: SimdLevel,
        group: usize,
        tr: &mut [TrBlock8],
        scale: &mut [Vec3; GROUP],
        vel: Option<&mut [JointVelocity; GROUP]>,
    ) {
        dispatch_simd(
            level,
            DecodeGroup::<VELOCITY> {
                decoder: self,
                group,
                tr,
                scale,
                vel,
            },
        );
    }
}

struct DecodeGroup<'a, 'b, const VELOCITY: bool> {
    decoder: &'a mut Decoder<'b>,
    group: usize,
    tr: &'a mut [TrBlock8],
    scale: &'a mut [Vec3; GROUP],
    vel: Option<&'a mut [JointVelocity; GROUP]>,
}

impl<const VELOCITY: bool> SimdDispatch for DecodeGroup<'_, '_, VELOCITY> {
    type Output = ();
    #[inline(always)]
    fn call<S: Simd>(self, simd: S) {
        let Self {
            decoder,
            group,
            tr,
            scale,
            vel,
        } = self;
        // Keep the full-group bound in the velocity kernel. Pose-only callers
        // pass None so the compiler can discard the scratch array entirely.
        let vel: &mut [JointVelocity] = if VELOCITY { vel.unwrap() } else { &mut [] };
        let interval = decoder.interval;
        decoder
            .rotations
            .decode_rotations::<S, VELOCITY>(simd, interval, group, tr, vel);
        if let Some(t) = &mut decoder.translations {
            t.vectors(simd, group, interval, |j, v, pair| {
                let b = &mut tr[j >> 3];
                let l = j & 7;
                b.tx[l] = v.x;
                b.ty[l] = v.y;
                b.tz[l] = v.z;
                if VELOCITY {
                    if let Some([a, b]) = pair {
                        vel[j].linear = linear_velocity(a, b, interval.dt);
                    }
                }
            });
        }
        if let Some(s) = &mut decoder.scales {
            s.vectors(simd, group, interval, |j, v, _| scale[j] = v);
        }
    }
}

impl Stream<'_> {
    #[inline(always)]
    fn vectors<S: Simd>(
        &mut self,
        s: S,
        group: usize,
        interval: Interval,
        mut store: impl FnMut(usize, Vec3, Option<[Vec3; 2]>),
    ) {
        let codes = self.codes(group);
        if codes == 0 {
            return;
        }
        let mut constants = codes & EVEN;
        while constants != 0 {
            let j = pop_joint(&mut constants);
            let v = constant_vec(&self.constants[4 * self.k * self.constant..], self.k);
            self.constant += 1;
            store(j, v, None);
        }
        let steps = word(self.steps, group);
        let mut animated = (codes >> 1) & EVEN;
        while animated != 0 {
            if let Some(Batch {
                count,
                joints,
                components,
                held,
                ..
            }) = self.batch::<S, false>(s, interval, steps, &mut animated)
            {
                let lanes = |v| {
                    let mut a = [0.0; 8];
                    s.store_f32s(v, &mut a);
                    a
                };
                let values = components.map(|[a, b]| {
                    let v = if held {
                        a
                    } else {
                        math::simd_lerp(s, a, b, s.splat_f32(interval.alpha))
                    };
                    [lanes(v), lanes(a), lanes(b)]
                });
                for (i, &j) in joints[..count].iter().enumerate() {
                    let get =
                        |k: usize| Vec3::new(values[0][k][i], values[1][k][i], values[2][k][i]);
                    store(j, get(0), (!held).then(|| [get(1), get(2)]));
                }
            } else {
                let j = pop_joint(&mut animated);
                let pair = self.pair(interval, steps & (1 << j) != 0, false);
                let [a, b] = pair.vectors(self.k);
                if pair.interpolate {
                    store(j, math::vec3_lerp(a, b, interval.alpha), Some([a, b]));
                } else {
                    store(j, a, None);
                }
            }
        }
    }
}

impl<'a> Interval<'a> {
    pub(crate) fn from_segments(
        header: &ClipHeader,
        pair: crate::ResolvedSamplePair,
        left: (&'a [u8], SegmentDesc),
        right: (&'a [u8], SegmentDesc),
        mode: SimdMode,
    ) -> Self {
        Self {
            bytes: [left.0, right.0],
            mode,
            left: Frame::new(left.1, pair.rank0),
            right: Frame::new(right.1, pair.rank1),
            same: pair.seg0 == pair.seg1,
            alpha: pair.alpha,
            dt: (f64::from(pair.frame_span) / header.sample_rate_f64()) as f32,
        }
    }
}

impl ClipView<'_> {
    #[inline]
    fn interval(&self, time: SampleTime) -> Result<Interval<'_>, SampleError> {
        let h = &self.header;
        let local = time.frame & (h.segment_capacity() - 1);
        // In a dense segment physical rank equals the logical frame. Leave
        // seams, clamping, wrapping and sparse masks to the general resolver.
        if !h.has_stripped_frames()
            && time.frame < h.logical_frames.saturating_sub(1)
            && local + 1 < h.segment_capacity()
        {
            let d = self.read_desc(self.sections[3].offset_words, time.frame >> h.segment_shift);
            return Ok(Interval {
                bytes: [self.bytes; 2],
                mode: SimdMode::Auto,
                left: Frame::new(d, local),
                right: Frame::new(d, local + 1),
                same: true,
                alpha: f32::from(time.fraction) * INV_65536,
                dt: (1.0 / h.sample_rate_f64()) as f32,
            });
        }
        self.resolve_interval(time)
    }

    fn resolve_interval(&self, time: SampleTime) -> Result<Interval<'_>, SampleError> {
        let segment = |s| self.read_desc(self.sections[3].offset_words, s);
        // Resolve only needs the resident mask. Reuse its descriptor for the
        // left endpoint instead of decoding the directory entry twice.
        let cached = core::cell::Cell::new(None);
        let pair = resolve_sample_pair(
            &self.header,
            |s| {
                let desc = segment(s);
                cached.set(Some((s, desc)));
                desc
            },
            time,
        )?;
        let desc = match cached.get() {
            Some((s, desc)) if s == pair.seg0 => desc,
            _ => segment(pair.seg0),
        };
        let right = if pair.seg0 == pair.seg1 {
            desc
        } else {
            segment(pair.seg1)
        };
        Ok(Interval::from_segments(
            &self.header,
            pair,
            (self.bytes, desc),
            (self.bytes, right),
            SimdMode::Auto,
        ))
    }
    // Random access starts at the nearest eight-track bit prefix. Only animated
    // channels need a layout, and only segment seams need a second prefix walk.
    #[inline(always)]
    fn locate_track(
        bytes: &[u8],
        frame: Frame,
        rank: usize,
        first: usize,
        prefix: usize,
        k: usize,
    ) -> (Encoding<'_>, u32) {
        let mut bit = word(
            bytes,
            frame.desc.prefix_words_offset as usize + prefix + rank / 8,
        );
        let start = frame.desc.format_words_offset as usize * 4 + first;
        for &format in &bytes[start + (rank & !7)..start + rank] {
            bit += track_bits(format, k);
        }
        let r = frame.desc.range_words_offset as usize * 4 + 6 * first + 2 * k * rank;
        let slot = if frame.desc.range_words_offset == 0 {
            &[][..]
        } else {
            &bytes[r..r + 2 * k]
        };
        (
            Encoding {
                format: bytes[start + rank],
                slot,
            },
            bit,
        )
    }

    // The usual random-access query needs only the rotation. Keep the two
    // endpoints together so they share the prefix, slot and physical range.
    #[inline(always)]
    fn joint_rotation(&self, interval: Interval, info: TrackInfo) -> Quat {
        if interval.same && !info.step && interval.alpha != 0.0 {
            let (enc, bit) =
                Self::locate_track(interval.bytes[0], interval.left, info.rank, 0, 0, 3);
            if enc.width() <= WIDTH_MAX_QUANT {
                let offset = self.sections[2].offset_words as usize * 4 + info.rank * 32;
                let mut cursors = [
                    BitCursor::new(interval.bytes[0], interval.left, bit),
                    BitCursor::new(interval.bytes[1], interval.right, bit),
                ];
                let kept = enc.values(&mut cursors, &self.bytes[offset..offset + 32], 3, true);
                let reconstruct =
                    |[x, y, z, _]: [f32; 4]| math::quat_reconstruct_dropped([x, y, z], enc.axis());
                return math::quat_nlerp(
                    reconstruct(kept[0]),
                    reconstruct(kept[1]),
                    interval.alpha,
                );
            }
        }
        self.joint_pair(interval, 0, info)
            .rotation::<false>(interval)
            .0
    }

    #[inline]
    fn joint_pair(&self, interval: Interval, channel: usize, info: TrackInfo) -> Pair {
        let (first, prefix, base) = layout(self, channel);
        let k = if channel == 2 {
            self.header.scale_components()
        } else {
            3
        };
        let rank = info.rank;
        let locate =
            |i: usize, frame| Self::locate_track(interval.bytes[i], frame, rank, first, prefix, k);
        let (a, i) = locate(0, interval.left);
        let (b, j) = if interval.same || info.step {
            (a, i)
        } else {
            locate(1, interval.right)
        };
        let left = BitCursor::new(interval.bytes[0], interval.left, i);
        let right = if info.step || interval.dt == 0.0 {
            left
        } else {
            BitCursor::new(interval.bytes[1], interval.right, j)
        };
        let range = base + rank * 8 * (k + usize::from(channel == 0));
        Pair::read(
            [a, b],
            &mut [left, right],
            &self.bytes[range..],
            k,
            channel == 0,
            interval,
            info.step,
        )
    }

    #[inline]
    pub(crate) fn decode_joint<'a>(
        &self,
        interval: impl FnOnce() -> Result<Interval<'a>, SampleError>,
        j: usize,
        rest: Option<Transform>,
    ) -> Result<Transform, SampleError> {
        use SubTrackClass::*;
        let default = TrackInfo {
            class: Default,
            rank: 0,
            step: false,
        };
        let h = &self.header;
        let r = if h.anim_rot_count == 0 && h.const_rot_count == 0 {
            default
        } else {
            self.rot_track_info(j)
        };
        let t = if h.anim_trans_count == 0 && self.const_trans_count == 0 {
            default
        } else {
            self.trans_track_info(j)
        };
        let s = if h.anim_scale_count == 0 && self.const_scale_count == 0 {
            default
        } else {
            self.scale_track_info(j)
        };
        let defaults = if h.default_pose_source == DefaultPoseSource::SkeletonBindPose
            && (r.class == Default || t.class == Default || s.class == Default)
        {
            rest.ok_or(SampleError::MissingRestPose)?
        } else {
            Transform::IDENTITY
        };
        if r.class == Animated && t.class == Default && s.class == Default {
            return Ok(Transform::new(
                defaults.translation,
                self.joint_rotation(interval()?, r),
                defaults.scale,
            ));
        }
        let tags = self.sections[1].offset_words as usize;
        let rotations = tags + (h.const_rot_count as usize).div_ceil(16);
        let translations = rotations + 3 * h.const_rot_count as usize;
        let scales = translations + 3 * self.const_trans_count as usize;
        let interval = if r.class == Animated || t.class == Animated || s.class == Animated {
            Some(interval()?)
        } else {
            None
        };
        let rotation = match r.class {
            Default => defaults.rotation,
            Constant => {
                let code = (self.word(tags + r.rank / 16) >> (2 * (r.rank % 16))) & 3;
                let kept = constant_vec(&self.bytes[4 * (rotations + 3 * r.rank)..], 3).to_array();
                math::quat_reconstruct_dropped(kept, DroppedAxis::from_u8(code as u8).unwrap())
            }
            Animated => {
                let t = interval.unwrap();
                self.joint_pair(t, 0, r).rotation::<false>(t).0
            }
        };
        let vector = |info: TrackInfo, channel, base: usize, k: usize, default| match info.class {
            Default => default,
            Constant => constant_vec(&self.bytes[4 * (base + k * info.rank)..], k),
            Animated => {
                let t = interval.unwrap();
                let pair = self.joint_pair(t, channel, info);
                let [a, b] = pair.vectors(k);
                if pair.interpolate {
                    math::vec3_lerp(a, b, t.alpha)
                } else {
                    a
                }
            }
        };
        Ok(Transform::new(
            vector(t, 1, translations, 3, defaults.translation),
            rotation,
            vector(s, 2, scales, h.scale_components(), defaults.scale),
        ))
    }

    /// Decode one clip joint using 32-joint ranks and 8-track bit prefixes.
    #[inline]
    pub fn sample_joint(
        &self,
        time: SampleTime,
        track_index: usize,
        default_transform: Option<Transform>,
    ) -> Result<Transform, SampleError> {
        if self.header.logical_frames == 0 {
            return Err(SampleError::EmptyClip);
        }
        let len = self.header.joint_count as usize;
        if track_index >= len {
            return Err(SampleError::TrackOutOfBounds {
                index: track_index,
                len,
            });
        }
        self.decode_joint(|| self.interval(time), track_index, default_transform)
    }
    // Centralize mapping so all sinks see the same target indices and missing joints.
    fn prepare_binding<'b>(
        &self,
        binding: ClipBindingRef<'b>,
        rest: Option<LocalPoseRef<'_>>,
        mut missing: impl FnMut(usize, Transform) -> Result<(), SampleError>,
    ) -> Result<Option<&'b [u16]>, SampleError> {
        let n = self.header.joint_count as usize;
        let target = target_count(binding);
        if target > MAX_JOINTS || rest.is_some_and(|r| r.joint_count() != target) {
            return Err(SampleError::IncompatibleBinding);
        }
        match binding {
            ClipBindingRef::Identity { joint_count } => {
                if joint_count != n {
                    return Err(SampleError::IncompatibleBinding);
                }
                Ok(None)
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
                            missing(j, fill)?;
                        }
                    }
                    Ok(())
                })?;
                Ok(Some(track_to_joint))
            }
        }
    }
    fn defaults<'a>(
        &self,
        rest: Option<LocalPoseRef<'a>>,
    ) -> Result<Option<LocalPoseRef<'a>>, SampleError> {
        let h = &self.header;
        if h.default_pose_source != DefaultPoseSource::SkeletonBindPose {
            return Ok(None);
        }
        if rest.is_none()
            && (h.anim_rot_count + h.const_rot_count < h.joint_count
                || h.anim_trans_count + self.const_trans_count < h.joint_count
                || h.anim_scale_count + self.const_scale_count < h.joint_count)
        {
            return Err(SampleError::MissingRestPose);
        }
        Ok(rest)
    }

    // Writer and mapped bindings retain one callback per joint in clip order.
    pub(crate) fn sample_into<const VELOCITY: bool>(
        &self,
        interval: Interval,
        binding: ClipBindingRef<'_>,
        rest: Option<LocalPoseRef<'_>>,
        mut emit: impl FnMut(usize, Transform, JointVelocity) -> Result<(), SampleError>,
    ) -> Result<(), SampleError> {
        let map = self.prepare_binding(binding, rest, |j, t| emit(j, t, JointVelocity::ZERO))?;
        let rest = self.defaults(rest)?;
        let n = self.header.joint_count as usize;
        let mut decoder = Decoder::new(self, interval);
        let level = SimdLevel::resolve(interval.mode);
        let mut tr = [TrBlock8::IDENTITY; GROUP / 8];
        let mut scale = [Vec3::ONE; GROUP];
        for group in 0..n.div_ceil(GROUP) {
            let start = group * GROUP;
            let len = (n - start).min(GROUP);
            let target = |i: usize| map.map_or(start + i, |m| m[start + i] as usize);
            let mut vel = [JointVelocity::ZERO; GROUP];
            // A rigid clip never overwrites the unit defaults. Non-unit rest
            // scales, if present, are copied for every active lane below.
            if group != 0 && decoder.scales.is_some() {
                scale.fill(Vec3::ONE);
            }
            if let Some(r) = rest {
                if map.is_none() {
                    let count = len.div_ceil(8);
                    tr[..count].copy_from_slice(&r.tr[start / 8..][..count]);
                } else {
                    for i in 0..len {
                        let j = target(i);
                        set_rotation(&mut tr, i, r.rotation(j));
                        let v = r.translation(j);
                        let b = &mut tr[i >> 3];
                        let l = i & 7;
                        b.tx[l] = v.x;
                        b.ty[l] = v.y;
                        b.tz[l] = v.z;
                    }
                }
                if !r.all_scales_unit() {
                    for (i, v) in scale[..len].iter_mut().enumerate() {
                        *v = r.scale(target(i));
                    }
                }
            } else {
                tr.fill(TrBlock8::IDENTITY);
            }
            decoder.decode::<VELOCITY>(
                level,
                group,
                &mut tr,
                &mut scale,
                VELOCITY.then_some(&mut vel),
            );
            let pose = LocalPoseRef {
                joint_count: len,
                tr: &tr,
                scale: None,
                all_scales_unit: true,
            };
            if map.is_none()
                && !VELOCITY
                && decoder.scales.is_none()
                && rest.is_none_or(|r| r.all_scales_unit())
            {
                for i in 0..len {
                    emit(start + i, pose.transform(i), JointVelocity::ZERO)?;
                }
                continue;
            }
            for i in 0..len {
                if VELOCITY {
                    check_velocity(vel[i])?;
                }
                emit(
                    target(i),
                    Transform::new(pose.translation(i), pose.rotation(i), scale[i]),
                    if VELOCITY {
                        vel[i]
                    } else {
                        JointVelocity::ZERO
                    },
                )?;
            }
        }
        Ok(())
    }
    pub(crate) fn write_pose<const VELOCITY: bool>(
        &self,
        interval: Result<Interval<'_>, SampleError>,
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
        let interval = interval?;
        let mut unit = true;
        if let ClipBindingRef::Mapped { missing_policy, .. } = binding {
            let preserve = missing_policy == MissingJointPolicy::Preserve
                && expected > self.header.joint_count as usize;
            unit = !preserve || out.all_scales_unit();
            self.sample_into::<VELOCITY>(interval, binding, rest, |j, t, v| {
                unit &= t.scale == Vec3::ONE;
                if !out.set_transform(j, t) {
                    return Err(SampleError::MissingScaleStorage);
                }
                velocity(j, v);
                Ok(())
            })?;
        } else {
            if expected != self.header.joint_count as usize
                || rest.is_some_and(|r| r.joint_count() != expected)
            {
                return Err(SampleError::IncompatibleBinding);
            }
            let rest = self.defaults(rest)?;
            if let Some(r) = rest {
                out.tr.copy_from_slice(r.tr);
            } else {
                out.tr.fill(TrBlock8::IDENTITY);
            }
            let mut decoder = Decoder::new(self, interval);
            let level = SimdLevel::resolve(interval.mode);
            let scaled = rest.filter(|r| !r.all_scales_unit());
            let scales = scaled.is_some() || decoder.scales.is_some();
            let mut scale = [Vec3::ONE; GROUP];
            for group in 0..expected.div_ceil(GROUP) {
                let start = group * GROUP;
                let len = (expected - start).min(GROUP);
                let mut vel = [JointVelocity::ZERO; GROUP];
                if group != 0 && scales {
                    scale.fill(Vec3::ONE);
                }
                if let Some(r) = scaled {
                    for (i, v) in scale[..len].iter_mut().enumerate() {
                        *v = r.scale(start + i);
                    }
                }
                decoder.decode::<VELOCITY>(
                    level,
                    group,
                    &mut out.tr[start / 8..],
                    &mut scale,
                    VELOCITY.then_some(&mut vel),
                );
                if scales || VELOCITY {
                    for i in 0..len {
                        if VELOCITY {
                            check_velocity(vel[i])?;
                        }
                        if scales {
                            unit &= scale[i] == Vec3::ONE;
                            if !out.set_scale(start + i, scale[i]) {
                                return Err(SampleError::MissingScaleStorage);
                            }
                        }
                        if VELOCITY {
                            velocity(start + i, vel[i]);
                        }
                    }
                }
            }
        }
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
        self.write_pose::<false>(self.interval(time), binding, rest_pose, out, |_, _| {})
    }
    /// Write each target joint through a monomorphized or dynamically dispatched output sink.
    pub fn sample_pose_writer<W: PoseWriter + ?Sized>(
        &self,
        time: SampleTime,
        binding: ClipBindingRef<'_>,
        rest_pose: Option<LocalPoseRef<'_>>,
        writer: &mut W,
    ) -> Result<(), SampleError> {
        check_pose_writer_len(writer, target_count(binding))?;
        self.sample_into::<false>(self.interval(time)?, binding, rest_pose, |j, t, _| {
            writer.try_write_transform(j, t)
        })
    }
    /// Write each target joint and its analytic parent-frame velocity in a single decode pass.
    pub fn sample_pose_writer_with_velocity<W: PoseWriter + ?Sized, V: VelocityWriter + ?Sized>(
        &self,
        time: SampleTime,
        binding: ClipBindingRef<'_>,
        rest_pose: Option<LocalPoseRef<'_>>,
        writer: &mut W,
        velocities: &mut V,
    ) -> Result<(), SampleError> {
        let expected = target_count(binding);
        check_pose_writer_len(writer, expected)?;
        check_velocity_len(velocities, expected)?;
        self.sample_into::<true>(self.interval(time)?, binding, rest_pose, |j, t, v| {
            writer.try_write_transform(j, t)?;
            velocities.write_velocity(j, v);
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
        self.write_pose::<true>(self.interval(time), binding, rest_pose, out, |j, v| {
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
        let _ = self.defaults(rest_pose)?;
        let map = self.prepare_binding(binding, rest_pose, |j, _| {
            velocities.write_velocity(j, JointVelocity::ZERO);
            Ok(())
        })?;
        for i in 0..self.header.joint_count as usize {
            let j = map.map_or(i, |m| m[i] as usize);
            let default = rest_pose.map(|r| r.transform(j));
            let mut velocity = JointVelocity::ZERO;
            if dt > 0.0 && self.header.logical_frames > 1 {
                let x = self.decode_joint(|| Ok(left), i, default)?;
                let y = self.decode_joint(|| Ok(right), i, default)?;
                if !self.trans_track_info(i).step {
                    velocity.linear = linear_velocity(x.translation, y.translation, dt);
                }
                let r = self.rot_track_info(i);
                if r.class == SubTrackClass::Animated && !r.step {
                    let q = self.decode_joint(|| Ok(center), i, default)?.rotation;
                    let align = |v: Quat| if math::quat_dot(q, v) < 0.0 { -v } else { v };
                    let dq = align(y.rotation) - align(x.rotation);
                    let omega = math::quat_mul(dq, q.conjugate());
                    velocity.angular = Vec3::new(omega.x, omega.y, omega.z) * (2.0 / dt);
                }
            }
            check_velocity(velocity)?;
            velocities.write_velocity(j, velocity);
        }
        Ok(())
    }
}

pub(crate) fn target_count(binding: ClipBindingRef<'_>) -> usize {
    match binding {
        ClipBindingRef::Identity { joint_count } => joint_count,
        ClipBindingRef::Mapped {
            target_joint_count, ..
        } => target_joint_count,
    }
}

pub(crate) fn check_pose_writer_len(
    writer: &(impl PoseWriter + ?Sized),
    expected: usize,
) -> Result<(), SampleError> {
    if let Some(actual) = writer.expected_len() {
        if actual != expected {
            return Err(SampleError::LengthMismatch { expected, actual });
        }
    }
    Ok(())
}

pub(crate) fn check_velocity_len(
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_tables_match_wire_arithmetic() {
        for (i, v) in INV_255_LUT.iter().enumerate() {
            assert_eq!(v.to_bits(), (i as f32 * INV_255).to_bits());
        }
        for format in 0..=127 {
            for (rotation, k) in [(true, 3), (false, 3), (false, 1)] {
                if let Some(expected) = format_byte_bits(format, rotation, k, true) {
                    assert_eq!(track_bits(format, k as usize), expected);
                }
            }
        }
    }

    #[test]
    fn triples_match_word_reader_at_every_offset_and_width() {
        let data: [u8; 33] = core::array::from_fn(|i| (i * 173 + 91) as u8);
        for bit in 0..32 {
            for width in 1..=u32::from(WIDTH_MAX_QUANT) {
                let end = bit + 3 * width;
                let bytes = &data[1..][..end.div_ceil(32) as usize * 4];
                let expected = core::array::from_fn(|i| {
                    read_lsb_bits(bytes, 0, end, bit + i as u32 * width, width).unwrap()
                });
                // A rebased cursor may see nonzero bytes from later frames.
                // The suffix must not change even the last code of this frame.
                for backing in [bytes, &data[1..]] {
                    let mut cursor = BitCursor {
                        bytes: &backing[(bit / 8) as usize..],
                        bit: bit & 7,
                    };
                    assert_eq!(cursor.read_3(width), expected);
                    assert_eq!(cursor.bit, end - (bit & !7));
                }
            }
        }
    }

    const MIXED_JOINTS: usize = 13;

    // Two raw escapes followed by eleven tracks: a mixed batch of UNORM16
    // constants and 8-bit codes, a full XYZ batch, and a three-lane tail.
    fn mixed_width_clip() -> impl AsRef<[u8]> {
        const N: usize = MIXED_JOINTS;
        const RANGES: usize = FRONT_MATTER_WORDS + 9;
        const DIR: usize = RANGES + 8 * N;
        const POOL: usize = DIR + 2 * SEGMENT_DESC_WORDS;
        const WORDS: usize = (POOL + 52).next_multiple_of(4);
        let mut words = [0u32; WORDS];
        words[..11].copy_from_slice(&[
            MAGIC,
            1 << 16,
            WORDS as u32,
            required_features::HAS_STRIPPED_FRAMES,
            0,
            N as u32,
            32,
            30,
            1,
            2,
            4,
        ]);
        words[13] = N as u32;
        words[16..26].copy_from_slice(&[
            FRONT_MATTER_WORDS as u32,
            9,
            0,
            0,
            RANGES as u32,
            8 * N as u32,
            DIR as u32,
            16,
            POOL as u32,
            52,
        ]);
        words[FRONT_MATTER_WORDS] = 0x02aa_aaaa;
        for (i, range) in words[RANGES..DIR].chunks_exact_mut(8).enumerate() {
            range[4..].fill(0.5f32.to_bits());
            if i == 2 || i == 3 {
                // Negative and exactly zero residuals beside ordinary lanes.
                range[0] = 1.0f32.to_bits();
                range[4..].fill(0);
                if i == 2 {
                    range[1] = 0.25f32.to_bits();
                }
            }
        }
        // Both sparse segments reuse the same two resident frames. The first
        // seven words are raw floats, followed by eight packed XYZ triples.
        let p = POOL as u32;
        for d in words[DIR..POOL].chunks_exact_mut(8) {
            d.copy_from_slice(&[16, 0x8001, 416, p, p + 4, p + 24, p + 26, 832]);
        }
        words[POOL + 25] = 320;
        for (i, frame) in words[POOL + 26..POOL + 52].chunks_exact_mut(13).enumerate() {
            frame[..7].copy_from_slice(&[0.0f32, 0.0, 0.0, 1.0, -0.0, 0.2, 0.3].map(f32::to_bits));
            frame[7..].fill(if i == 0 { 0x0102_0304 } else { 0xffaa_bbcc });
        }
        let mut data = [0u8; WORDS * 4];
        for (dst, w) in data.chunks_exact_mut(4).zip(words) {
            dst.copy_from_slice(&w.to_le_bytes());
        }
        for i in 0..N {
            let format = match i {
                0 => WIDTH_QUAT_F32,
                1 => WIDTH_RAW,
                3 | 5 | 12 => WIDTH_SEG_CONST,
                _ => 8,
            };
            data[4 * POOL + i] = format | if i == 4 || i == 11 { 2 << 5 } else { 0 };
            let slot = 4 * (POOL + 4) + 6 * i;
            if format == WIDTH_SEG_CONST {
                data[slot..slot + 6].copy_from_slice(&[1, 2, 3, 4, 255, 255]);
            } else if format == 8 {
                data[slot..slot + 6].copy_from_slice(&[0, 1, 2, 255, 254, 253]);
            }
        }
        let hash = compute_content_hash(&data);
        data[60..64].copy_from_slice(&hash.to_le_bytes());
        data
    }

    #[test]
    fn mixed_width_sinks_match_scalar4() {
        const N: usize = MIXED_JOINTS;
        let data = mixed_width_clip();
        let clip = ClipView::parse(data.as_ref()).unwrap();
        let binding = ClipBindingRef::Identity { joint_count: N };
        let bits = |t: Transform| {
            (
                t.translation.to_array().map(f32::to_bits),
                t.rotation.to_array().map(f32::to_bits),
                t.scale.to_array().map(f32::to_bits),
            )
        };
        for (frame, fraction) in [
            (0, 0),
            (7, 12345),
            (15, 0),
            (15, 12345),
            (21, 12345),
            (31, 0),
        ] {
            let time = SampleTime::new(frame, fraction);
            let mut tr = [TrBlock8::IDENTITY; 2];
            let mut reference = [JointVelocity::ZERO; GROUP];
            Decoder::new(&clip, clip.interval(time).unwrap()).decode::<true>(
                SimdLevel::Scalar4,
                0,
                &mut tr,
                &mut [Vec3::ONE; GROUP],
                Some(&mut reference),
            );
            let scalar = LocalPoseRef::try_new(N, &tr, None, true).unwrap();
            let mut out = [[TrBlock8::ZERO; 2]; 3];
            let [pose, writer, velocity] = &mut out;
            let mut velocities = [JointVelocity::ZERO; N];
            clip.sample_pose(
                time,
                binding,
                None,
                &mut LocalPoseMut::try_new(N, pose, None).unwrap(),
            )
            .unwrap();
            clip.sample_pose_writer(
                time,
                binding,
                None,
                &mut LocalPoseMut::try_new(N, writer, None).unwrap(),
            )
            .unwrap();
            clip.sample_with_velocity(
                time,
                binding,
                None,
                &mut LocalPoseMut::try_new(N, velocity, None).unwrap(),
                &mut velocities[..],
            )
            .unwrap();
            for i in 0..N {
                let expected = bits(scalar.transform(i));
                assert_eq!(bits(clip.sample_joint(time, i, None).unwrap()), expected);
                for blocks in &out {
                    let view = LocalPoseRef::try_new(N, blocks, None, true).unwrap();
                    assert_eq!(bits(view.transform(i)), expected);
                }
                let vbits = |v: JointVelocity| {
                    [v.linear, v.angular].map(|x| x.to_array().map(f32::to_bits))
                };
                assert_eq!(vbits(velocities[i]), vbits(reference[i]));
            }
        }
    }

    #[test]
    fn mixed_axes_and_velocity_match_scalar_bits() {
        struct Check;
        impl SimdDispatch for Check {
            type Output = ();
            #[inline(always)]
            fn call<S: Simd>(self, s: S) {
                // Include signed zeros, negative residuals, opposite hemispheres
                // and a finite input whose sum of squares overflows.
                let left = [
                    [-0.0, 0.2, 0.3],
                    [0.9, -0.5, 0.3],
                    [0.2, 0.7, -0.1],
                    [1e30, 0.0, -1e30],
                ];
                let right = [
                    [0.2, 0.5, -0.4],
                    [-0.9, 0.5, -0.3],
                    [0.8, -0.3, 0.1],
                    [0.2, -0.9, 0.3],
                ];
                let axes = gather_u32(s, |i| (i % 4) as u32);
                let reconstruct = |v: [[f32; 3]; 4]| {
                    math::simd_reconstruct(
                        s,
                        core::array::from_fn(|k| gather(s, |i| v[i % 4][k])),
                        axes,
                    )
                };
                let edge = [
                    [-0.0, 0.2, 0.3],
                    [1.0, 0.0, 0.0],
                    [f32::NAN, 0.0, 0.0],
                    [0.8, 0.9, 0.0],
                ];
                for input in [edge, [[-0.0, 0.2, 0.3]; 4]] {
                    let wide = reconstruct(input);
                    let mut lanes = [[0.0; 8]; 4];
                    for (dst, v) in lanes.iter_mut().zip(wide) {
                        s.store_f32s(v, dst);
                    }
                    for i in 0..S::LANES {
                        let axis = DroppedAxis::from_u8((i % 4) as u8).unwrap();
                        let q = math::quat_reconstruct_dropped(input[i % 4], axis);
                        assert_eq!(
                            lanes.map(|v| v[i].to_bits()),
                            q.to_array().map(f32::to_bits)
                        );
                    }
                }
                let a = reconstruct(left);
                let b = reconstruct(right);
                for alpha in [0.0, 0.125, 0.5, 0.99999] {
                    let mut angular = [Vec3::ZERO; 8];
                    let dt = 1.0 / 30.0;
                    let q = math::simd_decode_nlerp::<S, true>(s, a, b, alpha, dt, &mut angular);
                    let mut tr = [TrBlock8::IDENTITY];
                    store_rotations(s, &mut tr, &[0, 1, 2, 3, 4, 5, 6, 7][..S::LANES], q);
                    let pose = LocalPoseRef::try_new(S::LANES, &tr, None, true).unwrap();
                    for (i, omega) in angular[..S::LANES].iter().enumerate() {
                        let axis = DroppedAxis::from_u8((i % 4) as u8).unwrap();
                        let a = math::quat_reconstruct_dropped(left[i % 4], axis);
                        let b = math::quat_reconstruct_dropped(right[i % 4], axis);
                        let (q, v) = math::quat_nlerp_with_angular_velocity(a, b, alpha, dt);
                        assert_eq!(
                            q.to_array().map(f32::to_bits),
                            pose.rotation(i).to_array().map(f32::to_bits)
                        );
                        assert_eq!(
                            v.to_array().map(f32::to_bits),
                            omega.to_array().map(f32::to_bits)
                        );
                    }
                }
            }
        }
        for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
            dispatch_simd(SimdLevel::resolve(mode), Check);
        }
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn pose_writer_enforces_length_scale_storage_and_zero_padding() {
        use crate::LocalPose;
        let data = mixed_width_clip();
        let clip = ClipView::parse(data.as_ref()).unwrap();
        let binding = ClipBindingRef::Identity {
            joint_count: MIXED_JOINTS,
        };
        let t = SampleTime::new(7, 12345);

        // Short [Transform] slice must fail with LengthMismatch rather than truncating silently.
        let mut short_aos = [Transform::IDENTITY; MIXED_JOINTS - 1];
        assert_eq!(
            clip.sample_pose_writer(t, binding, None, &mut short_aos[..]),
            Err(SampleError::LengthMismatch {
                expected: MIXED_JOINTS,
                actual: MIXED_JOINTS - 1,
            })
        );

        // Short LocalPoseMut must also fail with LengthMismatch.
        let mut short_pose = LocalPose::identity(MIXED_JOINTS - 1, false);
        assert_eq!(
            clip.sample_pose_writer(t, binding, None, &mut short_pose.as_mut()),
            Err(SampleError::LengthMismatch {
                expected: MIXED_JOINTS,
                actual: MIXED_JOINTS - 1,
            })
        );

        // Single-pass sample_pose_writer_with_velocity matches sample_with_velocity bit-for-bit.
        let mut aos = [Transform::IDENTITY; MIXED_JOINTS];
        let mut vel_aos = [JointVelocity::ZERO; MIXED_JOINTS];
        clip.sample_pose_writer_with_velocity(t, binding, None, &mut aos[..], &mut vel_aos[..])
            .unwrap();
        let mut soa = LocalPose::identity(MIXED_JOINTS, false);
        let mut vel_soa = [JointVelocity::ZERO; MIXED_JOINTS];
        clip.sample_with_velocity(t, binding, None, &mut soa.as_mut(), &mut vel_soa[..])
            .unwrap();
        for j in 0..MIXED_JOINTS {
            assert_eq!(aos[j], soa.as_ref().transform(j));
            assert_eq!(vel_aos[j], vel_soa[j]);
        }

        // LocalPoseMut::try_write_transform rejects non-unit scale when scale storage is absent.
        let mut no_scale = LocalPose::identity(1, false);
        let scaled = Transform::new(Vec3::ZERO, Quat::IDENTITY, Vec3::splat(2.0));
        assert_eq!(
            no_scale.as_mut().try_write_transform(0, scaled),
            Err(SampleError::MissingScaleStorage)
        );

        // decode_joint fast path must zero _pad0/_pad1 even if caller supplies NaN padding.
        let mut dirty_default = Transform::IDENTITY;
        dirty_default._pad0 = f32::NAN;
        dirty_default._pad1 = 42.0;
        let sampled = clip.sample_joint(t, 2, Some(dirty_default)).unwrap();
        assert_eq!(sampled._pad0.to_bits(), 0);
        assert_eq!(sampled._pad1.to_bits(), 0);
    }
}
