//! Physical-axis clip ranges, exact runtime containment and per-segment codes.
use super::*;
use math::sanitize_zero_subnormal as clean;
use prepose::format::{
    self, DroppedAxis as Axis, SubTrackClass as Class, WIDTH_MAX_QUANT, WIDTH_QUAT_F32, WIDTH_RAW,
};

pub(crate) fn widths(multi: bool, rotation: bool) -> impl Iterator<Item = u8> {
    (u8::from(!multi)..=WIDTH_MAX_QUANT)
        .chain([WIDTH_RAW])
        .chain(rotation.then_some(WIDTH_QUAT_F32))
}
fn drop_axis(values: &[Value]) -> Axis {
    let mut best = Axis::W;
    let mut largest = -1.;
    for axis in [Axis::W, Axis::X, Axis::Y, Axis::Z] {
        let min = values
            .iter()
            .map(|v| v[axis.xyzw_index()].abs())
            .fold(f32::INFINITY, f32::min);
        if min > largest {
            best = axis;
            largest = min;
        }
    }
    best
}
fn kept(v: Value, axis: Axis) -> Value {
    let [a, b, c] = math::quat_drop_canonical(Quat::from_array(v), axis);
    [a, b, c, 0.]
}
pub(crate) fn constant(values: &[Value], kind: usize) -> (Value, Axis, Value) {
    let mut midpoint = [0.; 4];
    for i in 0..4 {
        let lo = values.iter().map(|v| v[i]).fold(f32::INFINITY, f32::min);
        let hi = values
            .iter()
            .map(|v| v[i])
            .fold(f32::NEG_INFINITY, f32::max);
        midpoint[i] = clean(math::lerp_f32(lo, hi, 0.5));
    }
    if kind != R {
        return (midpoint, Axis::W, midpoint);
    }
    let q =
        math::quat_safe_norm(Quat::from_array(midpoint), Quat::from_array(values[0])).to_array();
    let axis = drop_axis(&[q]);
    let stored = kept(q, axis).map(clean);
    let decoded = math::quat_reconstruct_dropped([stored[0], stored[1], stored[2]], axis);
    (stored, axis, decoded.to_array())
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Range {
    pub min: f32,
    pub extent: f32,
}
impl Range {
    fn containing(lo: f32, hi: f32) -> Option<Self> {
        if lo > hi {
            return Some(Self::default());
        }
        let mut extent = hi - lo;
        if extent > 0. {
            extent = extent.max(format::SUBNORMAL_CUTOFF);
        }
        while math::remap_clip_f32(1., lo, extent) < hi {
            extent = f32::from_bits(extent.to_bits() + 1);
        }
        if !math::remap_clip_f32(1., lo, extent).is_finite() {
            return None;
        }
        Some(Self { min: lo, extent })
    }
    fn norm(self, x: f32) -> f64 {
        if self.extent == 0. {
            0.
        } else {
            ((x as f64 - self.min as f64) / self.extent as f64).clamp(0., 1.)
        }
    }
    fn decode(self, x: f32) -> f32 {
        math::remap_clip_f32(x, self.min, self.extent)
    }
    fn outward(self, lo: f32, hi: f32) -> (u8, u8) {
        let l = self.norm(lo);
        let h = self.norm(hi);
        let mut min = (l * 255.).floor() as u8;
        let mut end = (h * 255.).ceil() as u8;
        while min > 0 {
            let x = math::remap_segment_u8(0., min, end - min);
            if x as f64 <= l && self.decode(x) <= lo {
                break;
            }
            min -= 1;
        }
        loop {
            let x = math::remap_segment_u8(1., min, end - min);
            if x as f64 >= h && self.decode(x) >= hi {
                break;
            }
            if end < 255 {
                end += 1
            } else if min > 0 {
                min -= 1
            } else {
                break;
            }
        }
        (min, end - min)
    }
}

pub(crate) struct Track {
    pub kind: usize,
    pub k: usize,
    pub class: Class,
    pub values: Vec<Value>,
    pub stored: Value,
    pub axis: Axis,
    pub ranges: [Range; 4],
    axes: Vec<Axis>,
    raw_only: bool,
}
impl Track {
    pub fn new(kind: usize, k: usize, values: Vec<Value>) -> Self {
        Self {
            kind,
            k,
            values,
            class: Class::Default,
            stored: [0.; 4],
            axis: Axis::W,
            ranges: [Range::default(); 4],
            axes: vec![],
            raw_only: false,
        }
    }
    pub fn animate(&mut self, src: &SourceClip) {
        self.class = Class::Animated;
        let mut lo = [f32::INFINITY; 4];
        let mut hi = [f32::NEG_INFINITY; 4];
        for i in 0..src.segments() {
            let values = &self.values[src.span(i)];
            let axis = if self.kind == R {
                drop_axis(values)
            } else {
                Axis::W
            };
            self.axes.push(axis);
            for &v in values {
                let v = if self.kind == R { kept(v, axis) } else { v };
                for (c, &a) in axis.kept_xyzw_indices()[..self.k].iter().enumerate() {
                    let x = clean(v[c]);
                    lo[a] = lo[a].min(x);
                    hi[a] = hi[a].max(x);
                }
            }
        }
        for a in 0..4 {
            if let Some(range) = Range::containing(lo[a], hi[a]) {
                self.ranges[a] = range;
            } else {
                self.raw_only = true;
            }
        }
    }
    pub fn segment(&self, src: &SourceClip, i: usize) -> Segment<'_> {
        let axis = self.axes[i];
        let values = &self.values[src.span(i)];
        let ranges = axis.kept_xyzw_indices().map(|a| self.ranges[a]);
        let samples: Vec<_> = values
            .iter()
            .map(|&v| if self.kind == R { kept(v, axis) } else { v })
            .map(|v| v.map(clean))
            .collect();
        let multi = src.segments() > 1;
        let mut slots = [0; 6];
        let mut constants = [0; 6];
        if multi && !self.raw_only {
            for c in 0..self.k {
                let lo = samples.iter().map(|v| v[c]).fold(f32::INFINITY, f32::min);
                let hi = samples
                    .iter()
                    .map(|v| v[c])
                    .fold(f32::NEG_INFINITY, f32::max);
                (slots[c], slots[c + self.k]) = ranges[c].outward(lo, hi);
                let code = quant((ranges[c].norm(lo) + ranges[c].norm(hi)) * 0.5, 16) as u16;
                constants[c * 2..c * 2 + 2].copy_from_slice(&code.to_le_bytes());
            }
        }
        Segment {
            track: self,
            start: i << src.shift,
            axis,
            multi,
            ranges,
            samples,
            slots,
            constants,
        }
    }
}
fn quant(x: f64, w: u8) -> u32 {
    (x.clamp(0., 1.) * ((1u32 << w) - 1) as f64).round_ties_even() as u32
}

#[derive(Default)]
pub(crate) struct Encoded {
    pub fmt: u8,
    pub bits: u32,
    pub slot: [u8; 6],
    pub codes: Vec<[u32; 4]>,
}
pub(crate) struct Segment<'a> {
    track: &'a Track,
    start: usize,
    axis: Axis,
    multi: bool,
    ranges: [Range; 3],
    samples: Vec<Value>,
    slots: [u8; 6],
    constants: [u8; 6],
}
impl Segment<'_> {
    pub fn widths(&self) -> impl Iterator<Item = u8> {
        widths(self.multi, self.track.kind == R)
            .filter(|&w| !self.track.raw_only || w >= WIDTH_QUAT_F32)
    }
    pub fn bits(&self, w: u8) -> u32 {
        format::format_byte_bits(w, self.track.kind == R, self.track.k as u32, self.multi).unwrap()
    }
    /// Reuse the losing probes' storage across all joints in a segment.
    pub fn encode_into(&self, w: u8, out: &mut Encoded, decoded: &mut Vec<Value>) {
        let k = self.track.k;
        let rotation = self.track.kind == R;
        let fmt = format::encode_format_byte(
            w,
            if w == WIDTH_QUAT_F32 {
                0
            } else {
                self.axis as u8
            },
        );
        out.fmt = fmt;
        out.bits = self.bits(w);
        let slot = match w {
            0 => self.constants,
            1..=WIDTH_MAX_QUANT => self.slots,
            _ => [0; 6],
        };
        out.slot = slot;
        out.codes.clear();
        out.codes.reserve(self.samples.len());
        decoded.clear();
        decoded.reserve(self.samples.len());
        for (f, &sample) in self.samples.iter().enumerate() {
            let mut code = [0; 4];
            let mut result = [0.; 4];
            if w == WIDTH_QUAT_F32 {
                result = self.track.values[self.start + f].map(clean);
                code = result.map(f32::to_bits);
                result = math::quat_safe_norm(Quat::from_array(result), Quat::IDENTITY).to_array();
            } else {
                for c in 0..k {
                    let range = self.ranges[c];
                    result[c] = match w {
                        0 => range.decode(math::dequantize_unorm16(u16::from_le_bytes([
                            slot[2 * c],
                            slot[2 * c + 1],
                        ]))),
                        WIDTH_RAW => {
                            code[c] = sample[c].to_bits();
                            sample[c]
                        }
                        _ => {
                            let mut x = range.norm(sample[c]);
                            if self.multi {
                                x = if slot[c + k] == 0 {
                                    0.
                                } else {
                                    (x * 255. - slot[c] as f64) / slot[c + k] as f64
                                };
                            }
                            code[c] = quant(x, w);
                            let mut norm = math::dequantize_unorm(code[c], w);
                            if self.multi {
                                norm = math::remap_segment_u8(norm, slot[c], slot[c + k]);
                            }
                            range.decode(norm)
                        }
                    };
                }
                if rotation {
                    result = math::quat_reconstruct_dropped(
                        [result[0], result[1], result[2]],
                        self.axis,
                    )
                    .to_array();
                }
                if self.track.kind == S && k == 1 {
                    result = [result[0], result[0], result[0], 0.];
                }
            }
            out.codes.push(code);
            decoded.push(result);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn full_quat_codes_keep_sign_but_candidates_are_normalized() {
        let cfg = CookConfig::default();
        let raw = RawClip {
            duration_sec: Some(0.),
            ..Default::default()
        };
        let src = preprocess::prepare(&RawSkeleton::default(), &raw, &cfg).unwrap();
        let q = [-0.99999994, 0., 0., 0.];
        let mut tr = Track::new(R, 3, vec![q]);
        tr.animate(&src);
        let mut encoded = Encoded::default();
        let mut decoded = Vec::new();
        tr.segment(&src, 0)
            .encode_into(WIDTH_QUAT_F32, &mut encoded, &mut decoded);
        assert_eq!(encoded.codes[0], q.map(f32::to_bits));
        assert_eq!(decoded[0], [-1., 0., 0., 0.]);
    }
    #[test]
    fn unorm8_outward_contains_grid_boundaries_and_signed_ranges() {
        for (low, high) in [(-17.219, 0.007), (0., 1.), (-0.99, 0.97), (1e-28, 3e-28)] {
            let r = Range::containing(low, high).unwrap();
            assert!(r.decode(0.) <= low && r.decode(1.) >= high);
            for a in 0..=255 {
                for b in a..=255 {
                    let x = r.decode(a as f32 / 255.);
                    let y = r.decode(b as f32 / 255.);
                    let (min, extent) = r.outward(x, y);
                    assert!(min as u16 + extent as u16 <= 255);
                    let l = math::remap_segment_u8(0., min, extent);
                    let h = math::remap_segment_u8(1., min, extent);
                    assert!(r.decode(l) <= x && r.decode(h) >= y);
                    assert!(l as f64 <= r.norm(x) && h as f64 >= r.norm(y));
                }
            }
        }
        assert_eq!(quant(0.5, 1), 0);
        assert_eq!(quant(0.5, 2), 2);
    }
}
