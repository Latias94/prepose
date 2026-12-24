//! Wave 1 reference reader. Reads only emitted bytes plus the bound default pose.
//! The segment walk is sequential so prefix, rank and bit-count checks are independent.
use super::*;
use CookError::Verification;
use prepose::format::{
    self, DroppedAxis as Axis, ScalarInterpMode as Mode, SubTrackClass as Class, WIDTH_QUAT_F32,
    WIDTH_RAW, required_features as req,
};

fn check(ok: bool) -> Result<()> {
    if ok { Ok(()) } else { Err(Verification) }
}
struct Reader<'a>(&'a [u8]);
impl Reader<'_> {
    fn word(&self, i: usize) -> Result<u32> {
        format::read_u32_le(self.0, i).ok_or(Verification)
    }
    fn offset(&self, i: usize) -> Result<usize> {
        Ok(self.word(i)? as usize)
    }
    fn byte(&self, i: usize) -> Result<u8> {
        format::read_u8(self.0, i).ok_or(Verification)
    }
    fn float(&self, i: usize) -> Result<f32> {
        let x = f32::from_bits(self.word(i)?);
        check(math::is_safe_finite_f32(x))?;
        Ok(x)
    }
    fn section(&self, i: usize) -> Result<usize> {
        self.offset(16 + i * 2)
    }
    fn validate(&self, src: &SourceClip) -> Result<()> {
        check(
            self.word(0)? == format::MAGIC
                && self.word(1)?
                    == format::VERSION_MAJOR as u32 | (format::VERSION_MINOR as u32) << 16
                && self.offset(2)? * 4 == self.0.len()
                && self.0.len() % 16 == 0
                && self.word(15)? == format::compute_content_hash(self.0),
        )?;
        check(
            self.offset(5)? == src.bones.len() | (src.scalars.len() << 16)
                && self.offset(6)? == src.n
                && self.word(7)? == src.raw.sample_rate_num
                && self.word(8)? == src.raw.sample_rate_den
                && self.offset(9)? == src.segments()
                && self.word(10)?
                    == src.shift as u32
                        | (src.raw.default_pose_source as u32) << 8
                        | (src.raw.additive_mode as u32) << 16,
        )?;
        let mut end = format::FRONT_MATTER_WORDS;
        for i in 0..8 {
            let start = self.section(i)?;
            let len = self.offset(17 + 2 * i)?;
            if len == 0 {
                check(start == 0)?;
            } else {
                check(start == end)?;
                end += len;
            }
        }
        check(
            end.next_multiple_of(4) == self.offset(2)? && self.0[4 * end..].iter().all(|&x| x == 0),
        )?;
        let flags = self.word(3)?;
        check(
            (flags & req::LOOP_WRAP != 0) == src.raw.looping
                && (flags & req::HAS_ROOT_MOTION != 0) == src.root.is_some()
                && (flags & req::HAS_SCALAR_CURVES != 0) == !src.scalars.is_empty(),
        )?;
        if let Some(root) = &src.root {
            let base = self.section(5)?;
            check(self.offset(27)? == 12 + 7 * src.n && self.word(base)? == root.step as u32)?;
            for (idx, expected) in core::iter::once(&root.cycle)
                .chain(&root.samples)
                .enumerate()
            {
                let start = base + if idx == 0 { 1 } else { 12 + (idx - 1) * 7 };
                for (k, &x) in expected.iter().enumerate() {
                    check(self.float(start + k)? == x)?;
                }
            }
        }
        Ok(())
    }
}
struct Channel {
    kind: usize,
    k: usize,
    mode: Mode,
    animated: bool,
    range: usize,
    samples: Vec<Value>,
    steps: Vec<bool>,
}
fn expand(mut v: Value, kind: usize, k: usize, axis: Axis) -> Value {
    if kind == R {
        return math::quat_reconstruct_dropped([v[0], v[1], v[2]], axis).to_array();
    }
    if kind == S && k == 1 {
        v[1] = v[0];
        v[2] = v[0];
    }
    v
}
impl Reader<'_> {
    fn channels(&self, src: &SourceClip, scalar: bool) -> Result<Vec<Channel>> {
        let count = if scalar {
            src.scalars.len()
        } else {
            src.bones.len()
        };
        let mut channels = vec![];
        if count == 0 {
            return Ok(channels);
        }
        let header = self.section(6)?;
        let meta = if scalar {
            self.offset(header + 2)?
        } else {
            self.section(0)?
        };
        let pool = self.section(1)?;
        let cr = self.offset(14)? >> 16;
        let mut constants = if scalar {
            self.offset(header + 3)?
        } else {
            pool + cr.div_ceil(16)
        };
        let mut ranges = if scalar {
            self.offset(header + 4)?
        } else {
            self.section(2)?
        };
        let cw = count.div_ceil(16);
        let sw = count.div_ceil(32);
        let kinds: &[usize] = if scalar { &[SCALAR] } else { &[R, T, S] };
        for &kind in kinds {
            let mut c = 0;
            let mut a = 0;
            let mut m = 0;
            let k = if scalar || (kind == S && self.word(3)? & req::UNIFORM_SCALE != 0) {
                1
            } else {
                3
            };
            let ranks = meta
                + if scalar {
                    count.div_ceil(4)
                } else {
                    3 * cw + (3 + kind) * sw
                };
            for j in 0..count {
                if j % 32 == 0 {
                    check(self.offset(ranks + j / 32)? == c | (a << 16))?;
                    if scalar {
                        check(self.offset(ranks + sw + j / 32)? == m)?;
                    }
                }
                let (class, mode, mut v) = if scalar {
                    let byte = self.byte(meta * 4 + j)?;
                    (
                        byte & 3,
                        Mode::from_u8(byte >> 2).ok_or(Verification)?,
                        [0.; 4],
                    )
                } else {
                    let cls = (self.word(meta + kind * cw + j / 16)? >> (2 * (j % 16))) & 3;
                    let step =
                        (self.word(meta + 3 * cw + kind * sw + j / 32)? >> (j % 32)) & 1 != 0;
                    (
                        cls as u8,
                        if step { Mode::Step } else { Mode::Linear },
                        channel(src.bones[j].default, kind),
                    )
                };
                let class = Class::from_u8(class).ok_or(Verification)?;
                let range = ranges;
                match class {
                    Class::Default => {}
                    Class::Constant => {
                        let axis = if kind == R {
                            Axis::from_u8(((self.word(pool + c / 16)? >> (2 * (c % 16))) & 3) as u8)
                                .ok_or(Verification)?
                        } else {
                            Axis::W
                        };
                        for x in &mut v[..k] {
                            *x = self.float(constants)?;
                            constants += 1;
                        }
                        v = expand(v, kind, k, axis);
                        c += 1;
                    }
                    Class::Animated => {
                        ranges += if kind == R { 8 } else { 2 * k };
                        a += 1;
                    }
                }
                m += usize::from(mode == Mode::Mixed);
                channels.push(Channel {
                    kind,
                    k,
                    mode,
                    animated: class == Class::Animated,
                    range,
                    samples: vec![v; src.n],
                    steps: vec![mode == Mode::Step; src.n],
                });
            }
            if scalar {
                check(
                    self.offset(header)? == count | (c << 16)
                        && self.offset(header + 1)? == a | (m << 16),
                )?;
            } else {
                check(
                    a == ((self.offset(13 + kind / 2)? >> (16 * (kind % 2))) & 65535)
                        && (kind != R || c == cr),
                )?;
            }
        }
        Ok(channels)
    }
}
struct Stream<'a> {
    reader: &'a Reader<'a>,
    base: u32,
    logical: u32,
    stride: u32,
    multi: bool,
}
impl Stream<'_> {
    fn sample(&self, tr: &Channel, fmt: u8, slot: usize, mut bit: u32) -> Result<Value> {
        let width = fmt & 31;
        let axis = Axis::from_u8(fmt >> 5).ok_or(Verification)?;
        let mut v = [0.; 4];
        let rd = self.reader;
        let n = if width == WIDTH_QUAT_F32 { 4 } else { tr.k };
        for (c, x) in v[..n].iter_mut().enumerate() {
            let w = if width >= WIDTH_QUAT_F32 {
                32
            } else {
                width as u32
            };
            let code = if w == 0 {
                0
            } else {
                format::read_lsb_bits(rd.0, self.base, self.logical, bit, w).ok_or(Verification)?
            };
            bit += w;
            if width == WIDTH_QUAT_F32 || width == WIDTH_RAW {
                *x = f32::from_bits(code);
                check(math::is_safe_finite_f32(*x))?;
                if self.multi {
                    check(format::read_u16_le(rd.0, slot + 2 * c.min(tr.k - 1)) == Some(0))?;
                }
                continue;
            }
            let norm = if width == 0 {
                math::dequantize_unorm16(
                    format::read_u16_le(rd.0, slot + 2 * c).ok_or(Verification)?,
                )
            } else {
                let u = math::dequantize_unorm(code, width);
                if self.multi {
                    let min = rd.byte(slot + c)?;
                    let ext = rd.byte(slot + tr.k + c)?;
                    check(min as u16 + ext as u16 <= 255)?;
                    math::remap_segment_u8(u, min, ext)
                } else {
                    u
                }
            };
            let (a, d) = if tr.kind == R {
                (axis.kept_xyzw_indices()[c], 4)
            } else {
                (c, tr.k)
            };
            let extent = rd.float(tr.range + d + a)?;
            check(extent >= 0.)?;
            *x = math::remap_clip_f32(norm, rd.float(tr.range + a)?, extent);
            check(x.is_finite())?;
        }
        Ok(if width == WIDTH_QUAT_F32 {
            v
        } else {
            expand(v, tr.kind, tr.k, axis)
        })
    }
}
struct Decoded {
    channels: Vec<Channel>,
    pairs: Vec<(usize, usize, f32)>,
}
impl Decoded {
    fn value(&self, id: usize, t: usize) -> Value {
        let tr = &self.channels[id];
        let (l, r, a) = self.pairs[t];
        if !tr.animated || tr.steps[l] {
            tr.samples[l]
        } else {
            interpolate(tr.samples[l], tr.samples[r], a, tr.kind == R)
        }
    }
    fn joint(&self, j: usize, t: usize) -> Transform {
        transform(core::array::from_fn(|k| {
            self.value(j + k * (self.channels.len() / 3), t)
        }))
    }
}
impl Reader<'_> {
    fn decode(&self, src: &SourceClip, scalar: bool) -> Result<Decoded> {
        let mut channels = self.channels(src, scalar)?;
        let mut pairs = vec![];
        if scalar && channels.is_empty() {
            return Ok(Decoded { channels, pairs });
        }
        let dir = if scalar {
            self.offset(self.section(6)? + 5)?
        } else {
            self.section(3)?
        };
        let mut resident = vec![];
        for i in 0..src.segments() {
            let span = src.span(i);
            let d = dir + 8 * i;
            let n = self.offset(d)?;
            let mask = self.word(d + 1)?;
            check(n == span.len() && mask & 1 != 0 && mask >> (n - 1) == 1)?;
            let frames: Vec<_> = span
                .clone()
                .filter(|f| mask & (1 << (f - span.start)) != 0)
                .collect();
            resident.extend_from_slice(&frames);
            let stream = Stream {
                reader: self,
                base: self.word(d + 6)?,
                logical: self.word(d + 7)?,
                stride: self.word(d + 2)?,
                multi: src.segments() > 1,
            };
            check(
                stream.logical == stream.stride * mask.count_ones()
                    && (stream.logical == 0) == (stream.base == 0),
            )?;
            let fmt_base = self.offset(d + 3)?;
            let mut slot = self.offset(d + 4)? * 4;
            let mut prefix = self.offset(d + 5)?;
            let mut bit = 0;
            let mut ranks = [0; 4];
            for (idx, tr) in channels.iter_mut().filter(|v| v.animated).enumerate() {
                check(fmt_base != 0 && (slot != 0) == stream.multi)?;
                let fmt = self.byte(fmt_base * 4 + idx)?;
                let bits = format::format_byte_bits(fmt, tr.kind == R, tr.k as u32, stream.multi)
                    .ok_or(Verification)?;
                if !scalar && ranks[tr.kind] % 8 == 0 {
                    check(self.word(prefix)? == bit)?;
                    prefix += 1;
                }
                ranks[tr.kind] += 1;
                if tr.mode == Mode::Mixed {
                    let steps = self.word(prefix)?;
                    prefix += 1;
                    for f in span.clone() {
                        tr.steps[f] = steps & (1 << (f - span.start)) != 0;
                    }
                }
                for (rank, &f) in frames.iter().enumerate() {
                    tr.samples[f] =
                        stream.sample(tr, fmt, slot, rank as u32 * stream.stride + bit)?;
                }
                bit += bits;
                if stream.multi {
                    slot += 2 * tr.k;
                }
            }
            check(bit == stream.stride)?;
        }
        if src.raw.looping && src.n > 1 {
            resident.push(src.n);
        }
        for pair in resident.windows(2) {
            let (l, r) = (pair[0], pair[1]);
            for t in 0..2 * (r - l) {
                pairs.push((l, r % src.n, t as f32 / (2 * (r - l)) as f32));
            }
        }
        if pairs.len() < src.times() {
            pairs.push((src.n - 1, src.n - 1, 0.));
        }
        check(pairs.len() == src.times())?;
        Ok(Decoded { channels, pairs })
    }
}

pub(crate) fn certify(src: &SourceClip, bytes: Vec<u8>) -> Result<(CookReport, Vec<bool>)> {
    let rd = Reader(&bytes);
    rd.validate(src)?;
    let pose = rd.decode(src, false)?;
    let curves = rd.decode(src, true)?;
    let mut errors = Vec::new();
    let mut ratio = 0_f64;
    let mut scalar_error = 0_f64;
    let mut failed = vec![false; src.segments()];
    for t in 0..src.times() {
        let mut ok = true;
        let reference = error_metric::fk(src, |j| error_metric::reference(&src.bones[j], t));
        let actual = error_metric::fk(src, |j| pose.joint(j, t));
        for (j, b) in src.bones.iter().enumerate() {
            let e = error_metric::error(reference[j], actual[j], b.shell);
            ok &= e <= b.tolerance;
            errors.push(e);
            ratio = ratio.max(e / b.tolerance);
        }
        for (id, c) in src.scalars.iter().enumerate() {
            let f = t / 2;
            let mut x = c.values[f];
            if t % 2 != 0 && !c.step[f] {
                x = math::lerp_f32(x, c.values[(f + 1) % src.n], 0.5);
            }
            let e = (curves.value(id, t)[0] as f64 - x as f64).abs();
            scalar_error = scalar_error.max(e);
            ok &= e <= c.tolerance;
        }
        if !ok {
            failed[(t / 2) >> src.shift] = true;
            failed[(t.div_ceil(2) % src.n) >> src.shift] = true;
        }
    }
    let max_bone_error_m = errors.iter().copied().fold(0., f64::max);
    let p99_bone_error_m = if errors.is_empty() {
        0.
    } else {
        let index = errors.len() - 1 - errors.len() / 100;
        *errors.select_nth_unstable_by(index, f64::total_cmp).1
    };
    let total_bytes = bytes.len();
    let raw_bytes_estimate = 4
        * src.n
        * (10 * src.bones.len() + src.scalars.len() + 7 * usize::from(src.root.is_some()));
    let precision_outcome = if !failed.contains(&true) {
        PrecisionOutcome::Certified
    } else {
        PrecisionOutcome::BestEffortExceeded
    };
    Ok((
        CookReport {
            bytes,
            total_bytes,
            raw_bytes_estimate,
            compression_ratio: raw_bytes_estimate as f64 / total_bytes as f64,
            max_bone_error_m,
            p99_bone_error_m,
            max_normalized_error_ratio: ratio,
            max_scalar_error: scalar_error,
            precision_outcome,
            diagnostics: src.diagnostics.clone(),
        },
        failed,
    ))
}
