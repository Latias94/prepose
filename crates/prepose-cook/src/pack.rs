//! Absolute word offsets throughout, including the self-contained scalar section.
use super::*;
use optimize::{Block, Plan};
use prepose::format::{
    self, SEGMENT_DESC_WORDS, ScalarInterpMode as Mode, SectionId, SubTrackClass as Class,
    WIDTH_QUAT_F32, optional_flags as opt, required_features as req,
};
use quantize::Track;

fn pair(lo: usize, hi: usize) -> u32 {
    lo as u32 | (hi as u32) << 16
}
fn reserve(out: &mut Vec<u32>, n: usize) -> usize {
    let start = out.len();
    out.resize(start + n, 0);
    start
}
fn finish(out: &mut [u32], id: SectionId, start: usize) {
    let dir = format::COMMON_HEADER_WORDS + 2 * id as usize;
    if out.len() > start {
        out[dir] = start as u32;
        out[dir + 1] = (out.len() - start) as u32;
    }
}
fn put_byte(out: &mut [u32], base: usize, i: usize, byte: u8) {
    out[base + i / 4] |= (byte as u32) << (8 * (i % 4));
}
fn ranks(tracks: &[Track], out: &mut Vec<u32>) {
    let (mut c, mut a) = (0, 0);
    for (i, tr) in tracks.iter().enumerate() {
        if i % 32 == 0 {
            out.push(pair(c, a));
        }
        c += usize::from(tr.class == Class::Constant);
        a += usize::from(tr.class == Class::Animated);
    }
}
fn classes(src: &SourceClip, tracks: &[Track], out: &mut Vec<u32>) {
    let n = src.bones.len();
    if n == 0 {
        return;
    }
    let start = out.len();
    let cw = n.div_ceil(16);
    let sw = n.div_ceil(32);
    let steps = reserve(out, 3 * (cw + sw)) + 3 * cw;
    for (k, group) in tracks.chunks(n).enumerate() {
        for (j, tr) in group.iter().enumerate() {
            out[start + k * cw + j / 16] |= (tr.class as u32) << (2 * (j % 16));
            if src.bones[j].step[k] && tr.class == Class::Animated {
                out[steps + k * sw + j / 32] |= 1 << (j % 32);
            }
        }
        ranks(group, out);
    }
    finish(out, SectionId::TransformClassification, start);
}
fn constants(tracks: &[Track], out: &mut Vec<u32>) {
    let start = out.len();
    let constants = tracks.iter().filter(|tr| tr.class == Class::Constant);
    let rotations = constants.clone().take_while(|tr| tr.kind == R);
    reserve(out, rotations.clone().count().div_ceil(16));
    for (i, tr) in rotations.enumerate() {
        out[start + i / 16] |= (tr.axis as u32) << (2 * (i % 16));
    }
    for tr in constants {
        out.extend(tr.stored[..tr.k].iter().map(|v| v.to_bits()));
    }
}
fn ranges(tracks: &[Track], segments: &[Block], base: usize, out: &mut Vec<u32>) {
    for (i, tr) in tracks
        .iter()
        .enumerate()
        .filter(|(_, tr)| tr.class == Class::Animated)
    {
        let n = if tr.kind == R { 4 } else { tr.k };
        if segments
            .iter()
            .all(|s| s.data[base + i].as_ref().unwrap().fmt & 31 >= WIDTH_QUAT_F32)
        {
            reserve(out, 2 * n);
            continue;
        }
        out.extend(tr.ranges[..n].iter().map(|x| x.min.to_bits()));
        out.extend(tr.ranges[..n].iter().map(|x| x.extent.to_bits()));
    }
}
pub(crate) fn write_bits(out: &mut [u32], offset: usize, width: usize, value: u32) {
    let word = offset / 32;
    let shift = offset % 32;
    out[word] |= value << shift;
    if shift + width > 32 {
        out[word + 1] |= value >> (32 - shift);
    }
}
fn payload(src: &SourceClip, plan: &Plan, dir: usize, scalar: Option<&[Mode]>, out: &mut Vec<u32>) {
    let split = 3 * src.bones.len();
    let ids = if scalar.is_some() {
        split..plan.tracks.len()
    } else {
        0..split
    };
    let active: Vec<_> = ids
        .filter(|&i| plan.tracks[i].class == Class::Animated)
        .collect();
    let slot_bytes: usize = active.iter().map(|&i| 2 * plan.tracks[i].k).sum();
    for (i, block) in plan.segments.iter().enumerate() {
        let entry = dir + i * SEGMENT_DESC_WORDS;
        let span = src.span(i);
        let mask = if scalar.is_some() {
            format::full_resident_mask(span.len() as u8)
        } else {
            block.mask
        };
        out[entry] = span.len() as u32;
        out[entry + 1] = mask;
        if active.is_empty() {
            continue;
        }
        let fmt = reserve(out, active.len().div_ceil(4));
        out[entry + 3] = fmt as u32;
        let ranges = if src.segments() > 1 {
            reserve(out, slot_bytes.div_ceil(4))
        } else {
            0
        };
        out[entry + 4] = ranges as u32;
        let mut cursor = 0;
        let mut bits = 0;
        let mut ranks = [0; 4];
        if let Some(modes) = scalar {
            for (j, mode) in modes.iter().enumerate() {
                if *mode != Mode::Mixed {
                    continue;
                }
                if out[entry + 5] == 0 {
                    out[entry + 5] = out.len() as u32;
                }
                let mut flags = 0;
                for (f, &step) in src.scalars[j].step[span.clone()].iter().enumerate() {
                    flags |= (step as u32) << f;
                }
                out.push(flags);
            }
        } else {
            out[entry + 5] = out.len() as u32;
        }
        for (rank, &id) in active.iter().enumerate() {
            let tr = &plan.tracks[id];
            let enc = block.data[id].as_ref().unwrap();
            put_byte(out, fmt, rank, enc.fmt);
            if ranges != 0 {
                for &byte in &enc.slot[..2 * tr.k] {
                    put_byte(out, ranges, cursor, byte);
                    cursor += 1;
                }
            }
            if scalar.is_none() && ranks[tr.kind] % 8 == 0 {
                out.push(bits);
            }
            ranks[tr.kind] += 1;
            bits += enc.bits;
        }
        let total = bits * mask.count_ones();
        out[entry + 2] = bits;
        out[entry + 7] = total;
        if total == 0 {
            continue;
        }
        let stream = reserve(out, total.div_ceil(32) as usize);
        out[entry + 6] = stream as u32;
        let mut bit = 0;
        for f in 0..span.len() {
            if mask & (1 << f) == 0 {
                continue;
            }
            for &id in &active {
                let enc = block.data[id].as_ref().unwrap();
                let w = enc.fmt & 31;
                if w == 0 {
                    continue;
                }
                let width = if w >= WIDTH_QUAT_F32 { 32 } else { w as usize };
                let num = enc.bits as usize / width;
                for &code in &enc.codes[f][..num] {
                    write_bits(&mut out[stream..], bit, width, code);
                    bit += width;
                }
            }
        }
        debug_assert_eq!(bit, total as usize);
    }
}
fn scalars(src: &SourceClip, plan: &Plan, out: &mut Vec<u32>) {
    let n = src.scalars.len();
    if n == 0 {
        return;
    }
    let base = 3 * src.bones.len();
    let tracks = &plan.tracks[base..];
    let start = reserve(out, 8);
    let meta = reserve(out, n.div_ceil(4));
    let mut modes = vec![];
    let mut c = 0;
    let mut a = 0;
    for (j, tr) in tracks.iter().enumerate() {
        let step = &src.scalars[j].step;
        let mode = if tr.class != Class::Animated || !step.iter().any(|&x| x) {
            Mode::Linear
        } else if step.iter().all(|&x| x) {
            Mode::Step
        } else {
            Mode::Mixed
        };
        modes.push(mode);
        put_byte(out, meta, j, tr.class as u8 | (mode as u8) << 2);
        c += usize::from(tr.class == Class::Constant);
        a += usize::from(tr.class == Class::Animated);
    }
    ranks(tracks, out);
    let mut mixed = 0;
    for (i, mode) in modes.iter().enumerate() {
        if i % 32 == 0 {
            out.push(mixed as u32);
        }
        mixed += usize::from(*mode == Mode::Mixed);
    }
    out[start] = pair(n, c);
    out[start + 1] = pair(a, mixed);
    out[start + 2] = meta as u32;
    if c > 0 {
        out[start + 3] = out.len() as u32;
        constants(tracks, out);
    }
    if a > 0 {
        out[start + 4] = out.len() as u32;
        ranges(tracks, &plan.segments, base, out);
        if src.segments() > 0 {
            let dir = reserve(out, src.segments() * SEGMENT_DESC_WORDS);
            out[start + 5] = dir as u32;
            payload(src, plan, dir, Some(&modes), out);
        }
    }
    finish(out, SectionId::ScalarCurves, start);
}
fn header(src: &SourceClip, plan: &Plan, out: &mut [u32]) {
    let raw = src.raw;
    let n = src.bones.len();
    let mut a = [0; 3];
    let mut cr = 0;
    let mut unit = true;
    for tr in &plan.tracks[..3 * n] {
        if tr.class == Class::Animated {
            a[tr.kind] += 1;
        }
        if tr.kind == R && tr.class == Class::Constant {
            cr += 1;
        }
        if tr.kind == S {
            unit &= match tr.class {
                Class::Default => true,
                Class::Constant => tr.stored[..tr.k].iter().all(|&v| v == 1.),
                Class::Animated => false,
            };
        }
    }
    let negative = src.bones.iter().flat_map(|b| &b.samples).any(|x| {
        x.scale.x.is_sign_negative() ^ x.scale.y.is_sign_negative() ^ x.scale.z.is_sign_negative()
    });
    let stripped = plan
        .segments
        .iter()
        .enumerate()
        .any(|(i, b)| b.mask.count_ones() as usize != src.span(i).len());
    let mut features = 0;
    let mut flags = 0;
    if raw.looping {
        features |= req::LOOP_WRAP;
    }
    if a[S] > 0 {
        features |= req::HAS_ANIMATED_SCALE;
    }
    if n > 0 && plan.tracks[2 * n].k == 1 {
        features |= req::UNIFORM_SCALE;
    }
    if n > 0
        && plan.segments.iter().all(|s| s.uniform_scale)
        && (src.n > 0
            || src.bones.iter().all(|b| {
                let s = b.default.scale;
                s.x == s.y && s.y == s.z
            }))
    {
        flags |= opt::UNIFORM_SCALE_ONLY;
    }
    if src.root.is_some() {
        features |= req::HAS_ROOT_MOTION;
    }
    if !src.scalars.is_empty() {
        features |= req::HAS_SCALAR_CURVES;
    }
    if stripped {
        features |= req::HAS_STRIPPED_FRAMES;
    }
    if unit {
        flags |= opt::ALL_STORED_SCALES_UNIT;
    }
    if out[30] != 0 {
        flags |= opt::HAS_METADATA;
    }
    if negative {
        flags |= opt::HAS_NEGATIVE_SCALE;
    }
    if src.config.scale_inheritance == ScaleInheritance::IgnoreParentScale {
        flags |= opt::SCALE_COMPENSATE_NO_SHEAR;
    }
    let len = out.len() as u32;
    out[..16].copy_from_slice(&[
        format::MAGIC,
        pair(
            format::VERSION_MAJOR as usize,
            format::VERSION_MINOR as usize,
        ),
        len,
        features,
        flags,
        pair(n, src.scalars.len()),
        src.n as u32,
        raw.sample_rate_num,
        raw.sample_rate_den,
        src.segments() as u32,
        src.shift as u32 | (raw.default_pose_source as u32) << 8 | (raw.additive_mode as u32) << 16,
        src.hash as u32,
        (src.hash >> 32) as u32,
        pair(a[R], a[T]),
        pair(a[S], cr),
        0,
    ]);
}
pub(crate) fn pack(src: &SourceClip, plan: &Plan) -> Result<Vec<u8>> {
    let mut out = vec![0; format::FRONT_MATTER_WORDS];
    let tracks = &plan.tracks[..src.bones.len() * 3];
    classes(src, tracks, &mut out);
    let start = out.len();
    constants(tracks, &mut out);
    finish(&mut out, SectionId::TransformConstants, start);
    let start = out.len();
    ranges(tracks, &plan.segments, 0, &mut out);
    finish(&mut out, SectionId::TransformClipRanges, start);
    let dir = reserve(&mut out, src.segments() * SEGMENT_DESC_WORDS);
    finish(&mut out, SectionId::TransformSegmentDir, dir);
    let start = out.len();
    payload(src, plan, dir, None, &mut out);
    finish(&mut out, SectionId::TransformSegmentPayload, start);
    if let Some(root) = &src.root {
        let start = out.len();
        out.push(root.step as u32);
        out.extend(root.cycle.map(f32::to_bits));
        reserve(&mut out, 4);
        for x in &root.samples {
            out.extend(x.map(f32::to_bits));
        }
        finish(&mut out, SectionId::RootMotion, start);
    }
    scalars(src, plan, &mut out);
    let start = out.len();
    metadata::append(src, &mut out);
    finish(&mut out, SectionId::Metadata, start);
    out.resize(out.len().next_multiple_of(4), 0);
    let actual_bytes = (out.len() as u64)
        .checked_mul(4)
        .ok_or(CookError::Overflow)?;
    let max_bytes = src.config.max_output_bytes as u64;
    if actual_bytes > max_bytes {
        return Err(CookError::OutputSizeExceeded {
            actual_bytes,
            max_bytes,
        });
    }
    if out.len() > u32::MAX as usize {
        return Err(CookError::Overflow);
    }
    header(src, plan, &mut out);
    let mut bytes: Vec<_> = out.into_iter().flat_map(u32::to_le_bytes).collect();
    if src.config.emit_bnds && src.n > 0 && !src.bones.is_empty() {
        metadata::fill_bounds(src, &mut bytes)?;
    }
    let hash = format::compute_content_hash(&bytes);
    bytes[60..64].copy_from_slice(&hash.to_le_bytes());
    Ok(bytes)
}
