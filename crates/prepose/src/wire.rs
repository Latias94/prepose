//! Zero-copy validation and arbitrary-alignment access to `pclip` v0.1.

use crate::error::ClipError::{self, *};
use crate::format::*;
use crate::math;
use crate::types::BoundingSphere;
use glam::{Quat, Vec3};

/// Validated read-only view over an immutable `pclip` v0.1 byte slice.
#[derive(Copy, Clone, Debug)]
pub struct ClipView<'a> {
    pub(crate) bytes: &'a [u8],
    pub(crate) header: ClipHeader,
    pub(crate) sections: [SectionEntry; SECTION_COUNT],
    pub(crate) const_trans_count: u16,
    pub(crate) const_scale_count: u16,
}

/// Borrowed view over the optional `BFSL` depth-bucketed GPU FK schedule.
#[derive(Copy, Clone, Debug)]
pub struct BfsScheduleView<'a> {
    bytes: &'a [u8],
    base_word: usize,
    max_depth: u32,
    joint_count: u32,
}

impl<'a> BfsScheduleView<'a> {
    /// Maximum depth. The offset table also includes a terminal sentinel.
    pub const fn max_depth(&self) -> u32 {
        self.max_depth
    }
    /// Number of joints in the schedule.
    pub const fn joint_count(&self) -> u32 {
        self.joint_count
    }
    /// Underlying bytes and absolute payload word offset.
    pub const fn raw_location(&self) -> (&'a [u8], usize) {
        (self.bytes, self.base_word)
    }
    /// First joint index for a level, including the end offset at `max_depth + 1`.
    pub fn level_offset(&self, level: usize) -> Option<u32> {
        if level > self.max_depth as usize + 1 {
            return None;
        }
        read_u32_le(self.bytes, self.base_word + 2 + level)
    }
    /// Joint ID at a position in breadth-first order.
    pub fn joint_at(&self, index: usize) -> Option<u16> {
        if index >= self.joint_count as usize {
            return None;
        }
        read_u16_le(
            self.bytes,
            (self.base_word + 4 + self.max_depth as usize) * 4 + index * 2,
        )
    }
}

fn limit(what: &'static str, actual: u64, max: u64) -> Result<(), ClipError> {
    if actual > max {
        Err(LimitExceeded { what, actual, max })
    } else {
        Ok(())
    }
}

fn parse_header(bytes: &[u8], limits: ValidationLimits) -> Result<ClipHeader, ClipError> {
    limit("bytes", bytes.len() as u64, limits.max_bytes as u64)?;
    if bytes.len() < FRONT_MATTER_WORDS * 4 {
        return Err(Truncated);
    }
    let w = |i| read_u32_le(bytes, i).unwrap();
    if w(0) != MAGIC {
        return Err(InvalidMagic);
    }
    let major = w(1) as u16;
    let minor = (w(1) >> 16) as u16;
    if (major, minor) != (VERSION_MAJOR, VERSION_MINOR) {
        return Err(UnsupportedVersion { major, minor });
    }
    let total_words = w(2);
    if total_words % 4 != 0 || u64::from(total_words) * 4 != bytes.len() as u64 {
        return Err(InvalidLength);
    }
    let unknown = w(3) & !required_features::ALL_KNOWN_V01;
    if unknown != 0 {
        return Err(UnsupportedFeature(unknown));
    }
    if w(10) >> 24 != 0 {
        return Err(NonZeroReservedBits);
    }
    let h = ClipHeader {
        major,
        minor,
        total_words,
        required_features: w(3),
        optional_flags: w(4),
        joint_count: w(5) as u16,
        scalar_track_count: (w(5) >> 16) as u16,
        logical_frames: w(6),
        sample_rate_num: w(7),
        sample_rate_den: w(8),
        segment_count: w(9),
        segment_shift: w(10) as u8,
        default_pose_source: DefaultPoseSource::from_u8((w(10) >> 8) as u8)
            .ok_or(InvalidHeader("default pose source"))?,
        additive_mode: AdditiveMode::from_u8((w(10) >> 16) as u8)
            .ok_or(InvalidHeader("additive mode"))?,
        skeleton_hash: u64::from(w(11)) | (u64::from(w(12)) << 32),
        anim_rot_count: w(13) as u16,
        anim_trans_count: (w(13) >> 16) as u16,
        anim_scale_count: w(14) as u16,
        const_rot_count: (w(14) >> 16) as u16,
        content_hash: w(15),
    };
    limit(
        "joints",
        h.joint_count.into(),
        u64::from(limits.max_joints).min(MAX_JOINTS as u64),
    )?;
    limit(
        "scalars",
        h.scalar_track_count.into(),
        u64::from(limits.max_scalars).min(MAX_SCALAR_TRACKS as u64),
    )?;
    limit("frames", h.logical_frames.into(), limits.max_frames.into())?;
    limit(
        "segments",
        h.segment_count.into(),
        limits.max_segments.into(),
    )?;
    if h.sample_rate_num == 0 || h.sample_rate_den == 0 {
        return Err(InvalidHeader("sample rate"));
    }
    if !matches!(h.segment_shift, SEGMENT_SHIFT_16 | SEGMENT_SHIFT_32)
        || h.logical_frames.div_ceil(h.segment_capacity()) != h.segment_count
    {
        return Err(InvalidHeader("segment grid"));
    }
    if h.has_animated_scale() != (h.anim_scale_count != 0)
        || h.has_scalar_curves() != (h.scalar_track_count != 0)
    {
        return Err(InvalidHeader("feature counts"));
    }
    if h.logical_frames == 0
        && (h.has_stripped_frames()
            || h.has_root_motion()
            || h.anim_rot_count != 0
            || h.anim_trans_count != 0
            || h.anim_scale_count != 0)
    {
        return Err(InvalidHeader("empty clip"));
    }
    if limits.verify_checksum {
        let actual = compute_content_hash(bytes);
        if actual != h.content_hash {
            return Err(ChecksumMismatch {
                expected: h.content_hash,
                actual,
            });
        }
    }
    Ok(h)
}

fn directory(bytes: &[u8], h: &ClipHeader) -> Result<[SectionEntry; SECTION_COUNT], ClipError> {
    let mut sections = [SectionEntry::default(); SECTION_COUNT];
    let mut end = FRONT_MATTER_WORDS as u32;
    let check_gap = |from: u32, to: u32| {
        if to < from || to - from > 3 {
            return Err(InvalidSectionLayout);
        }
        if (from..to).any(|i| read_u32_le(bytes, i as usize) != Some(0)) {
            return Err(NonZeroReservedBits);
        }
        Ok(())
    };
    for (i, sec) in sections.iter_mut().enumerate() {
        let base = COMMON_HEADER_WORDS + i * 2;
        sec.offset_words = read_u32_le(bytes, base).unwrap();
        sec.len_words = read_u32_le(bytes, base + 1).unwrap();
        if sec.is_empty() {
            continue;
        }
        let next = sec
            .offset_words
            .checked_add(sec.len_words)
            .ok_or(InvalidSectionLayout)?;
        if sec.len_words == 0 || next > h.total_words {
            return Err(InvalidSectionLayout);
        }
        check_gap(end, sec.offset_words)?;
        end = next;
    }
    check_gap(end, h.total_words)?;
    let animated = h.anim_rot_count != 0 || h.anim_trans_count != 0 || h.anim_scale_count != 0;
    if h.has_root_motion() == sections[5].is_empty()
        || h.has_scalar_curves() == sections[6].is_empty()
        || (h.optional_flags & optional_flags::HAS_METADATA != 0) == sections[7].is_empty()
        || animated == sections[4].is_empty()
    {
        return Err(InvalidSectionLayout);
    }
    Ok(sections)
}

/// All sub-array sizes are checked in words before conversion to byte indices.
pub(crate) fn check_array(sec: SectionEntry, offset: u32, len: u64) -> Result<(), ClipError> {
    if len == 0 {
        if offset != 0 {
            return Err(InvalidSectionLayout);
        }
    } else if offset < sec.offset_words
        || u64::from(offset) + len > u64::from(sec.offset_words) + u64::from(sec.len_words)
    {
        return Err(InvalidSectionLayout);
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(crate) struct TrackInfo {
    pub class: SubTrackClass,
    pub rank: usize,
    pub step: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct Channel {
    pub count: usize,
    pub components: usize,
    pub rotation: bool,
}

impl<'a> ClipView<'a> {
    /// Parse and validate using [`ValidationLimits::default`].
    pub fn parse(bytes: &'a [u8]) -> Result<Self, ClipError> {
        Self::parse_with_limits(bytes, ValidationLimits::default())
    }
    /// Parse and validate under explicit untrusted-input limits.
    pub fn parse_with_limits(bytes: &'a [u8], limits: ValidationLimits) -> Result<Self, ClipError> {
        let header = parse_header(bytes, limits)?;
        let sections = directory(bytes, &header)?;
        let mut view = Self {
            bytes,
            header,
            sections,
            const_trans_count: 0,
            const_scale_count: 0,
        };
        view.validate_classes()?;
        view.validate_constants()?;
        let channels = view.transform_channels();
        let ranges: usize = channels
            .iter()
            .map(|c| 2 * c.count * (c.components + usize::from(c.rotation)))
            .sum();
        if sections[2].len_words as usize != ranges
            || u64::from(sections[3].len_words) != u64::from(header.segment_count) * 8
        {
            return Err(InvalidSectionLayout);
        }
        let mut pos = sections[2].offset_words as usize;
        for c in channels {
            let k = c.components + usize::from(c.rotation);
            view.validate_ranges(pos, c.count, k)?;
            pos += 2 * k * c.count;
        }
        let stripped =
            view.validate_segments(sections[3].offset_words, sections[4], &channels, None)?;
        view.validate_root()?;
        let scalar_stripped = view.validate_scalars()?;
        if (stripped || scalar_stripped) != header.has_stripped_frames() {
            return Err(InvalidHeader("stripped frames flag"));
        }
        view.validate_metadata()?;
        Ok(view)
    }
    /// Underlying immutable bytes.
    pub const fn as_bytes(&self) -> &'a [u8] {
        self.bytes
    }
    /// Parsed clip header.
    pub const fn header(&self) -> &ClipHeader {
        &self.header
    }
    /// Section directory entry.
    pub const fn section(&self, id: SectionId) -> SectionEntry {
        self.sections[id as usize]
    }

    // Callers establish the containing array bounds once before indexing.
    #[inline]
    pub(crate) fn word(&self, i: usize) -> u32 {
        read_u32_le(self.bytes, i).unwrap()
    }
    #[inline]
    pub(crate) fn float(&self, i: usize) -> f32 {
        read_f32_le(self.bytes, i).unwrap()
    }
    #[inline]
    pub(crate) fn byte(&self, i: usize) -> u8 {
        read_u8(self.bytes, i).unwrap()
    }
    pub(crate) fn safe_float(&self, i: usize) -> Result<f32, ClipError> {
        let v = self.float(i);
        if !math::is_safe_finite_f32(v) {
            return Err(InvalidNumericData("non-finite or tiny float"));
        }
        Ok(v)
    }
    pub(crate) fn check_padding(&self, offset: u32, bits: u32) -> Result<(), ClipError> {
        let used = bits % 32;
        if used != 0 && self.word(offset as usize + (bits / 32) as usize) >> used != 0 {
            return Err(NonZeroReservedBits);
        }
        Ok(())
    }
    fn validate_classes(&mut self) -> Result<(), ClipError> {
        let h = &self.header;
        let b = h.joint_count as usize;
        let cw = b.div_ceil(16);
        let groups = b.div_ceil(32);
        let base = self.sections[0].offset_words as usize;
        if self.sections[0].len_words as usize != 3 * cw + 6 * groups {
            return Err(InvalidClassification("length"));
        }
        for (channel, expected) in [h.anim_rot_count, h.anim_trans_count, h.anim_scale_count]
            .into_iter()
            .enumerate()
        {
            let classes = base + channel * cw;
            let steps = base + 3 * cw + channel * groups;
            self.check_padding(classes as u32, 2 * b as u32)?;
            self.check_padding(steps as u32, b as u32)?;
            let (mut constants, mut animated) = (0u16, 0u16);
            for i in 0..b {
                if i % 32 == 0
                    && self.word(steps + 3 * groups + i / 32)
                        != u32::from(constants) | (u32::from(animated) << 16)
                {
                    return Err(InvalidClassification("rank checkpoint"));
                }
                match (self.word(classes + i / 16) >> (2 * (i % 16))) & 3 {
                    0 => {}
                    1 => constants += 1,
                    2 => animated += 1,
                    _ => return Err(InvalidClassification("class code")),
                }
            }
            if animated != expected || (channel == 0 && constants != h.const_rot_count) {
                return Err(InvalidClassification("track counts"));
            }
            match channel {
                1 => self.const_trans_count = constants,
                2 => self.const_scale_count = constants,
                _ => {}
            }
        }
        Ok(())
    }

    fn track_info(&self, joint: usize, channel: usize) -> TrackInfo {
        let b = self.header.joint_count as usize;
        let cw = b.div_ceil(16);
        let groups = b.div_ceil(32);
        let base = self.sections[0].offset_words as usize;
        let steps = base + 3 * cw + channel * groups + joint / 32;
        let classes = base + channel * cw + joint / 32 * 2;
        let mut codes = u64::from(self.word(classes));
        if joint % 32 >= 16 {
            codes |= u64::from(self.word(classes + 1)) << 32;
        }
        let shift = 2 * (joint % 32);
        let class = SubTrackClass::from_u8(((codes >> shift) & 3) as u8).unwrap();
        // Classes 01 and 10 occupy disjoint bit planes. 11 was rejected at parse time.
        let plane = usize::from(class == SubTrackClass::Animated);
        let prior = codes & ((1u64 << shift) - 1);
        let checkpoint = (self.word(steps + 3 * groups) >> (16 * plane)) as u16;
        let rank =
            checkpoint as usize + ((prior >> plane) & 0x5555_5555_5555_5555).count_ones() as usize;
        TrackInfo {
            class,
            rank,
            step: self.word(steps) & (1 << (joint % 32)) != 0,
        }
    }
    pub(crate) fn rot_track_info(&self, j: usize) -> TrackInfo {
        self.track_info(j, 0)
    }
    pub(crate) fn trans_track_info(&self, j: usize) -> TrackInfo {
        self.track_info(j, 1)
    }
    pub(crate) fn scale_track_info(&self, j: usize) -> TrackInfo {
        self.track_info(j, 2)
    }

    fn validate_constants(&self) -> Result<(), ClipError> {
        let r = self.header.const_rot_count as usize;
        let tags = r.div_ceil(16);
        let n = 3 * self.const_trans_count as usize
            + self.header.scale_components() * self.const_scale_count as usize;
        let sec = self.sections[1];
        if sec.len_words as usize != tags + 3 * r + n {
            return Err(InvalidSectionLayout);
        }
        self.check_padding(sec.offset_words, 2 * r as u32)?;
        let mut pos = sec.offset_words as usize + tags;
        for _ in 0..r {
            check_rotation(
                [
                    self.safe_float(pos)?,
                    self.safe_float(pos + 1)?,
                    self.safe_float(pos + 2)?,
                    0.0,
                ],
                false,
            )?;
            pos += 3;
        }
        for i in pos..pos + n {
            self.safe_float(i)?;
        }
        Ok(())
    }
    pub(crate) fn validate_ranges(
        &self,
        mut pos: usize,
        count: usize,
        k: usize,
    ) -> Result<(), ClipError> {
        for _ in 0..count {
            for i in pos..pos + k {
                let min = self.safe_float(i)?;
                let ext = self.safe_float(i + k)?;
                if ext < 0.0 || !(min + ext).is_finite() {
                    return Err(InvalidNumericData("clip range"));
                }
            }
            pos += 2 * k;
        }
        Ok(())
    }
    pub(crate) fn transform_channels(&self) -> [Channel; 3] {
        let h = &self.header;
        [
            Channel {
                count: h.anim_rot_count as usize,
                components: 3,
                rotation: true,
            },
            Channel {
                count: h.anim_trans_count as usize,
                components: 3,
                rotation: false,
            },
            Channel {
                count: h.anim_scale_count as usize,
                components: h.scale_components(),
                rotation: false,
            },
        ]
    }
    /// Read a transform segment descriptor by index.
    pub fn segment_desc(&self, index: u32) -> Option<SegmentDesc> {
        (index < self.header.segment_count)
            .then(|| self.read_desc(self.sections[3].offset_words, index))
    }
    pub(crate) fn read_desc(&self, dir: u32, index: u32) -> SegmentDesc {
        let p = dir as usize + index as usize * SEGMENT_DESC_WORDS;
        SegmentDesc {
            frame_count: self.word(p) as u8,
            seg_flags: (self.word(p) >> 8) as u8,
            resident_mask: self.word(p + 1),
            bits_per_frame: self.word(p + 2),
            format_words_offset: self.word(p + 3),
            range_words_offset: self.word(p + 4),
            prefix_words_offset: self.word(p + 5),
            animated_words_offset: self.word(p + 6),
            animated_logical_bits: self.word(p + 7),
        }
    }

    // The fifth offset describes a transform prefix table or scalar STEP masks.
    pub(crate) fn validate_segments(
        &self,
        dir: u32,
        pool: SectionEntry,
        channels: &[Channel],
        mixed: Option<usize>,
    ) -> Result<bool, ClipError> {
        let h = &self.header;
        let multi = h.segment_count > 1;
        let formats: usize = channels.iter().map(|c| c.count).sum();
        let ranges: usize = if multi {
            channels.iter().map(|c| 2 * c.count * c.components).sum()
        } else {
            0
        };
        let aux = mixed.unwrap_or_else(|| channels.iter().map(|c| c.count.div_ceil(8)).sum());
        let mut stripped = false;
        for s in 0..h.segment_count {
            let d = self.read_desc(dir, s);
            let frames = (h.logical_frames - s * h.segment_capacity()).min(h.segment_capacity());
            if self.word(dir as usize + s as usize * SEGMENT_DESC_WORDS) != frames {
                return Err(InvalidSegment("frame count or flags"));
            }
            let full = full_resident_mask(d.frame_count);
            let endpoints = 1 | (1 << (frames - 1));
            if d.resident_mask & !full != 0 || d.resident_mask & endpoints != endpoints {
                return Err(InvalidSegment("resident mask"));
            }
            stripped |= d.resident_mask != full;
            if u64::from(d.bits_per_frame) * u64::from(d.resident_mask.count_ones())
                != u64::from(d.animated_logical_bits)
            {
                return Err(InvalidSegment("logical bit length"));
            }
            check_array(pool, d.format_words_offset, formats.div_ceil(4) as u64)?;
            check_array(pool, d.range_words_offset, ranges.div_ceil(4) as u64)?;
            check_array(pool, d.prefix_words_offset, aux as u64)?;
            check_array(
                pool,
                d.animated_words_offset,
                u64::from(d.animated_logical_bits.div_ceil(32)),
            )?;
            self.check_padding(d.format_words_offset, formats as u32 * 8)?;
            self.check_padding(d.range_words_offset, ranges as u32 * 8)?;
            self.check_padding(d.animated_words_offset, d.animated_logical_bits)?;
            let mut prefix = d.prefix_words_offset as usize;
            if mixed.is_some() {
                for i in prefix..prefix + aux {
                    if self.word(i) & !full != 0 {
                        return Err(InvalidScalarSection("mixed step mask"));
                    }
                }
            }
            let mut format = d.format_words_offset as usize * 4;
            let mut range = d.range_words_offset as usize * 4;
            let mut bits = 0;
            for c in channels {
                for i in 0..c.count {
                    if mixed.is_none() && i % 8 == 0 {
                        if self.word(prefix) != bits {
                            return Err(InvalidSegment("prefix sum"));
                        }
                        prefix += 1;
                    }
                    let byte = self.byte(format);
                    format += 1;
                    let size = format_byte_bits(byte, c.rotation, c.components as u32, multi)
                        .ok_or(InvalidSegment("format byte"))?;
                    let width = byte & 31;
                    if multi {
                        self.validate_slot(range, c.components, width)?;
                        range += 2 * c.components;
                    }
                    // At most 3 * MAX_JOINTS tracks with at most 128 bits each.
                    if bits + size > d.bits_per_frame {
                        return Err(InvalidSegment("frame overflow"));
                    }
                    if matches!(width, WIDTH_RAW | WIDTH_QUAT_F32) {
                        self.validate_raw(&d, bits, size, c.rotation)?;
                    }
                    bits += size;
                }
            }
            if bits != d.bits_per_frame {
                return Err(InvalidSegment("frame bit count"));
            }
        }
        Ok(stripped)
    }
    fn validate_slot(&self, p: usize, k: usize, width: u8) -> Result<(), ClipError> {
        match width {
            WIDTH_SEG_CONST => {}
            WIDTH_RAW | WIDTH_QUAT_F32 => {
                if (p..p + 2 * k).any(|i| self.byte(i) != 0) {
                    return Err(NonZeroReservedBits);
                }
            }
            _ => {
                for i in p..p + k {
                    if u16::from(self.byte(i)) + u16::from(self.byte(i + k)) > 255 {
                        return Err(InvalidNumericData("segment range"));
                    }
                }
            }
        }
        Ok(())
    }
    fn validate_raw(
        &self,
        d: &SegmentDesc,
        offset: u32,
        size: u32,
        rotation: bool,
    ) -> Result<(), ClipError> {
        for rank in 0..d.resident_mask.count_ones() {
            let start = rank * d.bits_per_frame + offset;
            let mut values = [0.0; 4];
            for i in 0..size / 32 {
                let bits = read_lsb_bits(
                    self.bytes,
                    d.animated_words_offset,
                    d.animated_logical_bits,
                    start + 32 * i,
                    32,
                )
                .ok_or(InvalidSegment("raw data"))?;
                let x = f32::from_bits(bits);
                if !math::is_safe_finite_f32(x) {
                    return Err(InvalidNumericData("raw sample"));
                }
                values[i as usize] = x;
            }
            if rotation {
                check_rotation(values, size == 128)?;
            }
        }
        Ok(())
    }
    fn validate_root(&self) -> Result<(), ClipError> {
        let sec = self.sections[5];
        if sec.is_empty() {
            return Ok(());
        }
        if u64::from(sec.len_words) != 12 + 7 * u64::from(self.header.logical_frames) {
            return Err(InvalidRootMotion("length"));
        }
        let base = sec.offset_words as usize;
        if self.word(base) & !1 != 0 || (base + 8..base + 12).any(|i| self.word(i) != 0) {
            return Err(NonZeroReservedBits);
        }
        for p in
            core::iter::once(base + 1).chain((base + 12..base + sec.len_words as usize).step_by(7))
        {
            for i in p..p + 3 {
                self.safe_float(i)?;
            }
            check_rotation(
                [
                    self.safe_float(p + 3)?,
                    self.safe_float(p + 4)?,
                    self.safe_float(p + 5)?,
                    self.safe_float(p + 6)?,
                ],
                true,
            )?;
        }
        Ok(())
    }
    fn tlvs(&self) -> impl Iterator<Item = Result<(u32, usize, usize), ClipError>> + '_ {
        let sec = self.sections[7];
        let mut pos = sec.offset_words as usize;
        let end = pos + sec.len_words as usize;
        core::iter::from_fn(move || {
            if pos == end {
                return None;
            }
            let p = pos;
            pos = end;
            if end - p < 2 {
                return Some(Err(InvalidMetadata("TLV header")));
            }
            let len = self.word(p + 1) as usize;
            if len > end - p - 2 {
                return Some(Err(InvalidMetadata("TLV length")));
            }
            pos = p + 2 + len;
            Some(Ok((self.word(p), p + 2, len)))
        })
    }
    fn validate_metadata(&self) -> Result<(), ClipError> {
        for record in self.tlvs() {
            let (tag, p, len) = record?;
            match tag {
                tlv_tag::BNDS => {
                    if len != 4 * self.header.segment_count as usize {
                        return Err(InvalidMetadata("BNDS length"));
                    }
                    for i in 0..len {
                        if self.safe_float(p + i)? < 0.0 && i % 4 == 3 {
                            return Err(InvalidMetadata("negative radius"));
                        }
                    }
                }
                tlv_tag::BFSL => self.validate_bfs(p, len)?,
                _ => {}
            }
        }
        Ok(())
    }
    fn validate_bfs(&self, p: usize, len: usize) -> Result<(), ClipError> {
        let n = self.header.joint_count as usize;
        if len < 2
            || self.word(p + 1) as usize != n
            || len as u64 != 4 + u64::from(self.word(p)) + n.div_ceil(2) as u64
        {
            return Err(InvalidMetadata("BFSL dimensions"));
        }
        let end = p + 4 + self.word(p) as usize;
        if self.word(p + 2) != 0
            || self.word(end - 1) as usize != n
            || (p + 3..end).any(|i| self.word(i) < self.word(i - 1))
        {
            return Err(InvalidMetadata("BFSL levels"));
        }
        let mut seen = [0u64; 1024];
        for i in 0..n {
            let j = read_u16_le(self.bytes, end * 4 + i * 2).unwrap() as usize;
            let bit = 1 << (j % 64);
            if j >= n || seen[j / 64] & bit != 0 {
                return Err(InvalidMetadata("BFSL permutation"));
            }
            seen[j / 64] |= bit;
        }
        self.check_padding(end as u32, n as u32 * 16)
    }
    /// Find the first TLV of a given tag, returning absolute payload word offset and length.
    pub fn find_tlv(&self, tag: u32) -> Option<(usize, usize)> {
        self.tlvs().find_map(|entry| {
            let (t, p, len) = entry.ok()?;
            (tag == t).then_some((p, len))
        })
    }
    /// Optional object-space bounding sphere for a segment.
    pub fn segment_bounds(&self, index: u32) -> Option<BoundingSphere> {
        if index >= self.header.segment_count {
            return None;
        }
        let p = self.find_tlv(tlv_tag::BNDS)?.0 + 4 * index as usize;
        Some(BoundingSphere {
            center: Vec3::new(self.float(p), self.float(p + 1), self.float(p + 2)),
            radius: self.float(p + 3),
        })
    }
    /// Optional BFS depth schedule.
    pub fn bfs_schedule(&self) -> Option<BfsScheduleView<'a>> {
        let (base_word, _) = self.find_tlv(tlv_tag::BFSL)?;
        Some(BfsScheduleView {
            bytes: self.bytes,
            base_word,
            max_depth: self.word(base_word),
            joint_count: self.word(base_word + 1),
        })
    }
}

fn check_rotation(v: [f32; 4], full: bool) -> Result<(), ClipError> {
    if full {
        let q = Quat::from_array(v);
        let norm = math::quat_dot(q, q);
        if !norm.is_finite() || norm <= 1e-12 {
            return Err(InvalidNumericData("zero or non-finite quaternion"));
        }
    } else {
        let sq = math::vec3_length_sq(Vec3::new(v[0], v[1], v[2]));
        if !sq.is_finite() || sq > 1.0 + 1e-4 {
            return Err(InvalidNumericData("dropped quaternion"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    extern crate std;
    use self::std::{vec, vec::Vec};
    use super::*;
    use crate::{SampleError, time::*, types::*};
    use required_features::*;

    const JOINTS: usize = 35;
    const ANIM: usize = 33;
    const BINDING: ClipBindingRef<'static> = ClipBindingRef::Identity {
        joint_count: JOINTS,
    };

    fn section(w: &mut [u32], id: usize, base: usize) {
        w[16 + 2 * id] = base as u32;
        w[17 + 2 * id] = (w.len() - base) as u32;
    }
    fn bytes(words: &[u32]) -> Vec<u8> {
        let mut data: Vec<_> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
        let hash = compute_content_hash(&data);
        data[60..64].copy_from_slice(&hash.to_le_bytes());
        data
    }
    fn packed(w: &mut Vec<u32>, data: &[u8]) -> u32 {
        let p = w.len();
        w.resize(p + data.len().div_ceil(4), 0);
        for (i, &x) in data.iter().enumerate() {
            w[p + i / 4] |= u32::from(x) << (8 * (i % 4));
        }
        p as u32
    }
    // Independent bit-at-a-time reference packer, including unaligned raw floats.
    fn push_bits(w: &mut Vec<u32>, bits: &mut u32, value: u32, width: u8) {
        for i in 0..width {
            if *bits % 32 == 0 {
                w.push(0);
            }
            *w.last_mut().unwrap() |= ((value >> i) & 1) << (*bits % 32);
            *bits += 1;
        }
    }
    fn transforms(w: &mut Vec<u32>, frames: u32, cap: u32, k: usize) {
        let start = w.len();
        for _ in 0..3 {
            w.extend([0xaaaa_aaaa, 0xaaaa_aaaa, 6]);
        }
        for _ in 0..3 {
            w.extend([2, 0]);
        }
        for _ in 0..3 {
            w.extend([0, 32 << 16]);
        }
        section(w, 0, start);
        let start = w.len();
        w.extend([2, 0, 0, 0, 1f32.to_bits(), 2f32.to_bits(), 3f32.to_bits()]);
        w.extend((0..k).map(|i| (2.0 + i as f32).to_bits()));
        section(w, 1, start);
        let start = w.len();
        for n in [4, 3, k] {
            for _ in 0..ANIM {
                w.extend((0..n).map(|i| (0.01 * (i + 1) as f32).to_bits()));
                w.extend((0..n).map(|_| 0.25f32.to_bits()));
            }
        }
        section(w, 2, start);
        let dir = w.len();
        let count = frames.div_ceil(cap);
        w.resize(dir + 8 * count as usize, 0);
        section(w, 3, dir);
        let pool = w.len();
        for s in 0..count {
            let d = dir + 8 * s as usize;
            let n = (frames - s * cap).min(cap);
            let mask = 1 | (1 << (n - 1));
            let mut formats = vec![];
            let mut slots = vec![];
            let mut prefixes = vec![];
            let mut total = 0;
            for (ch, components) in [3, 3, k].into_iter().enumerate() {
                for i in 0..ANIM {
                    if i % 8 == 0 {
                        prefixes.push(total);
                    }
                    let width = match (ch, i) {
                        (0, 0) => 30,
                        (_, 0 | 1) => 31,
                        _ => [1, 8, 16, 23, if count > 1 { 0 } else { 31 }][(i + s as usize) % 5],
                    };
                    let axis = if ch == 0 && width != 30 {
                        (i as u8 + s as u8) % 4
                    } else {
                        0
                    };
                    formats.push(width | (axis << 5));
                    total += match width {
                        30 => 128,
                        31 => 32 * components as u32,
                        _ => u32::from(width) * components as u32,
                    };
                    if count > 1 {
                        if width == 0 {
                            slots.extend(vec![255; 2 * components]);
                        } else {
                            slots.extend(vec![0; components]);
                            slots.extend(vec![if width >= 30 { 0 } else { 255 }; components]);
                        }
                    }
                }
            }
            w[d] = n;
            w[d + 1] = mask;
            w[d + 2] = total;
            w[d + 3] = packed(w, &formats);
            if count > 1 {
                w[d + 4] = packed(w, &slots);
            }
            w[d + 5] = w.len() as u32;
            w.extend(prefixes);
            w[d + 6] = w.len() as u32;
            let mut bits = 0;
            for local in 0..n {
                if mask & (1 << local) == 0 {
                    continue;
                }
                let f = (s * cap + local) as f32;
                for (i, format) in formats.iter().enumerate() {
                    let ch = i / ANIM;
                    let width = format & 31;
                    let components = if width == 30 { 4 } else { [3, 3, k][ch] };
                    for c in 0..components {
                        if width >= 30 {
                            let raw = match ch {
                                0 => [0.0, 0.0, 0.01 * f, 1.0][c],
                                1 => f + c as f32,
                                _ => 2.0 + c as f32 + f,
                            };
                            push_bits(w, &mut bits, raw.to_bits(), 32);
                        } else {
                            push_bits(
                                w,
                                &mut bits,
                                if local == 0 { 0 } else { (1 << width) - 1 },
                                width,
                            );
                        }
                    }
                }
            }
            w[d + 7] = bits;
        }
        section(w, 4, pool);
    }
    fn roots(w: &mut Vec<u32>, frames: u32) {
        let p = w.len();
        w.extend([
            0,
            (frames as f32).to_bits(),
            0,
            0,
            0,
            0,
            0,
            1f32.to_bits(),
            0,
            0,
            0,
            0,
        ]);
        for i in 0..frames {
            w.extend([(i as f32).to_bits(), 0, 0, 0, 0, 0, 1f32.to_bits()]);
        }
        section(w, 5, p);
    }
    fn scalars(w: &mut Vec<u32>, frames: u32, cap: u32) {
        let p = w.len();
        w.extend([35 | (1 << 16), 4 | (1 << 16), (p + 8) as u32, 0, 0, 0, 0, 0]);
        let mut meta = [0; 35];
        meta[..5].copy_from_slice(&[0, 1, 2, 6, 10]);
        meta[34] = 2;
        packed(w, &meta);
        w.extend([0, 1 | (3 << 16), 0, 1]);
        w[p + 3] = w.len() as u32;
        w.push(42f32.to_bits());
        w[p + 4] = w.len() as u32;
        for _ in 0..4 {
            w.extend([0, 1f32.to_bits()]);
        }
        let dir = w.len();
        w[p + 5] = dir as u32;
        let count = frames.div_ceil(cap);
        w.resize(dir + 8 * count as usize, 0);
        for s in 0..count {
            let d = dir + 8 * s as usize;
            let n = (frames - s * cap).min(cap);
            let mask = 1 | (1 << (n - 1)) | if n >= 3 { 4 } else { 0 };
            w[d] = n;
            w[d + 1] = mask;
            w[d + 2] = 97;
            w[d + 3] = packed(w, &[31, 1, 31, 31]);
            if count > 1 {
                w[d + 4] = packed(w, &[0, 0, 0, 255, 0, 0, 0, 0]);
            }
            w[d + 5] = w.len() as u32;
            w.push(1);
            w[d + 6] = w.len() as u32;
            let mut bits = 0;
            for i in 0..n {
                if mask & (1 << i) != 0 {
                    let f = (s * cap + i) as f32;
                    push_bits(w, &mut bits, f.to_bits(), 32);
                    push_bits(w, &mut bits, u32::from(i > 0), 1);
                    push_bits(w, &mut bits, (2.0 * f).to_bits(), 32);
                    push_bits(w, &mut bits, (3.0 * f).to_bits(), 32);
                }
            }
            w[d + 7] = bits;
        }
        section(w, 6, p);
    }
    fn fixture(frames: u32, shift: u32, uniform: bool) -> Vec<u32> {
        let cap = 1 << shift;
        let segments = frames.div_ceil(cap);
        let mut w = vec![0; 32];
        w[0] = MAGIC;
        w[1] = 1 << 16;
        w[3] = LOOP_WRAP | HAS_ANIMATED_SCALE | HAS_ROOT_MOTION | HAS_SCALAR_CURVES;
        if frames > 2 {
            w[3] |= HAS_STRIPPED_FRAMES;
        }
        if uniform {
            w[3] |= UNIFORM_SCALE;
        }
        w[4] = optional_flags::HAS_METADATA | 0x8000_0000;
        w[5] = JOINTS as u32 | (35 << 16);
        w[6] = frames;
        w[7] = 4;
        w[8] = 1;
        w[9] = segments;
        w[10] = shift;
        w[13] = 33 | (33 << 16);
        w[14] = 33 | (1 << 16);
        transforms(&mut w, frames, cap, if uniform { 1 } else { 3 });
        roots(&mut w, frames);
        scalars(&mut w, frames, cap);
        let p = w.len();
        w.extend([123, 1, 789, tlv_tag::BNDS, 4 * segments]);
        for _ in 0..segments {
            w.extend([0, 0, 0, 5f32.to_bits()]);
        }
        w.extend([tlv_tag::BFSL, 23, 1, 35, 0, 1, 35]);
        for j in (0..35).step_by(2) {
            w.push(j | if j == 34 { 0 } else { (j + 1) << 16 });
        }
        section(&mut w, 7, p);
        w.resize(w.len().next_multiple_of(4), 0);
        w[2] = w.len() as u32;
        w
    }
    struct Sink([Transform; JOINTS]);
    impl PoseWriter for Sink {
        fn write_translation(&mut self, j: usize, v: Vec3) {
            self.0[j].translation = v;
        }
        fn write_rotation(&mut self, j: usize, v: Quat) {
            self.0[j].rotation = v;
        }
        fn write_scale(&mut self, j: usize, v: Vec3) {
            self.0[j].scale = v;
        }
    }
    fn bits(t: Transform) -> [u32; 10] {
        let mut a = [0; 10];
        a[..3].copy_from_slice(&t.translation.to_array().map(f32::to_bits));
        a[3..7].copy_from_slice(&t.rotation.to_array().map(f32::to_bits));
        a[7..].copy_from_slice(&t.scale.to_array().map(f32::to_bits));
        a
    }
    #[test]
    fn all_widths_unaligned_pose_sinks_and_boundaries() {
        for shift in [4, 5] {
            for n in [1, 1 << shift, (1 << shift) + 4] {
                for uniform in [false, true] {
                    let mut data = vec![0xab];
                    data.extend(bytes(&fixture(n, shift, uniform)));
                    let clip = ClipView::parse(&data[1..]).unwrap();
                    let mut tr = [TrBlock8::ZERO; 5];
                    let mut sc = [ScaleBlock8::ZERO; 5];
                    let mut pose = LocalPoseMut::try_new(JOINTS, &mut tr, Some(&mut sc)).unwrap();
                    let mut sink = Sink([Transform::IDENTITY; JOINTS]);
                    for f in 0..=n {
                        let t = SampleTime::new(f, 32768);
                        clip.sample_pose(t, BINDING, None, &mut pose).unwrap();
                        clip.sample_pose_writer(t, BINDING, None, &mut sink)
                            .unwrap();
                        for (i, &written) in sink.0.iter().enumerate() {
                            let joint = clip.sample_joint(t, i, None).unwrap();
                            assert!(joint.is_finite());
                            assert_eq!(bits(joint), bits(written));
                            assert_eq!(bits(joint), bits(pose.as_ref().transform(i)));
                        }
                        let expected = if n == 1 {
                            0.0
                        } else if f == n - 1 {
                            (n - 1) as f32 * 0.5
                        } else {
                            (f % n) as f32 + 0.5
                        };
                        assert!((sink.0[0].translation.x - expected).abs() < 1e-5);
                        assert!(
                            (sink.0[0].scale.z - expected - if uniform { 2.0 } else { 4.0 }).abs()
                                < 1e-5
                        );
                        assert_eq!(sink.0[33].translation, Vec3::new(1.0, 2.0, 3.0));
                        assert_eq!(sink.0[33].rotation, Quat::from_xyzw(0.0, 1.0, 0.0, 0.0));
                        assert_eq!(sink.0[34], Transform::IDENTITY);
                    }
                    assert!(!pose.all_scales_unit());
                    assert_eq!(pose.as_ref().tr_blocks()[4].rw[7], 1.0);
                    assert_eq!(pose.as_ref().scale_blocks().unwrap()[4].sz[7], 1.0);
                    let mut no_scale = LocalPoseMut::try_new(JOINTS, &mut tr, None).unwrap();
                    assert_eq!(
                        clip.sample_pose(SampleTime::ZERO, BINDING, None, &mut no_scale),
                        Err(SampleError::MissingScaleStorage)
                    );
                }
            }
        }
    }

    #[test]
    fn reordered_streams_match_random_access_across_segment_seams() {
        let mut w = fixture(20, 4, true);
        let classes = w[16] as usize;
        // Interleave each channel's constant and default with animated tracks.
        for channel in 0..3 {
            let base = classes + channel * 3;
            let shift = channel * 8;
            w[base] = (w[base] & !(15 << shift)) | (1 << shift);
            w[base + 2] = 0b10_10_10;
            w[classes + 15 + 2 * channel + 1] = 1 | (30 << 16);
        }
        let data = bytes(&w);
        let clip = ClipView::parse(&data).unwrap();
        let map: [u16; JOINTS] = core::array::from_fn(|i| (JOINTS - 1 - i) as u16);
        let binding = ClipBindingRef::Mapped {
            target_joint_count: JOINTS,
            track_to_joint: &map,
            missing_policy: MissingJointPolicy::Preserve,
            coverage_mask: None,
        };
        let mut tr = [TrBlock8::IDENTITY; 5];
        let mut sc = [ScaleBlock8::IDENTITY; 5];
        let mut pose = LocalPoseMut::try_new(JOINTS, &mut tr, Some(&mut sc)).unwrap();
        let mut sink = Sink([Transform::IDENTITY; JOINTS]);
        let mut velocities = [JointVelocity::ZERO; JOINTS];
        for frame in [0, 14, 15, 16, 19] {
            let t = SampleTime::new(frame, 45789);
            clip.sample_pose_writer(t, binding, None, &mut sink)
                .unwrap();
            clip.sample_pose(t, binding, None, &mut pose).unwrap();
            for (i, &joint) in map.iter().enumerate() {
                let expected = bits(clip.sample_joint(t, i, None).unwrap());
                assert_eq!(bits(sink.0[joint as usize]), expected);
                assert_eq!(bits(pose.as_ref().transform(joint as usize)), expected);
            }
            clip.sample_with_velocity(t, binding, None, &mut pose, &mut velocities[..])
                .unwrap();
            for (j, &transform) in sink.0.iter().enumerate() {
                assert_eq!(bits(pose.as_ref().transform(j)), bits(transform));
            }
        }
    }

    #[test]
    fn physical_axes_and_segment_constants() {
        let data = bytes(&fixture(20, 4, false));
        let clip = ClipView::parse(&data).unwrap();
        for i in 2..ANIM {
            let t = clip.sample_joint(SampleTime::ZERO, i, None).unwrap();
            let axis = DroppedAxis::from_u8((i % 4) as u8).unwrap();
            let bias = if i % 5 == 4 { 0.25 } else { 0.0 };
            let kept = axis
                .kept_xyzw_indices()
                .map(|a| 0.01 * (a + 1) as f32 + bias);
            assert_eq!(t.rotation, math::quat_reconstruct_dropped(kept, axis));
            assert_eq!(t.translation.x, 0.01 + bias);
        }
        let mut rounded_up = 0;
        for min in 0..=255u8 {
            let ext = 255 - min;
            if min as f32 * INV_255 + ext as f32 * INV_255 > 1.0 {
                rounded_up += 1;
            }
            for v in [0.0, 0.5, 1.0] {
                assert!((0.0..=1.0).contains(&math::remap_segment_u8(v, min, ext)));
            }
        }
        assert_eq!(rounded_up, 126);
    }
    #[test]
    fn clocks_round_carry_wrap_and_clamp() {
        let data = bytes(&fixture(16, 4, true));
        let mut h = *ClipView::parse(&data).unwrap().header();
        assert_eq!(
            sample_time_from_ticks(&h, 1, 3),
            Ok(SampleTime::new(1, 21845))
        );
        assert_eq!(
            sample_time_from_ticks(&h, u64::MAX, u64::MAX),
            Ok(SampleTime::new(4, 0))
        );
        assert_eq!(
            root_time_from_ticks(&h, -1, 3),
            Ok(RootTime::new(-1, SampleTime::new(14, 43690)))
        );
        assert_eq!(
            root_time_from_ticks(&h, 35u64, 4),
            Ok(RootTime::new(2, SampleTime::new(3, 0)))
        );
        assert_eq!(
            sample_time_from_ticks(&h, 0, 0),
            Err(SampleError::InvalidTime)
        );
        assert_eq!(
            root_time_from_seconds_f64(&h, -4.125),
            Ok(RootTime::new(-2, SampleTime::new(15, 32768)))
        );
        assert_eq!(
            root_time_from_seconds_f64(&h, 4.0 - 1.0 / 524288.0),
            Ok(RootTime::new(1, SampleTime::ZERO))
        );
        assert_eq!(
            sample_time_from_seconds_f64(&h, -1.0 / 1048576.0),
            Ok(SampleTime::ZERO)
        );
        assert_eq!(
            sample_time_from_seconds_f64(&h, f64::MAX),
            Ok(SampleTime::ZERO)
        );
        assert_eq!(
            root_time_from_seconds_f64(&h, f64::MAX),
            Err(SampleError::InvalidTime)
        );
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                sample_time_from_seconds_f64(&h, x),
                Err(SampleError::InvalidTime)
            );
        }
        h.required_features &= !LOOP_WRAP;
        assert_eq!(root_time_from_seconds_f64(&h, -1.0), Ok(RootTime::ZERO));
        assert_eq!(
            root_time_from_seconds_f64(&h, f64::MAX),
            Ok(RootTime::new(0, SampleTime::new(15, 0)))
        );
        assert_eq!(
            sample_time_from_ticks(&h, u64::MAX, 1),
            Ok(SampleTime::new(15, 0))
        );
        h.logical_frames = 1;
        assert_eq!(
            sample_time_from_seconds_f64(&h, 0.125),
            Ok(SampleTime::ZERO)
        );
        h.logical_frames = 0;
        assert_eq!(
            sample_time_from_ticks(&h, 0, 1),
            Err(SampleError::EmptyClip)
        );
    }
    #[test]
    fn binding_policies_and_rest_resolution() {
        let mut map = core::array::from_fn::<_, JOINTS, _>(|i| (JOINTS - i) as u16);
        let mut rest_tr = [TrBlock8::IDENTITY; 5];
        rest_tr[0].tx[0] = 10.0;
        rest_tr[0].tx[1] = 11.0;
        let rest = LocalPoseRef::try_new(JOINTS + 1, &rest_tr, None, true).unwrap();
        for source in 0..=2 {
            let mut w = fixture(3, 4, true);
            w[10] |= source << 8;
            let data = bytes(&w);
            let clip = ClipView::parse(&data).unwrap();
            if source == 1 {
                assert_eq!(
                    clip.sample_joint(SampleTime::ZERO, 34, None),
                    Err(SampleError::MissingRestPose)
                );
            }
            assert!(clip.sample_joint(SampleTime::ZERO, 0, None).is_ok());
            for policy in [
                MissingJointPolicy::FillRest,
                MissingJointPolicy::ZeroWeightMask,
                MissingJointPolicy::IdentityAdditive,
                MissingJointPolicy::Preserve,
            ] {
                let binding = ClipBindingRef::Mapped {
                    target_joint_count: JOINTS + 1,
                    track_to_joint: &map,
                    missing_policy: policy,
                    coverage_mask: None,
                };
                let mut tr = [TrBlock8::IDENTITY; 5];
                let mut sc = [ScaleBlock8::IDENTITY; 5];
                tr[0].tx[0] = 5.0;
                let mut pose = LocalPoseMut::try_new(JOINTS + 1, &mut tr, Some(&mut sc)).unwrap();
                if policy == MissingJointPolicy::FillRest {
                    assert_eq!(
                        clip.sample_pose(SampleTime::ZERO, binding, None, &mut pose),
                        Err(SampleError::MissingRestPose)
                    );
                }
                clip.sample_pose(SampleTime::ZERO, binding, Some(rest), &mut pose)
                    .unwrap();
                assert_eq!(
                    pose.as_ref().translation(0).x,
                    match policy {
                        MissingJointPolicy::FillRest => 10.0,
                        MissingJointPolicy::Preserve => 5.0,
                        _ => 0.0,
                    }
                );
                assert_eq!(
                    pose.as_ref().translation(1).x,
                    if source == 1 { 11.0 } else { 0.0 }
                );
                assert_eq!(
                    pose.as_ref().transform(JOINTS),
                    clip.sample_joint(SampleTime::ZERO, 0, None).unwrap()
                );
            }
        }
        map[1] = map[0];
        let binding = ClipBindingRef::Mapped {
            target_joint_count: JOINTS + 1,
            track_to_joint: &map,
            missing_policy: MissingJointPolicy::Preserve,
            coverage_mask: None,
        };
        let data = bytes(&fixture(1, 4, true));
        let clip = ClipView::parse(&data).unwrap();
        let mut sink = Sink([Transform::IDENTITY; JOINTS]);
        assert_eq!(
            clip.sample_pose_writer(SampleTime::ZERO, binding, None, &mut sink),
            Err(SampleError::IncompatibleBinding)
        );
    }
    #[test]
    fn velocity_lengths_are_checked_before_either_output_changes() {
        let data = bytes(&fixture(2, 4, true));
        let clip = ClipView::parse(&data).unwrap();
        let mut tr = [TrBlock8::IDENTITY; 5];
        let mut sc = [ScaleBlock8::IDENTITY; 5];
        let mut pose = LocalPoseMut::try_new(JOINTS, &mut tr, Some(&mut sc)).unwrap();
        let mut v = [JointVelocity::ZERO; JOINTS + 1];
        for actual in [JOINTS - 1, JOINTS + 1] {
            let err = Err(SampleError::LengthMismatch {
                expected: JOINTS,
                actual,
            });
            assert_eq!(
                clip.sample_with_velocity(
                    SampleTime::ZERO,
                    BINDING,
                    None,
                    &mut pose,
                    &mut v[..actual]
                ),
                err
            );
            assert_eq!(
                clip.sample_smoothed_velocity(SampleTime::ZERO, 1, BINDING, None, &mut v[..actual]),
                err
            );
            assert_eq!(pose.as_ref().transform(0), Transform::IDENTITY);
            assert_eq!(v, [JointVelocity::ZERO; JOINTS + 1]);
        }
    }

    #[test]
    fn raw_velocity_subtracts_in_binary64_before_division() {
        let mut w = fixture(2, 4, false);
        w[3] &= !LOOP_WRAP;
        w[7] = 1;
        let desc = w[22] as usize;
        let translation_bit = w[w[desc + 5] as usize + ANIM.div_ceil(8)];
        for (frame, x) in [-2e38f32, 2e38].into_iter().enumerate() {
            let start = translation_bit + frame as u32 * w[desc + 2];
            for i in 0..32 {
                let bit = start + i;
                let word = w[desc + 6] as usize + (bit / 32) as usize;
                w[word] = (w[word] & !(1 << (bit % 32))) | (((x.to_bits() >> i) & 1) << (bit % 32));
            }
        }
        let mut tr = [TrBlock8::IDENTITY; 5];
        let mut sc = [ScaleBlock8::IDENTITY; 5];
        let mut pose = LocalPoseMut::try_new(JOINTS, &mut tr, Some(&mut sc)).unwrap();
        let mut v = [JointVelocity::ZERO; JOINTS];
        for seconds in [2, 1] {
            w[8] = seconds;
            let data = bytes(&w);
            let clip = ClipView::parse(&data).unwrap();
            let expected = if seconds == 2 {
                Ok(())
            } else {
                Err(SampleError::InvalidTime)
            };
            assert_eq!(
                clip.sample_with_velocity(SampleTime::ZERO, BINDING, None, &mut pose, &mut v[..]),
                expected
            );
            if seconds == 2 {
                assert_eq!(v[0].linear.x, 2e38);
            }
            v.fill(JointVelocity::ZERO);
            assert_eq!(
                clip.sample_smoothed_velocity(SampleTime::ZERO, 1, BINDING, None, &mut v[..]),
                expected
            );
            if seconds == 2 {
                assert_eq!(v[0].linear.x, 2e38);
            }
        }
    }

    #[test]
    fn sparse_interval_analytic_and_smoothed_velocity() {
        let mut w = fixture(20, 4, false);
        w[3] &= !LOOP_WRAP;
        let data = bytes(&w);
        let clip = ClipView::parse(&data).unwrap();
        let time = SampleTime::new(6, 32768);
        let pair =
            resolve_sample_pair(clip.header(), |s| clip.segment_desc(s).unwrap(), time).unwrap();
        assert_eq!(
            (pair.rank0, pair.rank1, pair.frame_span, pair.alpha),
            (0, 1, 15, 6.5 / 15.0)
        );
        let mut v = [JointVelocity::ZERO; JOINTS];
        let mut tr = [TrBlock8::IDENTITY; 5];
        let mut sc = [ScaleBlock8::IDENTITY; 5];
        let mut pose = LocalPoseMut::try_new(JOINTS, &mut tr, Some(&mut sc)).unwrap();
        clip.sample_with_velocity(time, BINDING, None, &mut pose, &mut v[..])
            .unwrap();
        for i in 0..JOINTS {
            assert_eq!(
                bits(pose.as_ref().transform(i)),
                bits(clip.sample_joint(time, i, None).unwrap())
            );
        }
        assert_eq!(v[0].linear, Vec3::splat(4.0));
        assert_eq!(v[1], JointVelocity::ZERO);
        assert_eq!(pose.as_ref().translation(1).x, 0.0);
        let q = pose.as_ref().rotation(0);
        let omega = v[0].angular;
        let predicted = math::quat_mul(Quat::from_xyzw(omega.x, omega.y, omega.z, 0.0), q) * 0.5;
        let rot = |fraction| {
            clip.sample_joint(SampleTime::new(6, fraction), 0, None)
                .unwrap()
                .rotation
        };
        let measured = (rot(33792) - rot(31744)) * (4.0 * 32.0);
        for (a, b) in predicted.to_array().into_iter().zip(measured.to_array()) {
            assert!((a - b).abs() < 2e-5);
        }
        clip.sample_smoothed_velocity(time, 2, BINDING, None, &mut v[..])
            .unwrap();
        assert!((v[0].linear.x - 4.0).abs() < 1e-5);
        assert!((v[0].angular.z - omega.z).abs() < 0.0001);
        assert_eq!(v[1], JointVelocity::ZERO);
        let end = SampleTime::new(u32::MAX, u16::MAX);
        clip.sample_smoothed_velocity(end, 2, BINDING, None, &mut v[..])
            .unwrap();
        assert_eq!(v[0].linear.x, 4.0);
        clip.sample_with_velocity(end, BINDING, None, &mut pose, &mut v[..])
            .unwrap();
        assert_eq!(v, [JointVelocity::ZERO; JOINTS]);
    }
    #[test]
    fn single_frame_root_fraction_is_independent_of_static_tracks() {
        let mut w = fixture(1, 4, true);
        w[7] = 1;
        let root = w[26] as usize;
        w[root + 1] = 4f32.to_bits();
        let half = SampleTime::new(0, 32768);
        for (wrap, step) in [(true, false), (true, true), (false, false)] {
            w[root] = u32::from(step);
            if !wrap {
                w[3] &= !LOOP_WRAP;
            }
            let data = bytes(&w);
            let clip = ClipView::parse(&data).unwrap();
            let pair = resolve_sample_pair(clip.header(), |s| clip.segment_desc(s).unwrap(), half)
                .unwrap();
            assert_eq!(
                (
                    pair.seg0,
                    pair.rank0,
                    pair.local_frame0,
                    pair.seg1,
                    pair.rank1,
                    pair.local_frame1,
                    pair.frame_span,
                    pair.alpha
                ),
                (0, 0, 0, 0, 0, 0, 0, 0.0)
            );
            assert_eq!(
                clip.sample_scalar(half, 2),
                clip.sample_scalar(SampleTime::ZERO, 2)
            );
            assert_eq!(
                clip.sample_joint(half, 0, None),
                clip.sample_joint(SampleTime::ZERO, 0, None)
            );
            let x = if wrap && !step { 2.0 } else { 0.0 };
            assert_eq!(clip.sample_root(half).unwrap().0.x, x);
            for tick in [-1, 1] {
                let time =
                    root_time_from_seconds_f64(clip.header(), f64::from(tick) * 0.5).unwrap();
                assert_eq!(root_time_from_ticks(clip.header(), tick, 2), Ok(time));
                let cycle = if wrap && tick < 0 { -1 } else { 0 };
                assert_eq!(
                    time,
                    RootTime::new(cycle, if wrap { half } else { SampleTime::ZERO })
                );
                let delta = clip.sample_root_delta(RootTime::ZERO, time).unwrap();
                assert_eq!(delta.translation, Vec3::X * (x + cycle as f32 * 4.0));
            }
        }
    }

    #[test]
    fn root_relative_delta_retains_small_displacements_and_bounded_powers() {
        let mut w = fixture(2, 4, true);
        let root = w[26] as usize;
        w[root + 1] = 0;
        for p in [root + 12, root + 19] {
            w[p] = 100_000f32.to_bits();
            w[p + 5] = 0.5f32.to_bits();
            w[p + 6] = 0.866_025_4f32.to_bits();
        }
        w[root + 20] = 0.001f32.to_bits();
        let data = bytes(&w);
        let clip = ClipView::parse(&data).unwrap();
        let delta = |cycle| {
            clip.sample_root_delta(RootTime::ZERO, RootTime::new(cycle, SampleTime::new(1, 0)))
                .unwrap()
        };
        let same = delta(0);
        assert_eq!(same, delta(1));
        assert!(
            math::vec3_length(same.translation - Vec3::new(0.000_866_025_4, 0.0005, 0.0)) < 1e-9
        );

        let mut w = fixture(1, 4, true);
        let root = w[26] as usize;
        w[root + 5] = core::f32::consts::FRAC_1_SQRT_2.to_bits();
        w[root + 6] = w[root + 5];
        w[root + 7] = 0;
        let data = bytes(&w);
        let clip = ClipView::parse(&data).unwrap();
        for cycle in [1 << 20, 1 << 30, -(1 << 30)] {
            let d = clip
                .sample_root_delta(RootTime::ZERO, RootTime::new(cycle, SampleTime::ZERO))
                .unwrap();
            assert!(math::vec3_length(d.translation) < 1e-5);
            assert_eq!(d.rotation.w.abs(), 1.0);
        }
        w[root + 1] = f32::MAX.to_bits();
        w[root + 5] = 0;
        w[root + 6] = 0;
        w[root + 7] = 1f32.to_bits();
        let data = bytes(&w);
        let clip = ClipView::parse(&data).unwrap();
        assert_eq!(
            clip.sample_root_delta(RootTime::ZERO, RootTime::new(2, SampleTime::ZERO)),
            Err(SampleError::InvalidTime)
        );
    }

    #[test]
    fn root_wrap_backward_step_and_signed_extremes() {
        let mut w = fixture(16, 4, true);
        let data = bytes(&w);
        let clip = ClipView::parse(&data).unwrap();
        let tail = SampleTime::new(15, 32768);
        assert_eq!(clip.sample_root(tail).unwrap().0.x, 15.5);
        for a in -3..=5 {
            for b in -3..=5 {
                let d = clip
                    .sample_root_delta(RootTime::new(a, tail), RootTime::new(b, SampleTime::ZERO))
                    .unwrap();
                assert_eq!(
                    d.translation,
                    Vec3::new((b - a) as f32 * 16.0 - 15.5, 0.0, 0.0)
                );
                assert_eq!(d.rotation, Quat::IDENTITY);
            }
        }
        let extreme = |cycle| RootTime::new(cycle, SampleTime::ZERO);
        for (a, b) in [(0, i32::MIN), (i32::MIN, i32::MAX), (i32::MAX, i32::MIN)] {
            let d = clip.sample_root_delta(extreme(a), extreme(b)).unwrap();
            assert_eq!(d.translation.x, (i64::from(b) - i64::from(a)) as f32 * 16.0);
        }
        let p = w[26] as usize;
        w[p] = 1;
        let data = bytes(&w);
        assert_eq!(
            ClipView::parse(&data)
                .unwrap()
                .sample_root(tail)
                .unwrap()
                .0
                .x,
            15.0
        );
        w[p] = 0;
        w[3] &= !LOOP_WRAP;
        let data = bytes(&w);
        let clip = ClipView::parse(&data).unwrap();
        assert_eq!(clip.sample_root(tail).unwrap().0.x, 15.0);
        assert_eq!(
            clip.sample_root_delta(extreme(-2), extreme(5)).unwrap(),
            RootMotionDelta::IDENTITY
        );
    }
    #[test]
    fn root_cycle_rotates_translation_in_start_axes() {
        let mut w = fixture(16, 4, true);
        let p = w[26] as usize;
        w[p + 6] = 1f32.to_bits();
        w[p + 7] = 0;
        let data = bytes(&w);
        let clip = ClipView::parse(&data).unwrap();
        let from = RootTime::new(-1, SampleTime::new(3, 0));
        let to = RootTime::new(2, SampleTime::new(5, 0));
        let d = clip.sample_root_delta(from, to).unwrap();
        assert_eq!(d.translation, Vec3::X * 8.0);
        assert_eq!(d.rotation.z.abs(), 1.0);
        let back = clip.sample_root_delta(to, from).unwrap();
        assert_eq!(
            math::quat_mul_vec3(d.rotation, back.translation) + d.translation,
            Vec3::ZERO
        );
    }
    #[test]
    fn scalar_modes_sparse_and_checkpoints() {
        for n in [16, 20] {
            let data = bytes(&fixture(n, 4, false));
            let clip = ClipView::parse(&data).unwrap();
            let mut values = [0.0; 35];
            for f in 0..n {
                let t = SampleTime::new(f, 32768);
                clip.sample_scalars(t, &mut values).unwrap();
                for (i, x) in values.iter().enumerate() {
                    assert_eq!(*x, clip.sample_scalar(t, i).unwrap());
                }
                let linear = if f == n - 1 {
                    f as f32 * 0.5
                } else {
                    f as f32 + 0.5
                };
                assert_eq!(values[0], 0.0);
                assert_eq!(values[1], 42.0);
                assert!((values[2] - linear).abs() < 1e-5);
                assert_eq!(values[3], if f % 16 < 2 { 0.0 } else { 1.0 });
                assert!(
                    (values[4]
                        - if f % 16 < 2 {
                            2.0 * (f / 16 * 16) as f32
                        } else {
                            2.0 * linear
                        })
                    .abs()
                        < 1e-5
                );
                assert!((values[34] - linear * 3.0).abs() < 1e-5);
            }
            assert!(matches!(
                clip.sample_scalar(SampleTime::ZERO, 35),
                Err(SampleError::TrackOutOfBounds { .. })
            ));
            assert!(matches!(
                clip.sample_scalars(SampleTime::ZERO, &mut []),
                Err(SampleError::LengthMismatch { .. })
            ));
        }
    }
    fn rejected(w: &[u32], index: usize, bad: u32) {
        let mut corrupt = w.to_vec();
        assert_ne!(corrupt[index], bad);
        corrupt[index] = bad;
        assert!(
            ClipView::parse(&bytes(&corrupt)).is_err(),
            "accepted word {index} = {bad:#x}"
        );
    }
    #[test]
    fn metadata_spheres_schedule_and_unknown_tags() {
        let w = fixture(20, 4, false);
        let data = bytes(&w);
        let clip = ClipView::parse(&data).unwrap();
        let meta = w[30] as usize;
        assert_eq!(clip.find_tlv(123), Some((meta + 2, 1)));
        assert_eq!(clip.find_tlv(42), None);
        assert_eq!(
            clip.segment_bounds(1),
            Some(BoundingSphere {
                center: Vec3::ZERO,
                radius: 5.0
            })
        );
        assert_eq!(clip.segment_bounds(2), None);
        assert!(clip.segment_desc(u32::MAX).is_none());
        let bfs = clip.bfs_schedule().unwrap();
        let p = bfs.raw_location().1;
        assert_eq!((bfs.max_depth(), bfs.joint_count()), (1, 35));
        assert_eq!(bfs.level_offset(0), Some(0));
        assert_eq!(bfs.level_offset(2), Some(35));
        assert_eq!(bfs.level_offset(usize::MAX), None);
        for i in 0..35 {
            assert_eq!(bfs.joint_at(i), Some(i as u16));
        }
        assert_eq!(bfs.joint_at(35), None);
        for (index, value) in [
            (meta + 1, u32::MAX),
            (meta + 4, 7),
            (meta + 8, (-1.0f32).to_bits()),
            (p - 1, 0),
            (p, u32::MAX),
            (p + 1, 1),
            (p + 2, 1),
            (p + 3, 36),
            (p + 4, 0),
            (p + 5, 0),
            (p + 5, 35),
            (p + 22, 34 | (1 << 16)),
        ] {
            rejected(&w, index, value);
        }
    }
    #[test]
    fn header_directory_checksum_and_limits() {
        let w = fixture(20, 4, false);
        let mut data = bytes(&w);
        assert_eq!(ClipView::parse(&data[..127]).unwrap_err(), Truncated);
        assert_eq!(
            ClipView::parse(&data[..data.len() - 1]).unwrap_err(),
            InvalidLength
        );
        data[60] ^= 1;
        assert!(matches!(
            ClipView::parse(&data),
            Err(ChecksumMismatch { .. })
        ));
        let limits = ValidationLimits {
            verify_checksum: false,
            ..Default::default()
        };
        assert!(ClipView::parse_with_limits(&data, limits).is_ok());
        for small in [
            ValidationLimits {
                max_bytes: 128,
                ..limits
            },
            ValidationLimits {
                max_joints: 34,
                ..limits
            },
            ValidationLimits {
                max_scalars: 34,
                ..limits
            },
            ValidationLimits {
                max_frames: 19,
                ..limits
            },
            ValidationLimits {
                max_segments: 1,
                ..limits
            },
        ] {
            assert!(matches!(
                ClipView::parse_with_limits(&data, small),
                Err(LimitExceeded { .. })
            ));
        }
        data[15] |= 128;
        assert_eq!(
            ClipView::parse(&data).unwrap_err(),
            UnsupportedFeature(1 << 31)
        );
        for (i, x) in [
            (0, 0),
            (1, 2),
            (2, u32::MAX),
            (3, w[3] ^ HAS_ANIMATED_SCALE),
            (3, w[3] ^ HAS_SCALAR_CURVES),
            (3, w[3] ^ HAS_STRIPPED_FRAMES),
            (3, w[3] ^ HAS_ROOT_MOTION),
            (4, 0),
            (6, 0),
            (7, 0),
            (8, 0),
            (9, 1),
            (10, 32),
            (10, 4 | (3 << 8)),
            (10, 4 | (3 << 16)),
            (10, 4 | (1 << 24)),
            (13, 0),
            (14, 0),
            (16, 31),
            (17, 0),
            (18, w[16]),
            (19, u32::MAX),
            (20, 0),
            (22, u32::MAX),
        ] {
            rejected(&w, i, x);
        }
        let mut padded = w.clone();
        padded.extend([0; 4]);
        padded[2] += 4;
        assert_eq!(
            ClipView::parse(&bytes(&padded)).unwrap_err(),
            InvalidSectionLayout
        );
    }
    #[test]
    fn invalid_ranks_prefixes_formats_masks_and_padding() {
        let w = fixture(20, 4, false);
        let classes = w[16] as usize;
        let d = w[22] as usize;
        let f = w[d + 3] as usize;
        let slot = w[d + 4] as usize;
        let prefix = w[d + 5] as usize;
        let scalar = w[28] as usize;
        let sd = w[scalar + 5] as usize;
        let root = w[26] as usize;
        for (i, x) in [
            (classes, 3),
            (classes + 2, 0x8000_0006),
            (classes + 10, 8),
            (classes + 16, 1),
            (w[18] as usize, 6),
            (d, 0x110),
            (d + 1, 1),
            (d + 1, 1 << 15),
            (d + 1, 0x18001),
            (d + 2, u32::MAX),
            (d + 3, 0),
            (d + 4, 0),
            (d + 5, u32::MAX),
            (d + 6, w[26]),
            (d + 7, 0),
            (f, w[f] | 128),
            (f, (w[f] & !255) | 24),
            (f + 24, w[f + 24] | (1 << 24)),
            (slot, 1),
            (slot + 3, w[slot + 3] | 1),
            (prefix, 1),
            (prefix + 1, 0),
            (prefix + 5, 0),
            (prefix + 10, 0),
            (root, 2),
            (root + 11, 1),
            (scalar, 0),
            (scalar + 1, 1),
            (scalar + 2, u32::MAX),
            (scalar + 3, 0),
            (scalar + 4, 0),
            (scalar + 5, w[30]),
            (scalar + 6, 1),
            (scalar + 8, 3),
            (scalar + 8, 4),
            (scalar + 8, 14),
            (scalar + 16, 1 << 24),
            (scalar + 18, 0),
            (scalar + 20, 0),
            (sd + 1, 1),
            (sd + 4, 0),
            (w[sd + 5] as usize, 1 << 16),
            (w[sd + 3] as usize, 30),
            (w[sd + 6] as usize + 9, 1 << 31),
        ] {
            rejected(&w, i, x);
        }
        let single = fixture(3, 4, false);
        let d = single[22] as usize;
        rejected(&single, d + 4, single[d + 3]);
        let f = single[d + 3] as usize;
        rejected(&single, f, single[f] & !255);
    }
    #[test]
    fn invalid_numeric_data_in_each_pool() {
        let w = fixture(20, 4, true);
        let d = w[22] as usize;
        let raw = w[d + 6] as usize;
        let root = w[26] as usize;
        let scalar = w[28] as usize;
        let sd = w[scalar + 5] as usize;
        let ranges = w[20] as usize;
        for i in [
            w[18] as usize + 1,
            w[18] as usize + 4,
            w[18] as usize + 7,
            ranges,
            ranges + 4,
            raw,
            raw + 4,
            root + 1,
            root + 12,
            w[scalar + 3] as usize,
            w[scalar + 4] as usize,
            w[sd + 6] as usize,
            w[30] as usize + 5,
        ] {
            for bad in [
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::from_bits(1),
                SUBNORMAL_CUTOFF * 0.5,
            ] {
                rejected(&w, i, bad.to_bits());
            }
        }
        rejected(&w, ranges + 4, (-1f32).to_bits());
        rejected(&w, raw + 3, 0);
        rejected(&w, raw + 4, 2f32.to_bits());
        rejected(&w, root + 7, 0);
        rejected(&w, root + 18, 0);
    }
    #[test]
    fn empty_and_default_only_clips() {
        let mut w = vec![0; 32];
        w[0] = MAGIC;
        w[1] = 1 << 16;
        w[2] = 32;
        w[7] = 1;
        w[8] = 1;
        w[10] = 5;
        let data = bytes(&w);
        let clip = ClipView::parse(&data).unwrap();
        assert_eq!(
            clip.sample_joint(SampleTime::ZERO, 0, None),
            Err(SampleError::EmptyClip)
        );
        assert_eq!(
            clip.sample_root(SampleTime::ZERO),
            Err(SampleError::NoRootMotion)
        );
        assert_eq!(
            clip.sample_scalar(SampleTime::ZERO, 0),
            Err(SampleError::NoScalarCurves)
        );
        assert!(clip.bfs_schedule().is_none());
        w[5] = 1;
        w[6] = 32;
        w[9] = 1;
        w.extend([0; 9]);
        section(&mut w, 0, 32);
        w.extend([32, u32::MAX, 0, 0, 0, 0, 0, 0]);
        section(&mut w, 3, 41);
        w.extend([0; 3]);
        w[2] = 52;
        let data = bytes(&w);
        let clip = ClipView::parse(&data).unwrap();
        let mut tr = [TrBlock8::ZERO];
        let mut scale = [ScaleBlock8::ZERO];
        let mut pose = LocalPoseMut::try_new(1, &mut tr, Some(&mut scale)).unwrap();
        clip.sample_pose(
            SampleTime::new(31, 1),
            ClipBindingRef::Identity { joint_count: 1 },
            None,
            &mut pose,
        )
        .unwrap();
        assert!(pose.all_scales_unit());
        assert_eq!(pose.as_ref().transform(0), Transform::IDENTITY);
        rejected(&w, 51, 1);
        rejected(&w, 44, 41);
    }
    #[test]
    fn scalar_only_stripping_and_zero_bit_segments() {
        let mut w = vec![0; 32];
        w[0] = MAGIC;
        w[1] = 1 << 16;
        w[3] = HAS_SCALAR_CURVES | HAS_STRIPPED_FRAMES;
        w[5] = 1 << 16;
        w[6] = 17;
        w[7] = 1;
        w[8] = 1;
        w[9] = 2;
        w[10] = 4;
        w.extend([16, 65535, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0]);
        section(&mut w, 3, 32);
        // One linear curve, no constants or mixed masks. The two UNORM16
        // segment constants require no animated data words.
        w.extend([
            1,
            1,
            56,
            0,
            59,
            61,
            0,
            0,
            2,
            0,
            0,
            2f32.to_bits(),
            4f32.to_bits(),
        ]);
        w.extend([16, 0x8001, 0, 77, 78, 0, 0, 0, 1, 1, 0, 79, 80, 0, 0, 0]);
        w.extend([0, 0, 0, 65535]);
        section(&mut w, 6, 48);
        w.extend([0; 3]);
        w[2] = 84;
        let data = bytes(&w);
        let clip = ClipView::parse(&data).unwrap();
        assert_eq!(clip.sample_scalar(SampleTime::new(4, 0), 0), Ok(2.0));
        assert_eq!(clip.sample_scalar(SampleTime::new(15, 32768), 0), Ok(4.0));
        assert_eq!(clip.sample_scalar(SampleTime::new(16, 32768), 0), Ok(6.0));
        rejected(&w, 3, HAS_SCALAR_CURVES);
        rejected(&w, 67, 77);
        rejected(&w, 78, 1 << 16);
    }
}
