//! Borrowed PDB0 directories and independently mountable PBCK transform pages.
//!
//! Tables are canonical, in clip/segment order, with 12 words per segment.
//! PBCK payloads start with the first global segment and record count, then
//! four words per segment (format offset, packed R/T counts, scale count and
//! flags/frame count, bits per frame). This lets the page validate its own
//! formats, prefixes and raw floats before a hot clip or directory is available.
//! Only the final container padding is outside `payload_words`. The directory
//! stores CRC32C of the payload, avoiding a cycle with the page's database hash.
//! Checksums detect corruption. Structural safety never relies on CRC equality.
//!
//! The four index words are `format_words_offset`, `r | t << 16`,
//! `s | uniform << 16 | multi << 17 | frame_count << 18`, `bits_per_frame`.
//! Counts refer only to animated tracks. Empty arrays occupy zero words at
//! the current cursor. Single-segment clips always use range offset zero.
//! Every bulk record contains all frames. The hot clip owns classification,
//! constants, clip ranges, scalar curves and root motion.

use crate::{
    ClipBindingRef, ClipHeader, ClipView, LocalPoseMut, LocalPoseRef, PoseWriter, SampleError,
    SampleTime, SegmentDesc, SimdMode, Transform, VelocityWriter, decode,
    format::{self, full_resident_mask, read_u32_le},
    math, time,
};
use core::fmt;

const VERSION: u32 = 1 << 16;
const DIRECTORY: u32 = u32::from_le_bytes(*b"PDB0");
const BULK: u32 = u32::from_le_bytes(*b"PBCK");

/// Streaming priority, independent of the clip's sampling quality.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum BulkTier {
    /// Load preferentially.
    Medium = 0,
    /// Load on demand.
    Cold = 1,
}
impl BulkTier {
    fn parse(v: u32) -> Result<Self, DatabaseError> {
        match v {
            0 => Ok(Self::Medium),
            1 => Ok(Self::Cold),
            _ => Err(DatabaseError::InvalidLayout),
        }
    }
}

/// Quality of the resolved sample interval, including the velocity endpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleTier {
    /// Both endpoints use bulk data.
    FullResident,
    /// Both endpoints use hot anchors.
    HotFallback,
    /// Only one side of a segment or wrap seam is resident.
    Mixed,
}

/// Resource limits applied before iterating untrusted tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DatabaseLimits {
    /// Maximum byte size of an individual directory or chunk.
    pub max_bytes: usize,
    /// Maximum clip count.
    pub max_clips: u32,
    /// Maximum chunk count (also bounds chunk IDs).
    pub max_chunks: u32,
    /// Maximum global segment count.
    pub max_segments: u32,
    /// Verify the container checksum. Layout and numeric checks are unconditional.
    pub verify_checksum: bool,
}
impl Default for DatabaseLimits {
    fn default() -> Self {
        Self {
            max_bytes: 256 << 20,
            max_clips: 1 << 20,
            max_chunks: 1 << 20,
            max_segments: 1 << 22,
            verify_checksum: true,
        }
    }
}

/// Failure to mount a directory or bulk chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DatabaseError {
    /// Unexpected container type.
    InvalidMagic,
    /// Only v0.1 is supported.
    UnsupportedVersion,
    /// Truncated, mis-sized or incorrectly padded container.
    InvalidLength,
    /// A configured resource limit was exceeded.
    LimitExceeded,
    /// CRC32C verification failed.
    ChecksumMismatch,
    /// Noncanonical fields, table order or offsets.
    InvalidLayout,
    /// Invalid mask, segment encoding or numeric data.
    InvalidSegment,
}
impl fmt::Display for DatabaseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            InvalidMagic => "invalid database magic",
            UnsupportedVersion => "unsupported database version",
            InvalidLength => "invalid database container size",
            LimitExceeded => "database limit exceeded",
            ChecksumMismatch => "database checksum mismatch",
            InvalidLayout => "invalid database layout",
            InvalidSegment => "invalid database segment",
        })
    }
}
impl core::error::Error for DatabaseError {}
use DatabaseError::*;

// Called only for fixed headers or previously bounded table entries.
#[inline]
fn word(bytes: &[u8], i: usize) -> u32 {
    read_u32_le(bytes, i).unwrap()
}

fn header(bytes: &[u8], limits: DatabaseLimits, magic: u32) -> Result<(), DatabaseError> {
    if bytes.len() > limits.max_bytes {
        return Err(LimitExceeded);
    }
    if bytes.len() < if magic == BULK { 32 } else { 64 } {
        return Err(InvalidLength);
    }
    if word(bytes, 0) != magic {
        return Err(InvalidMagic);
    }
    if word(bytes, 1) != VERSION {
        return Err(UnsupportedVersion);
    }
    if bytes.len() % 16 != 0 || u64::from(word(bytes, 2)) * 4 != bytes.len() as u64 {
        return Err(InvalidLength);
    }
    Ok(())
}

fn crc32c(bytes: impl Iterator<Item = u8>) -> u32 {
    const TABLE: [u32; 256] = {
        let mut table = [0; 256];
        let mut i = 0;
        while i < 256 {
            let mut x = i as u32;
            let mut n = 8;
            while n > 0 {
                x = (x >> 1) ^ if x & 1 == 1 { 0x82f6_3b78 } else { 0 };
                n -= 1;
            }
            table[i] = x;
            i += 1;
        }
        table
    };
    !bytes.fold(u32::MAX, |crc, b| {
        (crc >> 8) ^ TABLE[(crc as u8 ^ b) as usize]
    })
}
/// CRC32C of a complete PBCK container, treating word 7 as zero.
pub fn chunk_checksum(bytes: &[u8]) -> u32 {
    crc32c(
        bytes
            .iter()
            .enumerate()
            .map(|(i, &b)| if (28..32).contains(&i) { 0 } else { b }),
    )
}
/// Directory identity of a PBCK payload, excluding its header and final alignment padding.
pub fn payload_hash(payload: &[u8]) -> u32 {
    crc32c(payload.iter().copied())
}

/// Validated zero-copy page. The backing bytes may have arbitrary alignment.
#[derive(Clone, Copy, Debug)]
pub struct BulkChunkView<'a> {
    payload: &'a [u8],
    id: u32,
    tier: BulkTier,
    database_hash: u32,
    content_hash: u32,
}

// The validation index is fixed-stride so a forged directory can never select
// arbitrary bytes inside an otherwise valid page as a new segment.
#[derive(Clone, Copy)]
struct Record {
    base: u32,
    counts: [u32; 3],
    uniform: bool,
    multi: bool,
    frames: u8,
    bits: u32,
}
impl Record {
    fn read(payload: &[u8], i: u32) -> Self {
        let p = 2 + 4 * i as usize;
        let rt = word(payload, p + 1);
        let s = word(payload, p + 2);
        Self {
            base: word(payload, p),
            counts: [rt & 65535, rt >> 16, s & 65535],
            uniform: s & (1 << 16) != 0,
            multi: s & (1 << 17) != 0,
            frames: (s >> 18) as u8,
            bits: word(payload, p + 3),
        }
    }
    fn matches(self, h: &ClipHeader) -> bool {
        self.counts
            == [
                h.anim_rot_count.into(),
                h.anim_trans_count.into(),
                h.anim_scale_count.into(),
            ]
            && self.uniform == h.is_uniform_scale()
            && self.multi == (h.segment_count > 1)
    }
    fn sizes(self) -> (u32, u32, u32) {
        let [r, t, s] = self.counts;
        (
            r + t + s,
            if self.multi {
                6 * (r + t) + if self.uniform { 2 * s } else { 6 * s }
            } else {
                0
            },
            r.div_ceil(8) + t.div_ceil(8) + s.div_ceil(8),
        )
    }
    // Offsets are relative to the payload, including the validation index.
    fn descriptor(self) -> SegmentDesc {
        let (formats, ranges, prefixes) = self.sizes();
        let range = self.base + formats.div_ceil(4);
        let prefix = range + ranges.div_ceil(4);
        SegmentDesc {
            frame_count: self.frames,
            seg_flags: 0,
            resident_mask: full_resident_mask(self.frames),
            bits_per_frame: self.bits,
            format_words_offset: self.base,
            range_words_offset: if self.multi { range } else { 0 },
            prefix_words_offset: prefix,
            animated_words_offset: prefix + prefixes,
            animated_logical_bits: self.bits * u32::from(self.frames),
        }
    }
    fn validate(self, bytes: &[u8], cursor: u32) -> Result<u32, DatabaseError> {
        let (formats, ranges, prefixes) = self.sizes();
        if self.base != cursor
            || !(1..=32).contains(&self.frames)
            || self.counts.contains(&65535)
            || self.bits > 128 * formats
        {
            return Err(InvalidSegment);
        }
        let end = u64::from(cursor)
            + u64::from(
                formats.div_ceil(4)
                    + ranges.div_ceil(4)
                    + prefixes
                    + (self.bits * u32::from(self.frames)).div_ceil(32),
            );
        if end > (bytes.len() / 4) as u64 {
            return Err(InvalidSegment);
        }
        let d = self.descriptor();
        for (offset, n) in [
            (self.base, formats * 8),
            (d.range_words_offset, ranges * 8),
            (d.animated_words_offset, d.animated_logical_bits),
        ] {
            if n % 32 != 0 && word(bytes, (offset + n / 32) as usize) >> (n % 32) != 0 {
                return Err(InvalidSegment);
            }
        }
        // Counts are bounded by three u16s, with at most 128 bits per track.
        let mut fmt = self.base as usize * 4;
        let mut slot = d.range_words_offset as usize * 4;
        let mut prefix = d.prefix_words_offset as usize;
        let mut bits = 0;
        for (channel, count) in self.counts.into_iter().enumerate() {
            let k = if channel == 2 && self.uniform { 1 } else { 3 };
            for rank in 0..count {
                if rank % 8 == 0 {
                    if word(bytes, prefix) != bits {
                        return Err(InvalidSegment);
                    }
                    prefix += 1;
                }
                let code = bytes[fmt];
                fmt += 1;
                let size = format::format_byte_bits(code, channel == 0, k as u32, self.multi)
                    .ok_or(InvalidSegment)?;
                let width = code & 31;
                if self.multi {
                    let r = &bytes[slot..slot + 2 * k];
                    slot += 2 * k;
                    if width >= format::WIDTH_QUAT_F32 && r.iter().any(|&v| v != 0)
                        || (1..=format::WIDTH_MAX_QUANT).contains(&width)
                            && (0..k).any(|i| r[i].checked_add(r[i + k]).is_none())
                    {
                        return Err(InvalidSegment);
                    }
                }
                if bits + size > self.bits {
                    return Err(InvalidSegment);
                }
                if width >= format::WIDTH_QUAT_F32 {
                    for f in 0..u32::from(self.frames) {
                        let mut v = [0.; 4];
                        for i in 0..size / 32 {
                            let x = f32::from_bits(
                                format::read_lsb_bits(
                                    bytes,
                                    d.animated_words_offset,
                                    d.animated_logical_bits,
                                    f * self.bits + bits + i * 32,
                                    32,
                                )
                                .ok_or(InvalidSegment)?,
                            );
                            if !math::is_safe_finite_f32(x) {
                                return Err(InvalidSegment);
                            }
                            v[i as usize] = x;
                        }
                        if channel == 0 {
                            let q = glam::Quat::from_array(v);
                            let norm = math::quat_dot(q, q);
                            if !norm.is_finite()
                                || if size == 128 {
                                    norm <= 1e-12
                                } else {
                                    norm > 1.0 + 1e-4
                                }
                            {
                                return Err(InvalidSegment);
                            }
                        }
                    }
                }
                bits += size;
            }
        }
        if bits != self.bits {
            return Err(InvalidSegment);
        }
        Ok(end as u32)
    }
}
impl<'a> BulkChunkView<'a> {
    /// Parse using the default limits.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, DatabaseError> {
        Self::parse_with_limits(bytes, DatabaseLimits::default())
    }
    /// Validate the entire page once, before publishing it to samplers.
    pub fn parse_with_limits(
        bytes: &'a [u8],
        limits: DatabaseLimits,
    ) -> Result<Self, DatabaseError> {
        header(bytes, limits, BULK)?;
        let w = |i| word(bytes, i);
        let id = w(3);
        let tier = BulkTier::parse(w(4))?;
        if id >= limits.max_chunks {
            return Err(LimitExceeded);
        }
        let words = w(6);
        if !(2..=w(2) - 8).contains(&words) || w(2) - 8 - words > 3 {
            return Err(InvalidLength);
        }
        let end = 32 + words as usize * 4;
        if bytes[end..].iter().any(|&v| v != 0) {
            return Err(InvalidLayout);
        }
        if limits.verify_checksum && chunk_checksum(bytes) != w(7) {
            return Err(ChecksumMismatch);
        }
        let payload = &bytes[32..end];
        let first = word(payload, 0);
        let count = word(payload, 1);
        if u64::from(first) + u64::from(count) > u64::from(limits.max_segments) {
            return Err(LimitExceeded);
        }
        if count == 0 || count > (words - 2) / 4 {
            return Err(InvalidLayout);
        }
        let mut cursor = 2 + count * 4;
        for i in 0..count {
            if word(payload, 4 + 4 * i as usize) >> 26 != 0 {
                return Err(InvalidSegment);
            }
            cursor = Record::read(payload, i).validate(payload, cursor)?;
        }
        if cursor != words {
            return Err(InvalidLayout);
        }
        Ok(Self {
            payload,
            id,
            tier,
            database_hash: w(5),
            content_hash: payload_hash(payload),
        })
    }
    /// Directory index of this chunk.
    pub fn chunk_id(&self) -> u32 {
        self.id
    }
    /// Streaming priority.
    pub fn tier(&self) -> BulkTier {
        self.tier
    }
    /// Expected PDB0 checksum.
    pub fn database_hash(&self) -> u32 {
        self.database_hash
    }
    /// Payload CRC32C stored in the directory.
    pub fn content_hash(&self) -> u32 {
        self.content_hash
    }
    fn record(&self, global: u32) -> Option<Record> {
        let i = global.checked_sub(word(self.payload, 0))?;
        (i < word(self.payload, 1)).then(|| Record::read(self.payload, i))
    }
}

/// Host-owned residency snapshot. Lookups must keep returned bytes alive while borrowed.
pub trait ChunkProvider {
    /// Return a mounted chunk or `None` for a cache miss.
    fn get_chunk(&self, chunk_id: u32) -> Option<BulkChunkView<'_>>;
}
impl ChunkProvider for () {
    fn get_chunk(&self, _: u32) -> Option<BulkChunkView<'_>> {
        None
    }
}
impl ChunkProvider for [Option<BulkChunkView<'_>>] {
    fn get_chunk(&self, id: u32) -> Option<BulkChunkView<'_>> {
        self.get(id as usize).copied().flatten()
    }
}
impl<P: ChunkProvider + ?Sized> ChunkProvider for &P {
    fn get_chunk(&self, id: u32) -> Option<BulkChunkView<'_>> {
        (**self).get_chunk(id)
    }
}
impl<const N: usize> ChunkProvider for [Option<BulkChunkView<'_>>; N] {
    fn get_chunk(&self, id: u32) -> Option<BulkChunkView<'_>> {
        self.as_slice().get_chunk(id)
    }
}

/// Immutable PDB0 directory. All IDs are zero-based and stable in build order.
#[derive(Clone, Copy, Debug)]
pub struct DatabaseView<'a> {
    bytes: &'a [u8],
    clips: u32,
    chunks: u32,
    chunk_table: usize,
    segment_table: usize,
    hash: u32,
    mode: SimdMode,
}

impl<'a> DatabaseView<'a> {
    /// Parse using default limits.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, DatabaseError> {
        Self::parse_with_limits(bytes, DatabaseLimits::default())
    }
    /// Validate all table spans and canonical, nonoverlapping payload offsets.
    pub fn parse_with_limits(
        bytes: &'a [u8],
        limits: DatabaseLimits,
    ) -> Result<Self, DatabaseError> {
        header(bytes, limits, DIRECTORY)?;
        let w = |i| word(bytes, i);
        let (clips, chunks, segments) = (w(4), w(5), w(6));
        if clips > limits.max_clips || chunks > limits.max_chunks || segments > limits.max_segments
        {
            return Err(LimitExceeded);
        }
        let chunk_table = 16 + 4 * u64::from(clips);
        let segment_table = chunk_table + 4 * u64::from(chunks);
        if w(3) != 0
            || w(7) != 16
            || u64::from(w(8)) != chunk_table
            || u64::from(w(9)) != segment_table
            || segment_table + 12 * u64::from(segments) != u64::from(w(2))
            || (10..15).any(|i| w(i) != 0)
        {
            return Err(InvalidLayout);
        }
        if limits.verify_checksum && format::compute_content_hash(bytes) != w(15) {
            return Err(ChecksumMismatch);
        }
        let db = Self {
            bytes,
            clips,
            chunks,
            chunk_table: chunk_table as usize,
            segment_table: segment_table as usize,
            hash: w(15),
            mode: SimdMode::Auto,
        };
        let mut global = 0;
        for id in 0..clips {
            let p = Self::clip_pos(id);
            let count = w(p + 2);
            if w(p + 1) != global || w(p + 3) != 0 || count > segments - global {
                return Err(InvalidLayout);
            }
            let mut grid = 32;
            let mut sizes = None;
            for local in 0..count {
                let q = db.segment_pos(global);
                let d = db.desc(global);
                if w(q) >= chunks
                    || !(1..=grid).contains(&w(q + 1))
                    || (9..12).any(|i| w(q + i) != 0)
                    || d.resident_mask != full_resident_mask(d.frame_count)
                    || u64::from(d.bits_per_frame) * u64::from(d.frame_count)
                        != u64::from(d.animated_logical_bits)
                {
                    return Err(InvalidSegment);
                }
                if local + 1 < count {
                    if !matches!(d.frame_count, 16 | 32) || (local != 0 && w(q + 1) != grid) {
                        return Err(InvalidSegment);
                    }
                    grid = w(q + 1);
                }
                let start = d.format_words_offset;
                let range = if count > 1 {
                    d.range_words_offset
                } else {
                    if d.range_words_offset != 0 {
                        return Err(InvalidSegment);
                    }
                    d.prefix_words_offset
                };
                if start > range
                    || range > d.prefix_words_offset
                    || d.prefix_words_offset > d.animated_words_offset
                {
                    return Err(InvalidSegment);
                }
                let fmt = range - start;
                let ranges = d.prefix_words_offset - range;
                let prefix = d.animated_words_offset - d.prefix_words_offset;
                // Each format word covers up to four tracks. Exact channel
                // counts are available only in the independently parsed page.
                if fmt > 3 * (format::MAX_JOINTS as u32).div_ceil(4)
                    || prefix < fmt.div_ceil(2)
                    || prefix > fmt.div_ceil(2) + 2
                    || (fmt == 0 && prefix != 0)
                    || (count > 1 && !((fmt * 2).saturating_sub(1)..=fmt * 6).contains(&ranges))
                    || d.bits_per_frame > 512 * fmt
                    || (count == 1 && fmt != 0 && d.bits_per_frame == 0)
                {
                    return Err(InvalidSegment);
                }
                let current = (fmt, ranges, prefix);
                if sizes.replace(current).is_some_and(|prev| prev != current) {
                    return Err(InvalidSegment);
                }
                global += 1;
            }
        }
        if global != segments {
            return Err(InvalidLayout);
        }
        // Every chunk owns one contiguous run. The run length determines the
        // size of its index, hence the exact first legal payload offset.
        global = 0;
        for id in 0..chunks {
            let p = db.chunk_pos(id);
            let words = w(p + 2);
            BulkTier::parse(w(p + 1))?;
            if w(p) != id || words % 4 != 0 || words < 16 {
                return Err(InvalidLayout);
            }
            if u64::from(words) * 4 > limits.max_bytes as u64 {
                return Err(LimitExceeded);
            }
            let first = global;
            while global < segments && w(db.segment_pos(global)) == id {
                global += 1;
            }
            if first == global {
                return Err(InvalidLayout);
            }
            let mut cursor = 2 + 4 * u64::from(global - first);
            for i in first..global {
                let d = db.desc(i);
                if u64::from(d.format_words_offset) != cursor {
                    return Err(InvalidSegment);
                }
                cursor = u64::from(d.animated_words_offset)
                    + u64::from(d.animated_logical_bits.div_ceil(32));
            }
            if 8 + cursor.next_multiple_of(4) != u64::from(words) {
                return Err(InvalidLayout);
            }
        }
        if global != segments {
            return Err(InvalidLayout);
        }
        Ok(db)
    }
    fn clip_pos(id: u32) -> usize {
        16 + id as usize * 4
    }
    fn chunk_pos(&self, id: u32) -> usize {
        self.chunk_table + id as usize * 4
    }
    fn segment_pos(&self, id: u32) -> usize {
        self.segment_table + id as usize * 12
    }
    fn desc(&self, id: u32) -> SegmentDesc {
        let p = self.segment_pos(id) + 1;
        let w = |i| word(self.bytes, p + i);
        SegmentDesc {
            frame_count: w(0) as u8,
            seg_flags: 0,
            resident_mask: w(1),
            bits_per_frame: w(2),
            format_words_offset: w(3),
            range_words_offset: w(4),
            prefix_words_offset: w(5),
            animated_words_offset: w(6),
            animated_logical_bits: w(7),
        }
    }
    /// Count of hot clips.
    pub fn clip_count(&self) -> u32 {
        self.clips
    }
    /// Count of independently mountable chunks.
    pub fn chunk_count(&self) -> u32 {
        self.chunks
    }
    /// Checksum referenced by each PBCK header.
    pub fn content_hash(&self) -> u32 {
        self.hash
    }
    /// Select a supported SIMD backend for differential testing or host policy.
    pub fn with_simd_mode(mut self, mode: SimdMode) -> Self {
        self.mode = mode;
        self
    }
    /// Streaming priority by chunk ID.
    pub fn chunk_tier(&self, id: u32) -> Option<BulkTier> {
        (id < self.chunks)
            .then(|| BulkTier::parse(word(self.bytes, self.chunk_pos(id) + 1)).unwrap())
    }
    /// Padded PBCK byte length for I/O scheduling.
    pub fn chunk_byte_len(&self, id: u32) -> Option<usize> {
        (id < self.chunks).then(|| word(self.bytes, self.chunk_pos(id) + 2) as usize * 4)
    }
    /// Chunk to request for a particular clip segment.
    pub fn segment_chunk_id(&self, id: u32, segment: u32) -> Option<u32> {
        if id >= self.clips {
            return None;
        }
        let p = Self::clip_pos(id);
        (segment < word(self.bytes, p + 2)).then(|| {
            word(
                self.bytes,
                self.segment_pos(word(self.bytes, p + 1) + segment),
            )
        })
    }
    fn mounted<'b>(
        &self,
        global: u32,
        provider: &'b (impl ChunkProvider + ?Sized),
    ) -> Option<(&'b [u8], Record, SegmentDesc)> {
        let id = word(self.bytes, self.segment_pos(global));
        let chunk = provider.get_chunk(id)?;
        let p = self.chunk_pos(id);
        if chunk.id != id
            || chunk.database_hash != self.hash
            || chunk.tier as u32 != word(self.bytes, p + 1)
            || chunk.content_hash != word(self.bytes, p + 3)
            || self.chunk_byte_len(id)? != 32 + chunk.payload.len().next_multiple_of(16)
        {
            return None;
        }
        let record = chunk.record(global)?;
        let d = self.desc(global);
        (record.descriptor() == d).then_some((chunk.payload, record, d))
    }
    /// Whether an intact matching page is available for this segment.
    pub fn is_segment_resident(
        &self,
        id: u32,
        segment: u32,
        provider: &(impl ChunkProvider + ?Sized),
    ) -> bool {
        self.segment_chunk_id(id, segment).is_some()
            && self
                .mounted(word(self.bytes, Self::clip_pos(id) + 1) + segment, provider)
                .is_some()
    }
    fn interval<'b>(
        &self,
        id: u32,
        hot: &ClipView<'b>,
        time: SampleTime,
        provider: &'b (impl ChunkProvider + ?Sized),
    ) -> Result<(decode::Interval<'b>, SampleTier), SampleError> {
        let h = hot.header();
        if id >= self.clips {
            return Err(SampleError::IncompatibleBinding);
        }
        let p = Self::clip_pos(id);
        if h.content_hash != word(self.bytes, p) || h.segment_count != word(self.bytes, p + 2) {
            return Err(SampleError::IncompatibleBinding);
        }
        let start = word(self.bytes, p + 1);
        let select = |s| {
            let d = hot.read_desc(hot.sections[3].offset_words, s);
            if let Some((bytes, r, dense)) = self.mounted(start + s, provider) {
                if r.matches(h) && r.frames == d.frame_count && r.bits == d.bits_per_frame {
                    return ((bytes, dense), true);
                }
            }
            ((hot.bytes, d), false)
        };
        // The resolver consults only the left mask. At a seam the next rank
        // is always zero, whether that page is mounted or evicted.
        let t = time::normalize_time(h, time)?;
        let (left, a) = select(t.frame >> h.segment_shift);
        let pair = time::resolve_sample_pair(h, |_| left.1, t)?;
        let (right, b) = if pair.seg0 == pair.seg1 {
            (left, a)
        } else {
            select(pair.seg1)
        };
        let tier = match (a, b) {
            (true, true) => SampleTier::FullResident,
            (false, false) => SampleTier::HotFallback,
            _ => SampleTier::Mixed,
        };
        Ok((
            decode::Interval::from_segments(h, pair, left, right, self.mode),
            tier,
        ))
    }
}

#[allow(clippy::too_many_arguments)]
impl DatabaseView<'_> {
    /// Sample a bound pose. A wrong hot clip returns `IncompatibleBinding`.
    pub fn sample_pose(
        &self,
        id: u32,
        hot: ClipView<'_>,
        time: SampleTime,
        binding: ClipBindingRef<'_>,
        rest: Option<LocalPoseRef<'_>>,
        chunks: &(impl ChunkProvider + ?Sized),
        out: &mut LocalPoseMut<'_>,
    ) -> Result<SampleTier, SampleError> {
        let (interval, tier) = self.interval(id, &hot, time, chunks)?;
        hot.write_pose::<false>(Ok(interval), binding, rest, out, |_, _| {})?;
        Ok(tier)
    }
    /// Stream a pose into a custom sink with the same binding semantics as `ClipView`.
    pub fn sample_pose_writer<W: PoseWriter + ?Sized>(
        &self,
        id: u32,
        hot: ClipView<'_>,
        time: SampleTime,
        binding: ClipBindingRef<'_>,
        rest: Option<LocalPoseRef<'_>>,
        chunks: &(impl ChunkProvider + ?Sized),
        writer: &mut W,
    ) -> Result<SampleTier, SampleError> {
        decode::check_pose_writer_len(writer, decode::target_count(binding))?;
        let (interval, tier) = self.interval(id, &hot, time, chunks)?;
        hot.sample_into::<false>(interval, binding, rest, |j, t, _| {
            writer.try_write_transform(j, t)
        })?;
        Ok(tier)
    }
    /// Decode one joint using the resident page's rank prefixes or the hot clip.
    pub fn sample_joint(
        &self,
        id: u32,
        hot: ClipView<'_>,
        time: SampleTime,
        index: usize,
        default: Option<Transform>,
        chunks: &(impl ChunkProvider + ?Sized),
    ) -> Result<(Transform, SampleTier), SampleError> {
        let (interval, tier) = self.interval(id, &hot, time, chunks)?;
        let len = hot.header().joint_count as usize;
        if index >= len {
            return Err(SampleError::TrackOutOfBounds { index, len });
        }
        Ok((hot.decode_joint(|| Ok(interval), index, default)?, tier))
    }
    /// Sample a pose and its analytic velocities over the resolved anchor interval.
    pub fn sample_with_velocity<V: VelocityWriter + ?Sized>(
        &self,
        id: u32,
        hot: ClipView<'_>,
        time: SampleTime,
        binding: ClipBindingRef<'_>,
        rest: Option<LocalPoseRef<'_>>,
        chunks: &(impl ChunkProvider + ?Sized),
        out: &mut LocalPoseMut<'_>,
        velocities: &mut V,
    ) -> Result<SampleTier, SampleError> {
        let (interval, tier) = self.interval(id, &hot, time, chunks)?;
        decode::check_velocity_len(velocities, decode::target_count(binding))?;
        hot.write_pose::<true>(Ok(interval), binding, rest, out, |j, v| {
            velocities.write_velocity(j, v)
        })?;
        Ok(tier)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_page_validation_is_independent_of_the_checksum() {
        // A single frame with one raw XYZ translation and one padding word.
        let mut bytes = [0; 80];
        let words = [
            BULK,
            VERSION,
            20,
            0,
            1,
            0,
            11,
            0,
            0,
            1,
            6,
            1 << 16,
            1 << 18,
            96,
            u32::from(format::WIDTH_RAW),
            0,
            0,
            0,
            0,
            0,
        ];
        for (dst, w) in bytes.chunks_exact_mut(4).zip(words) {
            dst.copy_from_slice(&w.to_le_bytes());
        }
        let limits = DatabaseLimits {
            verify_checksum: false,
            ..Default::default()
        };
        let parse = |bytes: &[u8]| BulkChunkView::parse_with_limits(bytes, limits).map(|_| ());
        assert_eq!(parse(&bytes), Ok(()));
        for bits in [
            1,
            f32::NAN.to_bits(),
            f32::INFINITY.to_bits(),
            f32::NEG_INFINITY.to_bits(),
        ] {
            let mut bad = bytes;
            bad[64..68].copy_from_slice(&bits.to_le_bytes());
            assert_eq!(parse(&bad), Err(InvalidSegment));
        }
        bytes[79] = 1;
        assert_eq!(parse(&bytes), Err(InvalidLayout));
    }
}
