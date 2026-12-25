//! Deterministic, segment-granular `PDB0` / `PBCK` streaming database builder and
//! real-decode certifier.
//!
//! [`build_database`] separates each cooked clip into a compact hot header (retaining
//! sparse anchor keys, constants, clip ranges, root motion, and scalar curves) plus
//! independently loadable `PBCK` bulk transform pages.
//!
//! # Example
//!
//! ```
//! use glam::{Quat, Vec3};
//! use prepose::{
//!     BulkChunkView, ClipBinding, ClipView, DatabaseView, DefaultPoseSource, LocalPose, NO_PARENT,
//!     SampleTier, SkeletonView, Transform, sample_time_from_seconds_f64,
//! };
//! use prepose_cook::{
//!     CookConfig, DatabaseConfig, RawClip, RawJointTrack, RawKeyframeTrack,
//!     RawSkeleton, build_database, compute_skeleton_hash,
//! };
//!
//! let skeleton = RawSkeleton {
//!     parents: vec![NO_PARENT, 0],
//!     rest_pose: vec![
//!         Transform::IDENTITY,
//!         Transform::new(Vec3::Y * 0.5, Quat::IDENTITY, Vec3::ONE),
//!     ],
//!     ..Default::default()
//! };
//! let clip = RawClip {
//!     sample_rate_num: 30,
//!     sample_rate_den: 1,
//!     looping: true,
//!     default_pose_source: DefaultPoseSource::SkeletonBindPose,
//!     joints: vec![
//!         RawJointTrack::default(),
//!         RawJointTrack {
//!             rotation: Some(RawKeyframeTrack::Uniform(
//!                 (0..60).map(|f| Quat::from_rotation_z(0.25 * (f as f32 * 0.15).sin())).collect(),
//!             )),
//!             ..Default::default()
//!         },
//!     ],
//!     ..Default::default()
//! };
//!
//! let report = build_database(&[(&skeleton, &clip, &CookConfig::default())], &DatabaseConfig::default())?;
//! let db = DatabaseView::parse(&report.database_header)?;
//! let hot = ClipView::parse(&report.hot_clips[0])?;
//! let rest = LocalPose::from_transforms(&skeleton.rest_pose);
//! let sk = SkeletonView {
//!     parents: &skeleton.parents,
//!     rest_pose: rest.as_ref(),
//!     skeleton_hash: compute_skeleton_hash(&skeleton),
//! };
//! let binding = ClipBinding::try_identity(&hot, &sk)?;
//! let t = sample_time_from_seconds_f64(hot.header(), 0.4)?;
//! let mut pose = LocalPose::identity(2, false);
//!
//! // Unmounted cold pages gracefully degrade to HotFallback.
//! assert_eq!(
//!     db.sample_pose(0, hot, t, binding.as_ref(), Some(rest.as_ref()), &(), &mut pose.as_mut())?,
//!     SampleTier::HotFallback
//! );
//!
//! // Mounting PBCK pages promotes sampling to certified FullResident quality.
//! let mounted: Vec<Option<BulkChunkView<'_>>> = report
//!     .chunks
//!     .iter()
//!     .map(|c| BulkChunkView::parse(&c.bytes).map(Some))
//!     .collect::<Result<_, _>>()?;
//! assert_eq!(
//!     db.sample_pose(0, hot, t, binding.as_ref(), Some(rest.as_ref()), mounted.as_slice(), &mut pose.as_mut())?,
//!     SampleTier::FullResident
//! );
//! # Ok::<(), Box<dyn core::error::Error>>(())
//! ```

use super::*;
use CookError::{Overflow, Verification};
use prepose::{
    BulkChunkView, BulkTier, ClipBindingRef, ClipView, DatabaseLimits, DatabaseView, LocalPose,
    SampleTier, SampleTime, SegmentDesc,
    database::{chunk_checksum, payload_hash},
    format::{self, SectionId, required_features},
};

/// Placement policy for hot anchors and independently loadable pages.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatabaseConfig {
    /// Padded PBCK byte limit, at least 4096. Segments cannot span chunks.
    pub max_chunk_bytes: usize,
    /// Keep every Nth local key and both endpoints. Zero keeps only endpoints.
    pub hot_anchor_stride: u8,
    /// Fraction of chunks, rounded up in input order, assigned to Medium.
    pub medium_tier_fraction: f32,
}
impl Default for DatabaseConfig {
    fn default() -> Self {
        Self {
            max_chunk_bytes: 64 * 1024,
            hot_anchor_stride: 8,
            medium_tier_fraction: 0.25,
        }
    }
}
/// Resident memory available to a streaming bank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DatabaseBudget {
    /// Hard cap for the PDB0 directory plus all playable hot clips, in bytes.
    pub max_resident_bytes: usize,
}

/// Predicted on-disk sizes for a specific bank and placement policy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatabaseBudgetPlan {
    /// Pass this policy to [`build_database`] with the same inputs.
    pub config: DatabaseConfig,
    /// PDB0 header, clip table, chunk table and segment table only.
    pub directory_bytes: usize,
    /// Directory plus padded hot clips, including unstripped root and scalar data.
    pub resident_bytes: usize,
    /// All padded PBCK files, including medium-priority chunks.
    pub cold_bytes: usize,
    /// Number of independently loadable PBCK files.
    pub chunk_count: usize,
}

// Strides above 30 cannot add interior anchors to a 32-frame segment.
const STRIDES: usize = 31;

/// Plan streaming storage without emitting a database or recooking per candidate.
///
/// Performs one certified dense cook per input. The planner counts retained words
/// and final alignment for each possible anchor stride. It prefers the smallest
/// positive stride (densest anchors), then endpoint-only storage (stride zero).
/// Ties favor smaller power-of-two pages starting at 4 KiB, up to the runtime
/// limit. Medium priority uses [`DatabaseConfig::default`]. Estimates cover wire
/// bytes only, excluding allocator overhead and any host-managed page cache.
///
/// Returns [`CookError::OutputSizeExceeded`] with the minimum resident size if
/// even the endpoints exceed the cap. Dense cook errors propagate. The final
/// [`build_database`] still performs hot and streaming decode certification.
pub fn plan_database_budget(
    entries: &[(&RawSkeleton, &RawClip, &CookConfig)],
    budget: &DatabaseBudget,
) -> Result<DatabaseBudgetPlan> {
    let limits = DatabaseLimits::default();
    if entries.len() > limits.max_clips as usize {
        return Err(Overflow);
    }
    let mut hot = [0usize; STRIDES];
    let mut sizes = Vec::new();
    // Keep at most one dense clip alive. Segment optimization may use Rayon.
    for &(sk, raw, cfg) in entries {
        let mut cfg = cfg.clone();
        let full = dense_cook(sk, raw, &mut cfg)?;
        let view = ClipView::parse(&full.bytes).map_err(|_| Verification)?;
        let count = view.header().segment_count;
        if count as usize > limits.max_segments as usize - sizes.len() {
            return Err(Overflow);
        }
        let mut removed = [0usize; STRIDES];
        for i in 0..count {
            let segment = Segment::new(view, i)?;
            sizes.push(segment.data.len());
            let d = segment.desc;
            for (stride, words) in (1..=STRIDES).zip(&mut removed) {
                let bits = d.bits_per_frame * mask(d.frame_count, stride as u8).count_ones();
                *words += (d.animated_logical_bits.div_ceil(32) - bits.div_ceil(32)) as usize;
            }
        }
        // hot_clip truncates trailing alignment before repadding the last section.
        let end = [
            SectionId::TransformSegmentPayload,
            SectionId::RootMotion,
            SectionId::ScalarCurves,
            SectionId::Metadata,
        ]
        .map(|id| view.section(id))
        .into_iter()
        .map(|s| s.offset_words + s.len_words)
        .max()
        .unwrap() as usize;
        for (total, words) in hot.iter_mut().zip(removed) {
            let len = if words == 0 {
                full.bytes.len()
            } else {
                (end - words).next_multiple_of(4) * 4
            };
            *total = total.checked_add(len).ok_or(Overflow)?;
        }
    }
    let mut best = None;
    let mut best_stride = STRIDES + 1;
    let mut minimum = usize::MAX;
    let mut limit = 4096;
    while limit <= limits.max_bytes {
        let mut remaining = sizes.as_slice();
        let mut cold_bytes = 0usize;
        let mut chunk_count = 0;
        while !remaining.is_empty() {
            let (count, size) = page_layout(remaining.iter().copied(), limit)?;
            if count == 0 {
                break;
            }
            cold_bytes = cold_bytes
                .checked_add(size.next_multiple_of(16))
                .ok_or(Overflow)?;
            chunk_count += 1;
            remaining = &remaining[count..];
        }
        let directory_bytes = 64 + 16 * (entries.len() + chunk_count) + 48 * sizes.len();
        if remaining.is_empty()
            && chunk_count <= limits.max_chunks as usize
            && directory_bytes <= limits.max_bytes
        {
            minimum = minimum.min(
                hot[STRIDES - 1]
                    .checked_add(directory_bytes)
                    .ok_or(Overflow)?,
            );
            for (stride, &bytes) in (1..best_stride).zip(&hot) {
                let resident_bytes = bytes.checked_add(directory_bytes).ok_or(Overflow)?;
                if resident_bytes > budget.max_resident_bytes {
                    continue;
                }
                let plan = DatabaseBudgetPlan {
                    config: DatabaseConfig {
                        hot_anchor_stride: if stride == STRIDES { 0 } else { stride as u8 },
                        max_chunk_bytes: limit,
                        ..Default::default()
                    },
                    directory_bytes,
                    resident_bytes,
                    cold_bytes,
                    chunk_count,
                };
                if stride == 1 {
                    return Ok(plan);
                }
                best_stride = stride;
                best = Some(plan);
                break;
            }
            if chunk_count <= 1 {
                break;
            }
        }
        limit *= 2;
    }
    if minimum == usize::MAX {
        return Err(Overflow);
    }
    best.ok_or(CookError::OutputSizeExceeded {
        actual_bytes: minimum as u64,
        max_bytes: budget.max_resident_bytes as u64,
    })
}

/// One complete, independently verifiable PBCK file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BulkChunkBlob {
    /// Dense index in the chunk table.
    pub chunk_id: u32,
    /// Streaming priority.
    pub tier: BulkTier,
    /// Header, payload and final zero padding.
    pub bytes: Vec<u8>,
}
/// Certified streaming bank in input order.
#[derive(Debug, Clone, PartialEq)]
pub struct DatabaseReport {
    /// PDB0 header and all three directory tables.
    pub database_header: Vec<u8>,
    /// Standalone playable pclips, indexed by clip ID.
    pub hot_clips: Vec<Vec<u8>>,
    /// Preprocessing diagnostics for each clip in input order, including rebase origins.
    pub diagnostics: Vec<Vec<CookDiagnostic>>,
    /// PBCK files in chunk ID order.
    pub chunks: Vec<BulkChunkBlob>,
    /// Resident bytes including the PDB0 directory and all hot clips.
    pub hot_total_bytes: usize,
    /// All PBCK files, including medium-priority pages.
    pub cold_total_bytes: usize,
    /// Total size of the certified dense standalone clips.
    pub full_standalone_bytes: usize,
    /// Worst certified shell displacement divided by its joint budget.
    pub full_resident_max_ratio: f64,
    /// Worst measured hot-only shell displacement in millimeters.
    pub hot_fallback_max_mm: f64,
}

fn to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}
fn set(bytes: &mut [u8], i: usize, v: u32) {
    bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
}
fn narrow(n: usize) -> Result<u32> {
    u32::try_from(n).map_err(|_| Overflow)
}
fn prefix_words(clip: &ClipView<'_>) -> u32 {
    let h = clip.header();
    [h.anim_rot_count, h.anim_trans_count, h.anim_scale_count]
        .into_iter()
        .map(|n| u32::from(n).div_ceil(8))
        .sum()
}
fn mask(n: u8, stride: u8) -> u32 {
    let mut bits = 1 | (1 << (n - 1));
    if stride != 0 {
        for f in (stride..n).step_by(stride as usize) {
            bits |= 1 << f;
        }
    }
    bits
}

// Preserve the exact final encoding, including any recovery passes. Compact
// only the frame-major streams and relocate all subsequent absolute pointers.
fn hot_clip(src: &SourceClip, clip: ClipView<'_>, stride: u8) -> Result<Vec<u8>> {
    let mut w: Vec<u32> = clip
        .as_bytes()
        .chunks_exact(4)
        .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
        .collect();
    let dir = clip.section(SectionId::TransformSegmentDir).offset_words as usize;
    let mut removed = 0;
    let prefixes = prefix_words(&clip);
    for i in 0..src.segments() {
        let d = clip.segment_desc(i as u32).ok_or(Verification)?;
        let p = dir + 8 * i;
        let keep = mask(d.frame_count, stride);
        if keep != d.resident_mask {
            w[3] |= required_features::HAS_STRIPPED_FRAMES;
        }
        w[p + 1] = keep;
        for offset in &mut w[p + 3..=p + 6] {
            if *offset != 0 {
                *offset -= removed as u32;
            }
        }
        let bits = d.bits_per_frame;
        let total = bits * keep.count_ones();
        w[p + 7] = total;
        if removed != 0 {
            let base = d.format_words_offset as usize;
            w.copy_within(
                base..(d.prefix_words_offset + prefixes) as usize,
                base - removed,
            );
        }
        if bits == 0 {
            continue;
        }
        let start = w[p + 6] as usize;
        let len = total.div_ceil(32) as usize;
        w[start..start + len].fill(0);
        let mut dst = 0;
        for f in 0..u32::from(d.frame_count) {
            if keep & (1 << f) == 0 {
                continue;
            }
            for offset in (0..bits).step_by(32) {
                let width = (bits - offset).min(32);
                let code = format::read_lsb_bits(
                    clip.as_bytes(),
                    d.animated_words_offset,
                    d.animated_logical_bits,
                    f * bits + offset,
                    width,
                )
                .ok_or(Verification)?;
                pack::write_bits(&mut w[start..], dst, width as usize, code);
                dst += width as usize;
            }
        }
        removed += d.animated_logical_bits.div_ceil(32) as usize - len;
    }
    if removed != 0 {
        let end = (w[24] + w[25]) as usize;
        w.copy_within(end.., end - removed);
        w[25] -= removed as u32;
        let relocate = |value: &mut u32| {
            if *value != 0 {
                *value -= removed as u32;
            }
        };
        for p in [26, 28, 30] {
            relocate(&mut w[p]);
        }
        let scalar = w[28] as usize;
        if scalar != 0 {
            for offset in &mut w[scalar + 2..=scalar + 5] {
                relocate(offset);
            }
            let dir = w[scalar + 5] as usize;
            if dir != 0 {
                for entry in w[dir..dir + 8 * src.segments()].chunks_exact_mut(8) {
                    for offset in &mut entry[3..=6] {
                        relocate(offset);
                    }
                }
            }
        }
        let last = (24..=30).step_by(2).map(|p| w[p] + w[p + 1]).max().unwrap();
        w[2] = last.next_multiple_of(4);
        w.truncate(last as usize);
        w.resize(w[2] as usize, 0);
    }
    // Dense certification preserves each scale component's sign at keys.
    // Even two positive determinants can interpolate through a reflection
    // when two axes cross zero at different times between hot anchors.
    if src.bones.iter().any(|bone| {
        !bone.step[S]
            && bone
                .samples
                .windows(2)
                .any(|pair| pair[0].scale.signum() != pair[1].scale.signum())
    }) {
        w[4] |= format::optional_flags::HAS_NEGATIVE_SCALE;
    }
    let mut bytes = to_bytes(&w);
    if src.config.emit_bnds && src.n != 0 && !src.bones.is_empty() {
        metadata::fill_combined_bounds(src, &mut bytes, Some(clip))?;
    }
    let hash = format::compute_content_hash(&bytes);
    set(&mut bytes, 15, hash);
    Ok(bytes)
}

struct Cooked {
    diagnostics: Vec<CookDiagnostic>,
    full: Vec<u8>,
    hot: Vec<u8>,
    ratio: f64,
    mm: f64,
}
fn dense_cook(sk: &RawSkeleton, raw: &RawClip, cfg: &mut CookConfig) -> Result<CookReport> {
    cfg.enable_frame_stripping = false;
    let full = cook(sk, raw, cfg)?;
    if full.precision_outcome != PrecisionOutcome::Certified
        || !(0.0..=1.0).contains(&full.max_normalized_error_ratio)
    {
        return Err(Verification);
    }
    Ok(full)
}
fn prepare((sk, raw, cfg): &(&RawSkeleton, &RawClip, &CookConfig), stride: u8) -> Result<Cooked> {
    let mut cfg = (*cfg).clone();
    let full = dense_cook(sk, raw, &mut cfg)?;
    // A failed closing-key certification can cause cook to retry without trimming.
    cfg.deduplicate_loop_end_frame = full.diagnostics.contains(&CookDiagnostic::LoopEndRemoved);
    let src = preprocess::prepare(sk, raw, &cfg)?;
    let dense = verify::parse(&src, &full.bytes, true)?;
    let hot = hot_clip(&src, dense, stride)?;
    let measured = verify_hot(&src, hot)?;
    let mm = measured.max_bone_error_mm();
    if !mm.is_finite() {
        return Err(Verification);
    }
    Ok(Cooked {
        diagnostics: full.diagnostics,
        full: full.bytes,
        hot: measured.bytes,
        ratio: full.max_normalized_error_ratio,
        mm,
    })
}

fn verify_hot(src: &SourceClip, hot: Vec<u8>) -> Result<CookReport> {
    // Only transform precision may degrade when bulk pages are absent.
    let (measured, _, scalar_failure) = verify::certify(src, hot)?;
    if scalar_failure {
        return Err(Verification);
    }
    Ok(measured)
}

// The packer emits formats, slots, prefixes and animated words contiguously.
struct Segment<'a> {
    data: &'a [u8],
    desc: SegmentDesc,
    rt: u32,
    scale_flags: u32,
    prefixes: u32,
}
impl<'a> Segment<'a> {
    fn new(clip: ClipView<'a>, i: u32) -> Result<Self> {
        let h = clip.header();
        let d = clip.segment_desc(i).ok_or(Verification)?;
        let prefixes = prefix_words(&clip);
        let base = d.format_words_offset as usize;
        let end =
            (d.prefix_words_offset + prefixes + d.animated_logical_bits.div_ceil(32)) as usize;
        let data = clip.as_bytes().get(base * 4..end * 4).ok_or(Verification)?;
        Ok(Self {
            data,
            desc: d,
            rt: u32::from(h.anim_rot_count) | (u32::from(h.anim_trans_count) << 16),
            scale_flags: u32::from(h.anim_scale_count)
                | (u32::from(h.is_uniform_scale()) << 16)
                | (u32::from(h.segment_count > 1) << 17)
                | (u32::from(d.frame_count) << 18),
            prefixes,
        })
    }
    fn write(
        &self,
        chunk: u32,
        index: usize,
        bytes: &mut Vec<u8>,
        table: &mut Vec<u32>,
    ) -> Result<()> {
        let base = narrow(bytes.len() / 4 - 8)?;
        let d = self.desc;
        let relocate = |v| base + (v - d.format_words_offset);
        let range = if self.scale_flags & (1 << 17) != 0 {
            relocate(d.range_words_offset)
        } else {
            0
        };
        let prefix = relocate(d.prefix_words_offset);
        for (i, x) in [base, self.rt, self.scale_flags, d.bits_per_frame]
            .into_iter()
            .enumerate()
        {
            set(bytes, 10 + index * 4 + i, x);
        }
        table.extend([
            chunk,
            u32::from(d.frame_count),
            d.resident_mask,
            d.bits_per_frame,
            base,
            range,
            prefix,
            prefix + self.prefixes,
            d.animated_logical_bits,
            0,
            0,
            0,
        ]);
        bytes.extend_from_slice(self.data);
        Ok(())
    }
}

// Return the number of whole segments and unpadded bytes. A zero count
// reports the required padded size of an oversized first segment.
fn page_layout(sizes: impl Iterator<Item = usize>, limit: usize) -> Result<(usize, usize)> {
    let mut size = 40usize;
    let mut count = 0;
    for len in sizes {
        let next = size.checked_add(16 + len).ok_or(Overflow)?;
        let aligned = next.checked_next_multiple_of(16).ok_or(Overflow)?;
        if aligned > limit {
            if count == 0 {
                return Ok((0, aligned));
            }
            break;
        }
        size = next;
        count += 1;
    }
    Ok((count, size))
}

fn pages(
    segments: &[Segment<'_>],
    cfg: &DatabaseConfig,
    table: &mut Vec<u32>,
) -> Result<Vec<BulkChunkBlob>> {
    let mut chunks = Vec::new();
    let limit = cfg.max_chunk_bytes.min(DatabaseLimits::default().max_bytes);
    let mut first = 0;
    while first < segments.len() {
        let (count, size) = page_layout(segments[first..].iter().map(|s| s.data.len()), limit)?;
        if count == 0 {
            return Err(CookError::OutputSizeExceeded {
                actual_bytes: size as u64,
                max_bytes: limit as u64,
            });
        }
        let end = first + count;
        let chunk_id = narrow(chunks.len())?;
        let mut bytes = Vec::with_capacity(size.next_multiple_of(16));
        bytes.resize(40 + 16 * (end - first), 0);
        set(&mut bytes, 8, narrow(first)?);
        set(&mut bytes, 9, narrow(end - first)?);
        for (i, s) in segments[first..end].iter().enumerate() {
            s.write(chunk_id, i, &mut bytes, table)?;
        }
        bytes.resize(size.next_multiple_of(16), 0);
        let words = narrow(bytes.len() / 4)?;
        for (i, v) in [
            u32::from_le_bytes(*b"PBCK"),
            1 << 16,
            words,
            chunk_id,
            0,
            0,
            narrow(size / 4 - 8)?,
            0,
        ]
        .into_iter()
        .enumerate()
        {
            set(&mut bytes, i, v);
        }
        chunks.push(BulkChunkBlob {
            chunk_id,
            tier: BulkTier::Cold,
            bytes,
        });
        first = end;
    }
    let medium = (chunks.len() as f64 * f64::from(cfg.medium_tier_fraction)).ceil() as usize;
    for c in &mut chunks[..medium] {
        c.tier = BulkTier::Medium;
    }
    Ok(chunks)
}

fn directory(clips: &[Cooked], cfg: &DatabaseConfig) -> Result<(Vec<u8>, Vec<BulkChunkBlob>)> {
    let mut words = vec![0; 16];
    let mut segments = Vec::new();
    for clip in clips {
        let view = ClipView::parse(&clip.full).map_err(|_| Verification)?;
        let count = view.header().segment_count;
        let start = narrow(segments.len())?;
        if start.checked_add(count).ok_or(Overflow)? > DatabaseLimits::default().max_segments {
            return Err(Overflow);
        }
        words.extend([
            format::read_u32_le(&clip.hot, 15).ok_or(Verification)?,
            start,
            count,
            0,
        ]);
        for i in 0..count {
            segments.push(Segment::new(view, i)?);
        }
    }
    let mut table = Vec::with_capacity(12 * segments.len());
    let mut chunks = pages(&segments, cfg, &mut table)?;
    let chunk_table = narrow(words.len())?;
    for c in &mut chunks {
        set(&mut c.bytes, 4, c.tier as u32);
        let len = format::read_u32_le(&c.bytes, 6).ok_or(Verification)? as usize * 4;
        words.extend([
            c.chunk_id,
            c.tier as u32,
            narrow(c.bytes.len() / 4)?,
            payload_hash(&c.bytes[32..32 + len]),
        ]);
    }
    let segment_table = narrow(words.len())?;
    words.extend(table);
    let total = narrow(words.len())?;
    words[..10].copy_from_slice(&[
        u32::from_le_bytes(*b"PDB0"),
        1 << 16,
        total,
        0,
        narrow(clips.len())?,
        narrow(chunks.len())?,
        narrow(segments.len())?,
        16,
        chunk_table,
        segment_table,
    ]);
    let mut bytes = to_bytes(&words);
    let hash = format::compute_content_hash(&bytes);
    set(&mut bytes, 15, hash);
    for c in &mut chunks {
        set(&mut c.bytes, 5, hash);
        let crc = chunk_checksum(&c.bytes);
        set(&mut c.bytes, 7, crc);
    }
    Ok((bytes, chunks))
}

fn same_bits(a: Transform, b: Transform) -> bool {
    a.is_finite()
        && [R, T, S]
            .into_iter()
            .all(|k| channel(a, k).map(f32::to_bits) == channel(b, k).map(f32::to_bits))
}
// Transfer both independent shell measurements only after verifying the actual
// database samplers against the corresponding standalone clips on the full grid.
fn certify(
    db: DatabaseView<'_>,
    id: u32,
    clip: &Cooked,
    sk: &RawSkeleton,
    chunks: &[Option<BulkChunkView<'_>>],
) -> Result<()> {
    let full = ClipView::parse(&clip.full).map_err(|_| Verification)?;
    let hot = ClipView::parse(&clip.hot).map_err(|_| Verification)?;
    let n = sk.parents.len();
    let binding = ClipBindingRef::Identity { joint_count: n };
    let rest = LocalPose::from_transforms(&sk.rest_pose);
    let rest = Some(rest.as_ref());
    let mut expected = LocalPose::identity(n, true);
    let mut sampled = LocalPose::identity(n, true);
    for f in 0..full.header().logical_frames {
        for fraction in [0, 32768] {
            let t = SampleTime::new(f, fraction);
            let cases: [(_, &dyn prepose::ChunkProvider, _); 2] = [
                (full, &chunks, SampleTier::FullResident),
                (hot, &(), SampleTier::HotFallback),
            ];
            for (reference, provider, tier) in cases {
                reference
                    .sample_pose(t, binding, rest, &mut expected.as_mut())
                    .map_err(|_| Verification)?;
                let used = db
                    .sample_pose(id, hot, t, binding, rest, provider, &mut sampled.as_mut())
                    .map_err(|_| Verification)?;
                if used != tier
                    || (0..n).any(|j| {
                        !same_bits(
                            expected.as_ref().transform(j),
                            sampled.as_ref().transform(j),
                        )
                    })
                {
                    return Err(Verification);
                }
            }
        }
    }
    Ok(())
}

/// Cook a bank in input order. Bulk transforms always use the dense cook
/// (frame stripping disabled). The hot clips retain root motion and scalar
/// curves at their original resolution. A segment larger than the configured
/// chunk limit produces [`CookError::OutputSizeExceeded`].
pub fn build_database(
    entries: &[(&RawSkeleton, &RawClip, &CookConfig)],
    db_config: &DatabaseConfig,
) -> Result<DatabaseReport> {
    if db_config.max_chunk_bytes < 4096 || !(0.0..=1.0).contains(&db_config.medium_tier_fraction) {
        return Err(CookError::Invalid("invalid database configuration"));
    }
    if entries.len() > DatabaseLimits::default().max_clips as usize {
        return Err(Overflow);
    }
    let cook_one = |entry| prepare(entry, db_config.hot_anchor_stride);
    #[cfg(feature = "rayon")]
    let clips: Vec<Cooked> = {
        use rayon::prelude::*;
        entries.par_iter().map(cook_one).collect::<Result<_>>()?
    };
    #[cfg(not(feature = "rayon"))]
    let clips: Vec<Cooked> = entries.iter().map(cook_one).collect::<Result<_>>()?;
    let (database_header, chunks) = directory(&clips, db_config)?;
    let db = DatabaseView::parse(&database_header).map_err(|_| Verification)?;
    let mounted = chunks
        .iter()
        .map(|c| {
            BulkChunkView::parse(&c.bytes)
                .map(Some)
                .map_err(|_| Verification)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut hot_total_bytes = database_header.len();
    let mut cold_total_bytes = 0usize;
    for c in &chunks {
        cold_total_bytes = cold_total_bytes
            .checked_add(c.bytes.len())
            .ok_or(Overflow)?;
    }
    let mut full_standalone_bytes = 0usize;
    let mut full_resident_max_ratio = 0_f64;
    let mut hot_fallback_max_mm = 0_f64;
    let mut diagnostics = Vec::with_capacity(clips.len());
    let mut hot_clips = Vec::with_capacity(clips.len());
    for (id, c) in clips.into_iter().enumerate() {
        certify(db, id as u32, &c, entries[id].0, &mounted)?;
        full_standalone_bytes = full_standalone_bytes
            .checked_add(c.full.len())
            .ok_or(Overflow)?;
        hot_total_bytes = hot_total_bytes.checked_add(c.hot.len()).ok_or(Overflow)?;
        full_resident_max_ratio = full_resident_max_ratio.max(c.ratio);
        hot_fallback_max_mm = hot_fallback_max_mm.max(c.mm);
        diagnostics.push(c.diagnostics);
        hot_clips.push(c.hot);
    }
    Ok(DatabaseReport {
        diagnostics,
        database_header,
        hot_clips,
        chunks,
        hot_total_bytes,
        cold_total_bytes,
        full_standalone_bytes,
        full_resident_max_ratio,
        hot_fallback_max_mm,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use RawKeyframeTrack::Uniform;
    use prepose::{DatabaseError, JointVelocity, NO_PARENT, SimdLevel, SimdMode};

    fn fixture(
        n: usize,
        frames: usize,
        scaled: bool,
        looping: bool,
    ) -> (RawSkeleton, RawClip, CookConfig) {
        let sk = RawSkeleton {
            parents: vec![NO_PARENT; n],
            rest_pose: vec![Transform::IDENTITY; n],
            ..Default::default()
        };
        let joints = (0..n)
            .map(|j| {
                let wave = |f: usize| ((f * f + 13 * j + 7 * f * j) % 127) as f32 / 512. - 0.125;
                RawJointTrack {
                    rotation: Some(Uniform(
                        (0..frames)
                            .map(|f| Quat::from_xyzw(wave(f), wave(f + 1), wave(f + 2), 1.))
                            .collect(),
                    )),
                    translation: Some(Uniform(
                        (0..frames)
                            .map(|f| Vec3::new(wave(f), wave(f + 3), wave(f + 7)))
                            .collect(),
                    )),
                    scale: scaled.then(|| {
                        Uniform(
                            (0..frames)
                                .map(|f| Vec3::new(1. + wave(f), 1., 1.))
                                .collect(),
                        )
                    }),
                }
            })
            .collect();
        (
            sk,
            RawClip {
                joints,
                looping,
                ..Default::default()
            },
            CookConfig::default(),
        )
    }
    fn bank(
        inputs: &[(RawSkeleton, RawClip, CookConfig)],
        config: DatabaseConfig,
    ) -> Result<DatabaseReport> {
        let refs: Vec<_> = inputs.iter().map(|(s, c, k)| (s, c, k)).collect();
        build_database(&refs, &config)
    }
    fn unaligned(bytes: &[u8]) -> Vec<u8> {
        let mut v = vec![0];
        v.extend_from_slice(bytes);
        v
    }
    fn w(bytes: &[u8], i: usize) -> usize {
        format::read_u32_le(bytes, i).unwrap() as usize
    }

    #[test]
    fn budget_matches_padded_bank_and_rejects_impossible_caps() {
        let mut inputs = [
            fixture(10, 75, true, false),
            fixture(2, 9, false, true),
            fixture(1, 0, false, false),
        ];
        inputs[0].2.segment_shift = Some(5);
        inputs[1].2.emit_bnds = false;
        let entries: Vec<_> = inputs.iter().map(|(s, c, k)| (s, c, k)).collect();
        let plan = |max_resident_bytes| {
            plan_database_budget(&entries, &DatabaseBudget { max_resident_bytes })
        };
        let dense = plan(usize::MAX).unwrap();
        assert_eq!(dense.config.hot_anchor_stride, 1);
        let CookError::OutputSizeExceeded {
            actual_bytes,
            max_bytes: 0,
        } = plan(0).unwrap_err()
        else {
            panic!("expected minimum footprint")
        };
        let minimum = actual_bytes as usize;
        assert!(minimum < dense.resident_bytes);
        for cap in [
            minimum,
            (minimum + dense.resident_bytes) / 2,
            dense.resident_bytes,
        ] {
            let p = plan(cap).unwrap();
            let report = build_database(&entries, &p.config).unwrap();
            assert!(p.resident_bytes <= cap);
            assert_eq!(p.resident_bytes, report.hot_total_bytes);
            assert_eq!(p.directory_bytes, report.database_header.len());
            assert_eq!(p.cold_bytes, report.cold_total_bytes);
            assert_eq!(p.chunk_count, report.chunks.len());
        }
        assert_eq!(
            plan_database_budget(
                &[],
                &DatabaseBudget {
                    max_resident_bytes: 64
                }
            )
            .unwrap()
            .resident_bytes,
            64
        );
    }

    #[test]
    fn streaming_bank_and_simd_parity() {
        let inputs: Vec<_> = (0..6)
            .map(|i| {
                fixture(
                    if i % 2 == 0 { 65 } else { 24 },
                    49 + i,
                    i % 3 != 1,
                    i % 2 == 0,
                )
            })
            .collect();
        let config = DatabaseConfig {
            max_chunk_bytes: 16384,
            ..Default::default()
        };
        let report = bank(&inputs, config).unwrap();
        eprintln!(
            "hot {} full {} cold {} chunks {} max ratio {} fallback {} mm",
            report.hot_total_bytes,
            report.full_standalone_bytes,
            report.cold_total_bytes,
            report.chunks.len(),
            report.full_resident_max_ratio,
            report.hot_fallback_max_mm
        );
        assert!(report.hot_total_bytes * 2 < report.full_standalone_bytes);
        assert!(report.full_resident_max_ratio <= 1.);
        assert!((0.01..500.).contains(&report.hot_fallback_max_mm));
        let header = unaligned(&report.database_header);
        let db = DatabaseView::parse(&header[1..]).unwrap();
        assert_eq!(db.clip_count(), 6);
        assert_eq!(db.chunk_count() as usize, report.chunks.len());
        assert_eq!(db.chunk_tier(0), Some(BulkTier::Medium));
        assert_eq!(db.chunk_tier(db.chunk_count() - 1), Some(BulkTier::Cold));
        assert_eq!(db.chunk_byte_len(db.chunk_count()), None);
        let raw: Vec<_> = report.chunks.iter().map(|c| unaligned(&c.bytes)).collect();
        let pages: Vec<_> = raw
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let page = BulkChunkView::parse(&b[1..]).unwrap();
                assert_eq!(page.database_hash(), db.content_hash());
                assert_eq!(page.chunk_id() as usize, i);
                assert_eq!(db.chunk_byte_len(i as u32), Some(b.len() - 1));
                assert!(b.len() - 1 <= config.max_chunk_bytes);
                assert_eq!(db.chunk_tier(i as u32), Some(page.tier()));
                Some(page)
            })
            .collect();
        let partial = [pages[0]];
        let mut tiers = [false; 3];
        let mut digest = 0xcbf29ce484222325u64;
        for (i, (sk, raw, cfg)) in inputs.iter().enumerate() {
            let id = i as u32;
            let dense = cook(sk, raw, cfg).unwrap();
            let full = ClipView::parse(&dense.bytes).unwrap();
            let hot = ClipView::parse(&report.hot_clips[i]).unwrap();
            for sec in [
                SectionId::TransformClassification,
                SectionId::TransformConstants,
                SectionId::TransformClipRanges,
            ] {
                let p = full.section(sec);
                assert_eq!(hot.section(sec), p);
                let span = p.offset_words as usize * 4..(p.offset_words + p.len_words) as usize * 4;
                assert_eq!(&hot.as_bytes()[span.clone()], &full.as_bytes()[span]);
            }
            let h = hot.header();
            for s in 0..h.segment_count {
                let d = hot.segment_desc(s).unwrap();
                assert_eq!(d.resident_mask, mask(d.frame_count, 8));
                assert!(db.is_segment_resident(id, s, pages.as_slice()));
                assert!(!db.is_segment_resident(id, s, &()));
            }
            let n = sk.parents.len();
            let binding = ClipBindingRef::Identity { joint_count: n };
            let mut reference = LocalPose::identity(n, true);
            let mut actual = LocalPose::identity(n, true);
            for f in 0..=h.logical_frames {
                for fraction in [0, 32768, 54321] {
                    let t = SampleTime::new(f, fraction);
                    for provider in [pages.as_slice(), &[][..], partial.as_slice()] {
                        let frame = if raw.looping {
                            f % h.logical_frames
                        } else {
                            f.min(h.logical_frames - 1)
                        };
                        let next = if raw.looping {
                            (frame + 1) % h.logical_frames
                        } else {
                            (frame + 1).min(h.logical_frames - 1)
                        };
                        let [a, b] = [frame, next].map(|frame| {
                            db.is_segment_resident(id, frame >> h.segment_shift, provider)
                        });
                        let (tier, index) = match (a, b) {
                            (true, true) => (SampleTier::FullResident, 0),
                            (false, false) => (SampleTier::HotFallback, 1),
                            _ => (SampleTier::Mixed, 2),
                        };
                        tiers[index] = true;
                        let standalone = if a { full } else { hot };
                        standalone
                            .sample_pose(t, binding, None, &mut reference.as_mut())
                            .unwrap();
                        for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
                            let used = db
                                .with_simd_mode(mode)
                                .sample_pose(
                                    id,
                                    hot,
                                    t,
                                    binding,
                                    None,
                                    provider,
                                    &mut actual.as_mut(),
                                )
                                .unwrap();
                            assert_eq!(used, tier);
                            for j in 0..n {
                                let x = actual.as_ref().transform(j);
                                assert!(
                                    same_bits(reference.as_ref().transform(j), x),
                                    "{mode:?} {id} {t:?} joint {j} {tier:?}"
                                );
                                if mode == SimdMode::Scalar4 {
                                    for k in [R, T, S] {
                                        for v in channel(x, k) {
                                            digest = (digest ^ u64::from(v.to_bits()))
                                                .wrapping_mul(0x100000001b3);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(tiers, [true; 3]);
        assert_eq!(digest, 0xb2c9_cbe5_1d9e_0a92);
        eprintln!(
            "{:?} / {:?} database digest {digest:016x}",
            SimdLevel::resolve(SimdMode::Wide4),
            SimdLevel::detect()
        );
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn serial_and_rayon_are_identical() {
        let inputs = [fixture(24, 65, true, false), fixture(24, 47, false, true)];
        let run = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let entries: Vec<_> = inputs.iter().map(|(s, c, k)| (s, c, k)).collect();
                    let plan = plan_database_budget(
                        &entries,
                        &DatabaseBudget {
                            max_resident_bytes: usize::MAX,
                        },
                    )
                    .unwrap();
                    let reports: Vec<_> = entries
                        .iter()
                        .map(|(sk, raw, _)| diagnose_clip(sk, raw))
                        .collect();
                    (
                        plan,
                        reports,
                        bank(
                            &inputs,
                            DatabaseConfig {
                                max_chunk_bytes: 8192,
                                ..Default::default()
                            },
                        )
                        .unwrap(),
                    )
                })
        };
        assert_eq!(run(1), run(4));
    }

    #[test]
    fn sinks_match_standalone_across_eviction_and_wrap() {
        let inputs = [fixture(24, 48, true, true)];
        let report = bank(
            &inputs,
            DatabaseConfig {
                max_chunk_bytes: 8192,
                ..Default::default()
            },
        )
        .unwrap();
        let db = DatabaseView::parse(&report.database_header).unwrap();
        let hot = ClipView::parse(&report.hot_clips[0]).unwrap();
        let (sk, raw, cfg) = &inputs[0];
        let bytes = cook(sk, raw, cfg).unwrap().bytes;
        let full = ClipView::parse(&bytes).unwrap();
        let all: Vec<_> = report
            .chunks
            .iter()
            .map(|c| Some(BulkChunkView::parse(&c.bytes).unwrap()))
            .collect();
        let mut output = LocalPose::identity(24, true);
        let mut reference = LocalPose::identity(24, true);
        let mut velocity = [JointVelocity::ZERO; 24];
        let mut expected = [JointVelocity::ZERO; 24];
        let binding = ClipBindingRef::Identity { joint_count: 24 };
        for (provider, tier, standalone) in [
            (all.as_slice(), SampleTier::FullResident, full),
            (&[][..], SampleTier::HotFallback, hot),
        ] {
            for f in [0, 6, 15, 16, 31, 47] {
                let t = SampleTime::new(f, 32768);
                standalone
                    .sample_with_velocity(
                        t,
                        binding,
                        None,
                        &mut reference.as_mut(),
                        &mut expected[..],
                    )
                    .unwrap();
                assert_eq!(
                    db.sample_with_velocity(
                        0,
                        hot,
                        t,
                        binding,
                        None,
                        &provider,
                        &mut output.as_mut(),
                        &mut velocity[..]
                    )
                    .unwrap(),
                    tier
                );
                for j in 0..24 {
                    assert!(same_bits(
                        reference.as_ref().transform(j),
                        output.as_ref().transform(j)
                    ));
                    let bits = |v: JointVelocity| {
                        [v.linear, v.angular].map(|v| v.to_array().map(f32::to_bits))
                    };
                    assert_eq!(bits(velocity[j]), bits(expected[j]));
                    let (x, used) = db.sample_joint(0, hot, t, j, None, provider).unwrap();
                    assert_eq!(tier, used);
                    assert!(same_bits(standalone.sample_joint(t, j, None).unwrap(), x));
                }
                assert_eq!(
                    db.sample_pose_writer(0, hot, t, binding, None, provider, &mut output.as_mut())
                        .unwrap(),
                    tier
                );
                for j in 0..24 {
                    assert!(same_bits(
                        reference.as_ref().transform(j),
                        output.as_ref().transform(j)
                    ));
                }
            }
        }
    }
    #[test]
    fn rejects_corrupt_tables_and_falls_back_for_wrong_pages() {
        let report = bank(&[fixture(8, 34, false, false)], Default::default()).unwrap();
        let header = &report.database_header;
        let page = &report.chunks[0].bytes;
        let db = DatabaseView::parse(header).unwrap();
        let hot = ClipView::parse(&report.hot_clips[0]).unwrap();
        assert_eq!(payload_hash(b"123456789"), 0xe3069283);
        for i in 0..header.len() {
            assert!(DatabaseView::parse(&header[..i]).is_err());
        }
        for i in 0..page.len() {
            assert!(BulkChunkView::parse(&page[..i]).is_err());
        }
        let mut bad = header.clone();
        bad[60] ^= 1;
        assert_eq!(
            DatabaseView::parse(&bad).unwrap_err(),
            DatabaseError::ChecksumMismatch
        );
        let mut bad = page.clone();
        bad[28] ^= 1;
        assert_eq!(
            BulkChunkView::parse(&bad).unwrap_err(),
            DatabaseError::ChecksumMismatch
        );
        let chunks = w(header, 8);
        let segments = w(header, 9);
        for (i, v) in [
            (0, 0),
            (1, 1),
            (2, 0),
            (3, 1),
            (4, u32::MAX),
            (5, u32::MAX),
            (6, u32::MAX),
            (7, 0),
            (8, 16),
            (9, u32::MAX),
            (14, 1),
            (17, 1),
            (18, u32::MAX),
            (19, 1),
            (chunks, 1),
            (chunks + 1, 2),
            (chunks + 2, u32::MAX),
            (segments, 1),
            (segments + 1, 0),
            (segments + 2, 3),
            (segments + 3, u32::MAX),
            (segments + 4, u32::MAX),
            (segments + 5, 0),
            (segments + 6, 0),
            (segments + 7, 0),
            (segments + 8, 0),
            (segments + 9, 1),
            (segments + 16, w(header, segments + 4) as u32),
        ] {
            let mut bad = header.clone();
            set(&mut bad, i, v);
            let crc = format::compute_content_hash(&bad);
            set(&mut bad, 15, crc);
            assert!(DatabaseView::parse(&bad).is_err(), "directory word {i}");
        }
        for (i, v) in [
            (0, 0),
            (1, 1),
            (2, 0),
            (4, 2),
            (6, u32::MAX),
            (8, u32::MAX),
            (9, u32::MAX),
            (10, u32::MAX),
            (11, u32::MAX),
            (12, u32::MAX),
            (13, u32::MAX),
            (8 + w(header, segments + 4), u32::MAX),
            (8 + w(header, segments + 6), 1),
        ] {
            let mut bad = page.clone();
            set(&mut bad, i, v);
            let crc = chunk_checksum(&bad);
            set(&mut bad, 7, crc);
            assert!(BulkChunkView::parse(&bad).is_err(), "page word {i}");
        }
        let limits = DatabaseLimits::default();
        for small in [
            DatabaseLimits {
                max_bytes: 32,
                ..limits
            },
            DatabaseLimits {
                max_chunks: 0,
                ..limits
            },
            DatabaseLimits {
                max_segments: 1,
                ..limits
            },
        ] {
            assert_eq!(
                BulkChunkView::parse_with_limits(page, small).unwrap_err(),
                DatabaseError::LimitExceeded
            );
            assert_eq!(
                DatabaseView::parse_with_limits(header, small).unwrap_err(),
                DatabaseError::LimitExceeded
            );
        }
        assert_eq!(
            DatabaseView::parse_with_limits(
                header,
                DatabaseLimits {
                    max_clips: 0,
                    ..limits
                }
            )
            .unwrap_err(),
            DatabaseError::LimitExceeded
        );
        let t = SampleTime::new(3, 12345);
        for i in [3, 4, 5, 8 + w(header, segments + 7)] {
            let mut wrong = page.clone();
            wrong[i * 4] ^= 1;
            let crc = chunk_checksum(&wrong);
            set(&mut wrong, 7, crc);
            let provider = [Some(BulkChunkView::parse(&wrong).unwrap())];
            assert!(!db.is_segment_resident(0, 0, &provider));
            let (value, tier) = db.sample_joint(0, hot, t, 0, None, &provider).unwrap();
            assert_eq!(tier, SampleTier::HotFallback);
            assert!(same_bits(value, hot.sample_joint(t, 0, None).unwrap()));
        }
        assert!(db.sample_joint(1, hot, t, 0, None, &()).is_err());
        assert!(db.sample_joint(0, hot, t, 8, None, &()).is_err());
        let other = bank(&[fixture(8, 34, true, false)], Default::default()).unwrap();
        assert!(
            db.sample_joint(
                0,
                ClipView::parse(&other.hot_clips[0]).unwrap(),
                t,
                0,
                None,
                &()
            )
            .is_err()
        );
    }

    #[test]
    fn empty_constant_zero_bit_and_single_segment_clips() {
        let empty = bank(&[], Default::default()).unwrap();
        assert!(empty.chunks.is_empty());
        assert_eq!(empty.database_header.len(), 64);
        let mut inputs = vec![
            fixture(1, 0, false, false),
            fixture(1, 1, false, true),
            fixture(1, 32, false, true),
            fixture(1, 49, false, false),
            fixture(1, 49, false, true),
        ];
        inputs[3].1.joints[0] = RawJointTrack {
            translation: Some(Uniform(vec![Vec3::X; 49])),
            ..Default::default()
        };
        inputs[4].1.joints[0] = RawJointTrack {
            translation: Some(Uniform(
                (0..49)
                    .map(|f| Vec3::X * if (16..32).contains(&f) { 0. } else { f as f32 })
                    .collect(),
            )),
            ..Default::default()
        };
        for stride in [0, 1, 32, 255] {
            let report = bank(
                &inputs,
                DatabaseConfig {
                    hot_anchor_stride: stride,
                    medium_tier_fraction: 0.,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(report.chunks[0].tier, BulkTier::Cold);
            let hot = ClipView::parse(&report.hot_clips[2]).unwrap();
            assert_eq!(
                hot.segment_desc(0).unwrap().resident_mask,
                if stride == 1 { u32::MAX } else { 0x8000_0001 }
            );
            let hot = ClipView::parse(&report.hot_clips[3]).unwrap();
            assert_eq!(hot.segment_desc(0).unwrap().bits_per_frame, 0);
            let hot = ClipView::parse(&report.hot_clips[4]).unwrap();
            assert_eq!(hot.segment_desc(1).unwrap().bits_per_frame, 0);
        }
    }

    #[test]
    fn reports_rebase_origins_and_scale_warnings_in_clip_order() {
        let (sk, mut first, mut cfg) = fixture(1, 1, false, false);
        cfg.rebase_extreme_translations = true;
        first.joints[0].translation = Some(Uniform(vec![Vec3::X * 200_000.]));
        let mut second = first.clone();
        second.joints[0] = RawJointTrack {
            scale: Some(Uniform(vec![Vec3::ZERO])),
            ..Default::default()
        };
        let report = build_database(
            &[(&sk, &first, &cfg), (&sk, &second, &cfg)],
            &Default::default(),
        )
        .unwrap();
        assert_eq!(
            report.diagnostics,
            [
                vec![CookDiagnostic::ExtremeTranslation {
                    joint: Some(0),
                    distance_m: 200_000.,
                    origin: [200_000., 0., 0.]
                }],
                vec![CookDiagnostic::ScaleFloored(0)],
            ]
        );
    }

    #[test]
    fn hot_bounds_include_dense_half_frame_excursions() {
        let (mut sk, mut raw, cfg) = fixture(2, 3, false, false);
        sk.parents[1] = 0;
        raw.joints[0] = RawJointTrack {
            scale: Some(Uniform(vec![Vec3::ONE, Vec3::splat(4.), Vec3::ONE])),
            ..Default::default()
        };
        raw.joints[1] = RawJointTrack {
            translation: Some(Uniform(vec![Vec3::X * 4., Vec3::X, Vec3::X * 4.])),
            ..Default::default()
        };
        let report = build_database(&[(&sk, &raw, &cfg)], &Default::default()).unwrap();
        let hot = ClipView::parse(&report.hot_clips[0]).unwrap();
        let db = DatabaseView::parse(&report.database_header).unwrap();
        let pages: Vec<_> = report
            .chunks
            .iter()
            .map(|c| Some(BulkChunkView::parse(&c.bytes).unwrap()))
            .collect();
        let bounds = hot.segment_bounds(0).unwrap();
        let mut pose = LocalPose::identity(2, true);
        let cases: [(&dyn prepose::ChunkProvider, f32); 2] = [(&pages.as_slice(), 6.25), (&(), 4.)];
        for (provider, x) in cases {
            db.sample_pose(
                0,
                hot,
                SampleTime::new(0, 32768),
                ClipBindingRef::Identity { joint_count: 2 },
                None,
                provider,
                &mut pose.as_mut(),
            )
            .unwrap();
            let tip = pose.as_ref().scale(0) * pose.as_ref().translation(1);
            assert_eq!(tip.x, x);
            assert!(math::vec3_length(tip - bounds.center) <= bounds.radius);
        }
    }

    #[test]
    fn hot_anchors_can_cross_scale_axes_at_different_times_without_bounds() {
        let (sk, mut raw, mut cfg) = fixture(1, 3, false, false);
        cfg.emit_bnds = false;
        raw.joints[0] = RawJointTrack {
            scale: Some(Uniform(vec![
                Vec3::ONE,
                Vec3::ONE,
                Vec3::new(-3., -0.5, 1.),
            ])),
            ..Default::default()
        };
        let flag = format::optional_flags::HAS_NEGATIVE_SCALE;
        let full = cook(&sk, &raw, &cfg).unwrap();
        assert_eq!(
            ClipView::parse(&full.bytes)
                .unwrap()
                .header()
                .optional_flags
                & flag,
            0
        );
        let report = build_database(&[(&sk, &raw, &cfg)], &Default::default()).unwrap();
        let hot = ClipView::parse(&report.hot_clips[0]).unwrap();
        let s = hot
            .sample_joint(SampleTime::new(1, 0), 0, None)
            .unwrap()
            .scale;
        assert!(s.x * s.y * s.z < 0.);
        assert_ne!(hot.header().optional_flags & flag, 0);
    }

    #[test]
    fn hot_verification_rejects_scalar_drift_even_with_valid_checksum() {
        let (sk, mut raw, cfg) = fixture(1, 3, false, false);
        raw.scalars.push(RawScalarTrack {
            values: Uniform(vec![1.]),
            error_tolerance: None,
            per_interval_step: None,
        });
        let mut report = build_database(&[(&sk, &raw, &cfg)], &Default::default()).unwrap();
        raw.scalars[0].values = Uniform(vec![2.]);
        let src = preprocess::prepare(&sk, &raw, &cfg).unwrap();
        assert!(matches!(
            verify_hot(&src, report.hot_clips.pop().unwrap()),
            Err(Verification)
        ));
    }

    #[test]
    fn anchor_repacking_preserves_scalar_root_and_metadata() {
        let (sk, mut raw, mut cfg) = fixture(8, 49, true, true);
        cfg.enable_frame_stripping = true;
        cfg.emit_bfsl = true;
        cfg.deduplicate_loop_end_frame = true;
        raw.scalars.push(RawScalarTrack {
            values: Uniform((0..49).map(|i| i as f32 / 32.).collect()),
            error_tolerance: None,
            per_interval_step: Some((0..49).map(|i| i % 2 == 0).collect()),
        });
        raw.root_motion = Some(RawRootMotion {
            translations: Uniform((0..49).map(|i| Vec3::X * i as f32).collect()),
            rotations: Uniform(vec![Quat::IDENTITY; 49]),
            step: false,
            cycle_override: None,
        });
        let report = build_database(&[(&sk, &raw, &cfg)], &Default::default()).unwrap();
        let plan = plan_database_budget(
            &[(&sk, &raw, &cfg)],
            &DatabaseBudget {
                max_resident_bytes: report.hot_total_bytes,
            },
        )
        .unwrap();
        let planned = build_database(&[(&sk, &raw, &cfg)], &plan.config).unwrap();
        assert_eq!(plan.resident_bytes, planned.hot_total_bytes);
        assert_eq!(plan.cold_bytes, planned.cold_total_bytes);
        let hot = ClipView::parse(&report.hot_clips[0]).unwrap();
        let dense = cook(&sk, &raw, &cfg).unwrap();
        let full = ClipView::parse(&dense.bytes).unwrap();
        assert!(hot.bfs_schedule().is_some());
        assert!(hot.segment_bounds(0).is_some());
        for f in 0..49 {
            let t = SampleTime::new(f, 32768);
            assert_eq!(hot.sample_root(t), full.sample_root(t));
            assert_eq!(hot.sample_scalar(t, 0), full.sample_scalar(t, 0));
        }
    }

    #[test]
    fn invalid_policies_and_oversized_segments_fail_cleanly() {
        for value in [f32::NAN, -0.1, 1.1] {
            assert!(
                bank(
                    &[],
                    DatabaseConfig {
                        medium_tier_fraction: value,
                        ..Default::default()
                    }
                )
                .is_err()
            );
        }
        assert!(
            bank(
                &[],
                DatabaseConfig {
                    max_chunk_bytes: 4095,
                    ..Default::default()
                }
            )
            .is_err()
        );
        let large = [fixture(65, 32, true, false)];
        let (sk, raw, cfg) = &large[0];
        let plan = plan_database_budget(
            &[(sk, raw, cfg)],
            &DatabaseBudget {
                max_resident_bytes: usize::MAX,
            },
        )
        .unwrap();
        assert!(plan.config.max_chunk_bytes > 4096);
        assert_eq!(
            bank(&large, plan.config).unwrap().cold_total_bytes,
            plan.cold_bytes
        );
        assert!(matches!(
            bank(
                &large,
                DatabaseConfig {
                    max_chunk_bytes: 4096,
                    ..Default::default()
                }
            ),
            Err(CookError::OutputSizeExceeded { .. })
        ));
    }
}
