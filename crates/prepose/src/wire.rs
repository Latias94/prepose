//! Zero-copy arbitrary-alignment `ClipView<'a>` validator and metadata accessors (Track A).

use crate::error::ClipError;
use crate::format::{ClipHeader, SectionEntry, SectionId, SegmentDesc, ValidationLimits};
use crate::types::BoundingSphere;

/// Validated read-only view over an immutable `pclip` v0.1 byte slice (`&[u8]`, arbitrary alignment).
#[derive(Copy, Clone, Debug)]
pub struct ClipView<'a> {
    pub(crate) bytes: &'a [u8],
    pub(crate) header: ClipHeader,
    pub(crate) sections: [SectionEntry; crate::format::SECTION_COUNT],
}

/// Borrowed view over optional Section `[7]` `BFSL` (BFS depth-bucketed GPU FK schedule).
#[derive(Copy, Clone, Debug)]
pub struct BfsScheduleView<'a> {
    pub(crate) bytes: &'a [u8],
    pub(crate) base_word: usize,
    pub(crate) max_depth: u32,
    pub(crate) joint_count: u32,
}

impl<'a> BfsScheduleView<'a> {
    /// Maximum tree depth (`level_offsets` has `max_depth + 1` entries).
    #[inline]
    pub const fn max_depth(&self) -> u32 {
        self.max_depth
    }

    /// Number of joints covered by the BFS schedule.
    #[inline]
    pub const fn joint_count(&self) -> u32 {
        self.joint_count
    }

    /// Raw underlying container bytes and word offset (for GPU upload helpers).
    #[inline]
    pub const fn raw_location(&self) -> (&'a [u8], usize) {
        (self.bytes, self.base_word)
    }
}

impl<'a> ClipView<'a> {
    /// Parse and validate a `pclip` v0.1 byte slice using [`ValidationLimits::default`].
    pub fn parse(bytes: &'a [u8]) -> Result<Self, ClipError> {
        Self::parse_with_limits(bytes, ValidationLimits::default())
    }

    /// Parse and validate a `pclip` v0.1 byte slice under explicit untrusted-input limits.
    pub fn parse_with_limits(
        _bytes: &'a [u8],
        _limits: ValidationLimits,
    ) -> Result<Self, ClipError> {
        Err(ClipError::Truncated)
    }

    /// Underlying immutable bytes.
    #[inline]
    pub const fn as_bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// Parsed clip header.
    #[inline]
    pub const fn header(&self) -> &ClipHeader {
        &self.header
    }

    /// Section directory entry.
    #[inline]
    pub const fn section(&self, id: SectionId) -> SectionEntry {
        self.sections[id as usize]
    }

    /// Read segment descriptor `seg_index` (`< header().segment_count`).
    pub fn segment_desc(&self, _seg_index: u32) -> Option<SegmentDesc> {
        None
    }

    /// Read optional per-segment bounding sphere from TLV `BNDS` if present.
    pub fn segment_bounds(&self, _seg_index: u32) -> Option<BoundingSphere> {
        None
    }

    /// Read optional BFS depth-bucketed GPU FK schedule from TLV `BFSL` if present.
    pub fn bfs_schedule(&self) -> Option<BfsScheduleView<'a>> {
        None
    }
}
