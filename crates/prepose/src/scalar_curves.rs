//! Self-contained Section `[6]` scalar, morph and IK curves.

use crate::decode::{Field, Frame};
use crate::error::{
    ClipError::{self, *},
    SampleError,
};
use crate::format::{ScalarInterpMode, SectionEntry, SubTrackClass, format_byte_bits};
use crate::math;
use crate::time::resolve_sample_pair;
use crate::types::SampleTime;
use crate::wire::{Channel, ClipView, check_array};

#[derive(Clone, Copy, Default)]
struct Ranks {
    constants: usize,
    animated: usize,
    mixed: usize,
}

impl Ranks {
    fn advance(&mut self, code: u8) {
        self.constants += usize::from(code & 3 == 1);
        self.animated += usize::from(code & 3 == 2);
        self.mixed += usize::from(code >> 2 == 2);
    }
}

impl ClipView<'_> {
    pub(crate) fn validate_scalars(&self) -> Result<bool, ClipError> {
        let sec = self.sections[6];
        if sec.is_empty() {
            return Ok(false);
        }
        if sec.len_words < 8 {
            return Err(InvalidScalarSection("header length"));
        }
        let p = sec.offset_words as usize;
        let n = self.header.scalar_track_count as usize;
        let constants = (self.word(p) >> 16) as usize;
        let animated = self.word(p + 1) as u16 as usize;
        let mixed = (self.word(p + 1) >> 16) as usize;
        if self.word(p) as u16 as usize != n || constants + animated > n || mixed > animated {
            return Err(InvalidScalarSection("counts"));
        }
        if self.header.logical_frames == 0 && animated > 0 {
            return Err(InvalidScalarSection("animated scalars in empty clip"));
        }
        if self.word(p + 6) != 0 || self.word(p + 7) != 0 {
            return Err(NonZeroReservedBits);
        }
        let meta = p + 8;
        let groups = n.div_ceil(32);
        let checks = meta + n.div_ceil(4);
        let start = checks + 2 * groups;
        let end = p + sec.len_words as usize;
        if self.word(p + 2) as usize != meta || start > end {
            return Err(InvalidScalarSection("metadata"));
        }
        self.check_padding(meta as u32, 8 * n as u32)?;
        let mut ranks = Ranks::default();
        for i in 0..n {
            if i % 32 == 0
                && (self.word(checks + i / 32)
                    != ranks.constants as u32 | ((ranks.animated as u32) << 16)
                    || self.word(checks + groups + i / 32) as usize != ranks.mixed)
            {
                return Err(InvalidScalarSection("rank checkpoint"));
            }
            let code = self.byte(meta * 4 + i);
            if code & 0xf0 != 0 {
                return Err(NonZeroReservedBits);
            }
            if SubTrackClass::from_u8(code & 3).is_none()
                || ScalarInterpMode::from_u8(code >> 2).is_none()
                || (code & 3 != 2 && code >> 2 != 0)
            {
                return Err(InvalidScalarSection("class or interpolation"));
            }
            ranks.advance(code);
        }
        if (ranks.constants, ranks.animated, ranks.mixed) != (constants, animated, mixed) {
            return Err(InvalidScalarSection("rank totals"));
        }
        let pool = SectionEntry {
            offset_words: start as u32,
            len_words: (end - start) as u32,
        };
        let values = self.word(p + 3);
        let ranges = self.word(p + 4);
        let dir = self.word(p + 5);
        check_array(pool, values, constants as u64)?;
        check_array(pool, ranges, 2 * animated as u64)?;
        check_array(
            pool,
            dir,
            if animated == 0 {
                0
            } else {
                8 * u64::from(self.header.segment_count)
            },
        )?;
        for i in 0..constants {
            self.safe_float(values as usize + i)?;
        }
        self.validate_ranges(ranges as usize, animated, 1)?;
        if animated == 0 {
            return Ok(false);
        }
        self.validate_segments(
            dir,
            pool,
            &[Channel {
                count: animated,
                components: 1,
                rotation: false,
            }],
            Some(mixed),
        )
    }

    /// Sample all scalar tracks with one sequential pass over the format bytes.
    /// For sparse Mixed curves, bit `local_frame0` of `step_mask` governs the
    /// entire physical span starting at that resident frame, including stripped frames.
    pub fn sample_scalars(&self, time: SampleTime, out: &mut [f32]) -> Result<(), SampleError> {
        let n = self.header.scalar_track_count as usize;
        if n == 0 {
            return Err(SampleError::NoScalarCurves);
        }
        if out.len() != n {
            return Err(SampleError::LengthMismatch {
                expected: n,
                actual: out.len(),
            });
        }
        self.scalar_range(time, 0, out)
    }

    /// Sample one scalar. Classification uses a 32-track checkpoint. The v0.1
    /// scalar stream has no bit prefixes, so seeking sums preceding format widths.
    pub fn sample_scalar(&self, time: SampleTime, index: usize) -> Result<f32, SampleError> {
        let len = self.header.scalar_track_count as usize;
        if len == 0 {
            return Err(SampleError::NoScalarCurves);
        }
        if index >= len {
            return Err(SampleError::TrackOutOfBounds { index, len });
        }
        let mut value = 0.0;
        self.scalar_range(time, index, core::slice::from_mut(&mut value))?;
        Ok(value)
    }

    fn scalar_range(
        &self,
        time: SampleTime,
        start: usize,
        out: &mut [f32],
    ) -> Result<(), SampleError> {
        if self.header.logical_frames == 0 {
            return Err(SampleError::EmptyClip);
        }
        let p = self.sections[6].offset_words as usize;
        let meta = p + 8;
        let n = self.header.scalar_track_count as usize;
        let check = meta + n.div_ceil(4) + start / 32;
        let mut ranks = Ranks {
            constants: self.word(check) as u16 as usize,
            animated: (self.word(check) >> 16) as usize,
            mixed: self.word(check + n.div_ceil(32)) as usize,
        };
        for i in start / 32 * 32..start {
            ranks.advance(self.byte(meta * 4 + i));
        }
        let values = self.word(p + 3) as usize;
        let ranges = self.word(p + 4) as usize;
        let dir = self.word(p + 5);
        let mut stream = None;
        for (i, slot) in out.iter_mut().enumerate() {
            let code = self.byte(meta * 4 + start + i);
            *slot = match code & 3 {
                0 => 0.0,
                1 => self.float(values + ranks.constants),
                _ => {
                    if stream.is_none() {
                        let segment = |s| self.read_desc(dir, s);
                        let pair = resolve_sample_pair(&self.header, segment, time)?;
                        let frames = [
                            Frame::new(segment(pair.seg0), pair.rank0),
                            Frame::new(segment(pair.seg1), pair.rank1),
                        ];
                        let offset = |f: Frame| {
                            (0..ranks.animated)
                                .map(|a| scalar_bits(f.format(self, a)))
                                .sum::<u32>()
                        };
                        let left = offset(frames[0]);
                        let right = if frames[0].desc.format_words_offset
                            == frames[1].desc.format_words_offset
                        {
                            left
                        } else {
                            offset(frames[1])
                        };
                        stream = Some((pair, frames, [left, right]));
                    }
                    let (pair, frames, offsets) = stream.as_mut().unwrap();
                    let step = match code >> 2 {
                        1 => true,
                        2 => {
                            self.word(frames[0].desc.prefix_words_offset as usize + ranks.mixed)
                                & (1 << pair.local_frame0)
                                != 0
                        }
                        _ => false,
                    };
                    let mut v = [0.0; 2];
                    for j in 0..2 {
                        let f = frames[j];
                        let width = f.format(self, ranks.animated);
                        if j == 0 || !step {
                            v[j] = f.component(
                                self,
                                Field {
                                    width,
                                    bit: offsets[j],
                                    slot: 2 * ranks.animated,
                                    components: 1,
                                    range: ranges + 2 * ranks.animated,
                                    axes: 1,
                                },
                                0,
                                0,
                            );
                        }
                        offsets[j] += scalar_bits(width);
                    }
                    if step {
                        v[0]
                    } else {
                        math::lerp_f32(v[0], v[1], pair.alpha)
                    }
                }
            };
            ranks.advance(code);
        }
        Ok(())
    }
}

fn scalar_bits(format: u8) -> u32 {
    format_byte_bits(format, false, 1, true).unwrap()
}
