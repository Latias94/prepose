//! Exact rational [`SampleTime`] / [`RootTime`] conversions and sparse `resident_mask` O(1) lookup.
//!
//! Frame indices and 16-bit sub-frame fractions (`alpha_u16`) avoid floating-point timeline
//! drift across long playback spans and ensure bit-identical interval selection on every target.

use crate::error::SampleError;
use crate::format::{ClipHeader, SegmentDesc, full_resident_mask};
use crate::types::{RootTime, SampleTime};

/// Resolved pair of physical segment/rank endpoints and exact interpolation alpha.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ResolvedSamplePair {
    /// Segment index of left endpoint.
    pub seg0: u32,
    /// Physical rank within `seg0` (`0..popcount(seg0.resident_mask)`).
    pub rank0: u32,
    /// Logical frame within `seg0`.
    pub local_frame0: u8,
    /// Segment index of right endpoint.
    pub seg1: u32,
    /// Physical rank within `seg1`.
    pub rank1: u32,
    /// Logical frame within `seg1`.
    pub local_frame1: u8,
    /// Exact `f32` interpolation factor in `[0.0, 1.0]`.
    pub alpha: f32,
    /// Physical interval span in logical frames (`>= 0`; `0` when single-sample or clamped end).
    pub frame_span: u32,
}

const UNIT: u128 = 1 << 16;

fn check_clock(header: &ClipHeader) -> Result<(), SampleError> {
    if header.logical_frames == 0 {
        Err(SampleError::EmptyClip)
    } else if header.sample_rate_num == 0 || header.sample_rate_den == 0 {
        Err(SampleError::InvalidTime)
    } else {
        Ok(())
    }
}

// Keep the cycle separate so a wrapped sample can use the full clock range even
// when the corresponding signed cycle would be unrepresentable in RootTime.
fn split(
    header: &ClipHeader,
    magnitude: u128,
    negative: bool,
    keep_cycle: bool,
) -> Result<RootTime, SampleError> {
    let period = u128::from(header.logical_frames) * UNIT;
    let (cycle, pos) = if header.is_loop_wrap() {
        let rem = magnitude % period;
        let carry = negative && rem != 0;
        let cycle = if keep_cycle {
            let cycles = (magnitude / period) as i128;
            let signed = if negative {
                -cycles - i128::from(carry)
            } else {
                cycles
            };
            i32::try_from(signed).map_err(|_| SampleError::InvalidTime)?
        } else {
            0
        };
        (cycle, if carry { period - rem } else { rem })
    } else {
        (
            0,
            if negative {
                0
            } else {
                magnitude.min(period - UNIT)
            },
        )
    };
    // Non-looping positions already clamp to zero for a one-frame clip.
    // A looping frame retains its fraction for the root seam.
    let time = SampleTime::new((pos >> 16) as u32, pos as u16);
    Ok(RootTime::new(cycle, time))
}

fn ticks(
    header: &ClipHeader,
    tick: i128,
    ticks_per_sec: u64,
    keep_cycle: bool,
) -> Result<RootTime, SampleError> {
    check_clock(header)?;
    if ticks_per_sec == 0 {
        return Err(SampleError::InvalidTime);
    }
    let num = tick
        .unsigned_abs()
        .checked_mul(u128::from(header.sample_rate_num) * UNIT)
        .ok_or(SampleError::InvalidTime)?;
    let den = u128::from(ticks_per_sec) * u128::from(header.sample_rate_den);
    let pos = if tick < 0 {
        num.div_ceil(den)
    } else {
        num / den
    };
    split(header, pos, tick < 0, keep_cycle)
}

/// Convert a fixed-tick clock using exact `u128` floor arithmetic.
pub fn sample_time_from_ticks(
    header: &ClipHeader,
    tick: u64,
    ticks_per_sec: u64,
) -> Result<SampleTime, SampleError> {
    Ok(ticks(header, tick.into(), ticks_per_sec, false)?.time)
}

/// Convert signed or unsigned ticks, retaining the signed loop cycle.
pub fn root_time_from_ticks(
    header: &ClipHeader,
    tick: impl Into<i128>,
    ticks_per_sec: u64,
) -> Result<RootTime, SampleError> {
    ticks(header, tick.into(), ticks_per_sec, true)
}

fn seconds_time(
    header: &ClipHeader,
    seconds: f64,
    keep_cycle: bool,
) -> Result<RootTime, SampleError> {
    check_clock(header)?;
    if !seconds.is_finite() {
        return Err(SampleError::InvalidTime);
    }
    let negative = seconds.is_sign_negative();
    let bits = seconds.to_bits();
    let exponent = ((bits >> 52) & 2047) as i32;
    // All subnormal seconds round to zero even at the maximum sample rate.
    if exponent == 0 || (negative && !header.is_loop_wrap()) {
        return Ok(RootTime::ZERO);
    }
    let significand = (bits & ((1 << 52) - 1)) | (1 << 52);
    let mut num = u128::from(significand) * u128::from(header.sample_rate_num);
    let mut den = u128::from(header.sample_rate_den);
    let shift = exponent - 1023 - 52 + 16;
    if shift < 0 {
        // The numerator has at most 85 bits, so larger divisors round to zero.
        if -shift > 85 {
            return Ok(RootTime::ZERO);
        }
        den <<= -shift;
    } else if shift as u32 <= num.leading_zeros() {
        num <<= shift;
    } else if !header.is_loop_wrap() {
        return split(header, u128::MAX, false, keep_cycle);
    } else if keep_cycle {
        return Err(SampleError::InvalidTime);
    } else {
        // Reduce before shifting for very large finite binary64 clocks.
        let modulus = den * u128::from(header.logical_frames) * UNIT;
        num %= modulus;
        for _ in 0..shift {
            num = (num * 2) % modulus;
        }
    }
    // Round the fractional position to nearest, carrying ties to the next tick.
    let twice = 2 * (num % den);
    let rounded = num / den + u128::from(twice > den || (twice == den && !negative));
    split(header, rounded, negative, keep_cycle)
}

/// Convert seconds with nearest-with-carry rounding to 1/65536 of a frame.
pub fn sample_time_from_seconds_f64(
    header: &ClipHeader,
    seconds: f64,
) -> Result<SampleTime, SampleError> {
    Ok(seconds_time(header, seconds, false)?.time)
}

/// Convert seconds, returning `InvalidTime` when the cycle cannot fit in `i32`.
pub fn root_time_from_seconds_f64(
    header: &ClipHeader,
    seconds: f64,
) -> Result<RootTime, SampleError> {
    seconds_time(header, seconds, true)
}

pub(crate) fn normalize_time(h: &ClipHeader, time: SampleTime) -> Result<SampleTime, SampleError> {
    match h.logical_frames {
        0 => Err(SampleError::EmptyClip),
        n if h.is_loop_wrap() => Ok(SampleTime::new(time.frame % n, time.fraction)),
        n => Ok(time.min(SampleTime::new(n - 1, 0))),
    }
}

pub(crate) fn resolve_sample_pair(
    h: &ClipHeader,
    segment: impl Fn(u32) -> SegmentDesc,
    time: SampleTime,
) -> Result<ResolvedSamplePair, SampleError> {
    let time = normalize_time(h, time)?;
    let seg0 = time.frame >> h.segment_shift;
    let local = (time.frame & (h.segment_capacity() - 1)) as u8;
    let mask = segment(seg0).resident_mask;
    let left = mask & full_resident_mask(local + 1);
    let right = mask ^ left;
    let f0 = 31 - left.leading_zeros() as u8;
    let rank0 = left.count_ones() - 1;
    let (seg1, rank1, f1, span) = if right != 0 {
        let f1 = right.trailing_zeros() as u8;
        (seg0, rank0 + 1, f1, u32::from(f1 - f0))
    } else if h.logical_frames == 1 || (!h.is_loop_wrap() && time.frame == h.logical_frames - 1) {
        (seg0, rank0, f0, 0)
    } else {
        ((seg0 + 1) % h.segment_count, 0, 0, 1)
    };
    let numerator = u32::from(local - f0) * 65536 + u32::from(time.fraction);
    let alpha = if span == 0 {
        0.0
    } else {
        numerator as f32 / (span as f32 * 65536.0)
    };
    Ok(ResolvedSamplePair {
        seg0,
        rank0,
        local_frame0: f0,
        seg1,
        rank1,
        local_frame1: f1,
        alpha,
        frame_span: span,
    })
}
