//! Global folding followed by independent, index-ordered segment searches.
use super::*;
use error_metric::{Grid, intervals};
use prepose::format::{SubTrackClass as Class, WIDTH_QUAT_F32, WIDTH_RAW, full_resident_mask};
use quantize::{Encoded, Track};

pub(crate) struct Plan {
    pub tracks: Vec<Track>,
    pub segments: Vec<Block>,
}
pub(crate) struct Block {
    pub mask: u32,
    pub uniform_scale: bool,
    pub data: Vec<Option<Encoded>>,
}

// A shared component is legal only if the complete projected pose fits every
// shell. Keep the original three-component source for the final measurement.
fn can_project_scales(src: &SourceClip) -> bool {
    if src.bones.iter().any(|b| {
        b.samples.iter().any(|x| {
            let s = x.scale;
            s.x.is_sign_negative() != s.y.is_sign_negative()
                || s.y.is_sign_negative() != s.z.is_sign_negative()
                || (s.max_element() as f64 - s.min_element() as f64) * b.shell > b.tolerance
        })
    }) {
        return false;
    }
    let mut reference = Vec::with_capacity(src.bones.len());
    let mut projected = Vec::with_capacity(src.bones.len());
    (0..src.times()).all(|t| {
        src.weights().iter().all(|&weight| {
            let probe = error_metric::Probe::new(src, t, weight);
            probe.forward(&mut reference, |j| {
                error_metric::reference(&src.bones[j], t)
            });
            probe.forward(&mut projected, |j| {
                let mut x = error_metric::reference(&src.bones[j], t);
                x.scale = Vec3::splat(x.scale.x);
                x
            });
            src.bones.iter().enumerate().all(|(j, b)| {
                error_metric::error(reference[j].shell, projected[j].shell, b.shell) <= b.tolerance
            })
        })
    })
}
fn tracks(src: &SourceClip, exact: bool) -> Vec<Track> {
    let uniform = src.uniform || (!exact && can_project_scales(src));
    let mut tracks = Vec::new();
    for kind in [R, T, S] {
        for b in &src.bones {
            let k = if kind == S && uniform { 1 } else { 3 };
            tracks.push(Track::new(
                kind,
                k,
                b.samples.iter().map(|&x| channel(x, kind)).collect(),
            ));
        }
    }
    for curve in &src.scalars {
        tracks.push(Track::new(
            SCALAR,
            1,
            curve.values.iter().map(|&v| [v, 0., 0., 0.]).collect(),
        ));
    }
    tracks
}
fn replace(x: Transform, k: usize, v: Value) -> Transform {
    match k {
        R => Transform {
            rotation: Quat::from_array(v),
            ..x
        },
        T => Transform {
            translation: Vec3::from_slice(&v),
            ..x
        },
        _ => Transform {
            scale: Vec3::from_slice(&v),
            ..x
        },
    }
}
fn scale_ok(v: Value, original: Value, min: f32) -> bool {
    error_metric::scale_ok(Vec3::from_slice(&v), Vec3::from_slice(&original), min)
}
fn fold(src: &SourceClip, tracks: &mut [Track], exact: bool, raw_scalars: bool) {
    if src.n == 0 {
        return;
    }
    let count = src.bones.len();
    let mut grid = Grid::new(src, 0..src.times());
    for j in (0..count).rev() {
        let b = &src.bones[j];
        let mut local = grid.locals[j].clone();
        let mut cache = None;
        for k in [R, T, S] {
            let tr = &mut tracks[k * count + j];
            let default = channel(b.raw_default, k);
            let allow_default = match k {
                R => b.raw_default.rotation == b.default.rotation,
                S => !b.scale_default_floored,
                _ => true,
            };
            if allow_default && tr.values.iter().all(|&v| v == default) {
                continue;
            }
            let (mut stored, axis, mut decoded) = quantize::constant(&tr.values, k);
            if k == S && tr.k == 1 {
                stored = [stored[0], stored[0], stored[0], 0.];
                decoded = stored;
            }
            // A lossy fold is shared by all segments. Reserve headroom for the
            // later rotation search along the chain, especially for jittery
            // translations. Constant vectors still have an exact stored form.
            let limit =
                if b.parent.is_some() && (k == R || tr.values.iter().any(|&v| v != tr.values[0])) {
                    0.25
                } else {
                    1.
                };
            let mut found = false;
            for (class, value) in [(Class::Default, default), (Class::Constant, decoded)] {
                if class == Class::Default && !allow_default {
                    continue;
                }
                if k == S
                    && !tr
                        .values
                        .iter()
                        .all(|&v| scale_ok(value, v, src.config.scale_floor))
                {
                    continue;
                }
                let same = tr.values.iter().all(|&v| v == value);
                if !same
                    && (exact
                        || cache
                            .get_or_insert_with(|| grid.cache(j))
                            .ratio_capped(limit, |t| replace(local[t], k, value))
                            > limit)
                {
                    continue;
                }
                tr.class = class;
                tr.stored = stored;
                tr.axis = axis;
                for x in &mut local {
                    *x = replace(*x, k, value);
                }
                found = true;
                break;
            }
            if !found {
                tr.animate(src)
            }
        }
        grid.locals[j] = local;
    }
    for (tr, c) in tracks[3 * count..].iter_mut().zip(&src.scalars) {
        let tol = if raw_scalars { 0. } else { c.tolerance };
        let (mid, _, _) = quantize::constant(&tr.values, SCALAR);
        if c.values.iter().all(|&x| (x as f64).abs() <= tol) {
            continue;
        }
        if c.values
            .iter()
            .all(|&x| (x as f64 - mid[0] as f64).abs() <= tol)
        {
            tr.stored = mid;
            tr.class = Class::Constant;
        } else {
            tr.animate(src)
        }
    }
}

fn fixed_value(tr: &Track, default: Transform) -> Value {
    if tr.class == Class::Default {
        channel(default, tr.kind)
    } else if tr.kind == R {
        math::quat_reconstruct_dropped([tr.stored[0], tr.stored[1], tr.stored[2]], tr.axis)
            .to_array()
    } else {
        tr.stored
    }
}

#[derive(Default)]
struct Probe {
    encoded: Encoded,
    values: Vec<Value>,
    valid: Option<bool>,
}
#[derive(Default)]
struct LazyChannel<'a> {
    segment: Option<quantize::Segment<'a>>,
    widths: Vec<u8>,
    probes: Vec<Probe>,
    decoded: Vec<Value>,
}
impl<'a> LazyChannel<'a> {
    fn reset(
        &mut self,
        src: &SourceClip,
        tr: &'a Track,
        j: usize,
        i: usize,
        times: usize,
        bits: &mut Vec<u32>,
    ) {
        self.widths.clear();
        bits.clear();
        for probe in &mut self.probes {
            probe.valid = None;
        }
        if tr.class == Class::Animated {
            let segment = tr.segment(src, i);
            self.widths.extend(segment.widths());
            bits.extend(self.widths.iter().map(|&w| segment.bits(w)));
            self.segment = Some(segment);
        } else {
            self.segment = None;
            bits.push(0);
            let value = fixed_value(tr, src.bones[j].raw_default);
            if self.probes.is_empty() {
                self.probes.push(Probe::default());
            }
            let probe = &mut self.probes[0];
            probe.values.clear();
            probe.values.resize(times, value);
            probe.valid = Some(true);
        }
    }
    fn probe(
        &mut self,
        idx: usize,
        k: usize,
        step: bool,
        pairs: &[(usize, usize, f32)],
        original: &[Transform],
        floor: f32,
    ) -> &mut Probe {
        if self.probes.len() <= idx {
            self.probes.resize_with(idx + 1, Probe::default);
        }
        let probe = &mut self.probes[idx];
        if probe.valid.is_none() {
            let segment = self.segment.as_ref().unwrap();
            segment.encode_into(self.widths[idx], &mut probe.encoded, &mut self.decoded);
            probe.values.clear();
            probe.values.extend(pairs.iter().map(|&(l, r, a)| {
                if step {
                    self.decoded[l]
                } else {
                    interpolate(self.decoded[l], self.decoded[r], a, k == R)
                }
            }));
            probe.valid =
                Some(
                    k != S
                        || probe.values.iter().step_by(2).zip(original).all(|(v, x)| {
                            error_metric::scale_ok(Vec3::from_slice(v), x.scale, floor)
                        }),
                );
        }
        probe
    }
}

fn probes<'a>(
    channels: &'a mut [LazyChannel; 3],
    idx: [usize; 3],
    step: [bool; 3],
    pairs: &[(usize, usize, f32)],
    original: &[Transform],
    floor: f32,
) -> [&'a mut Probe; 3] {
    let [r, t, s] = channels;
    [
        r.probe(idx[R], R, step[R], pairs, original, floor),
        t.probe(idx[T], T, step[T], pairs, original, floor),
        s.probe(idx[S], S, step[S], pairs, original, floor),
    ]
}

// The failed neighbor of the binary boundary was already probed. Look one
// step farther, or scan a wider window for near misses where quantization
// can cancel a descendant's error. Never repeat a probe in this search.
fn first_fit(last: usize, target: f64, mut measure: impl FnMut(usize) -> f64) -> Option<usize> {
    let mut lo = 0;
    let mut hi = last + 1;
    let mut visited = 0u32;
    let mut near = false;
    while lo < hi {
        let mid = (lo + hi) / 2;
        visited |= 1 << mid;
        let ratio = measure(mid);
        if ratio <= target {
            hi = mid;
        } else {
            near = ratio <= target * 1.25;
            lo = mid + 1;
        }
    }
    let reclaim = if near { 10 } else { 2 };
    for w in hi.saturating_sub(reclaim)..hi.saturating_sub(1) {
        if visited & (1 << w) == 0 && measure(w) <= target {
            return Some(w);
        }
    }
    (hi <= last).then_some(hi)
}
fn select(
    bits: &[Vec<u32>; 3],
    target: f64,
    mut measure: impl FnMut([usize; 3], f64) -> f64,
) -> Option<[usize; 3]> {
    let high = bits.each_ref().map(|b| b.len() - 1);
    let single = high.iter().filter(|&&h| h != 0).count() == 1;
    let mut idx = high;
    for k in [R, T, S] {
        if high[k] == 0 {
            continue;
        }
        // With other channels at full precision this estimates a starting
        // point, not a strict bound: channel errors can partially cancel.
        let fit = first_fit(high[k], target, |w| {
            let mut trial = high;
            trial[k] = w;
            measure(trial, target)
        });
        idx[k] = fit.unwrap_or(high[k]);
        if single {
            return (fit.is_some() || measure(idx, 1.) <= 1.).then_some(idx);
        }
    }
    // Scale changes the reach of an entire subtree. Allow extra room for
    // coupling there and at the transition from quantized to raw values.
    if high[S] != 0 || (0..3).any(|k| high[k] > 0 && idx[k] + 1 >= high[k]) {
        idx = idx.map(|w| w.saturating_sub(4));
    }
    let mut rho = measure(idx, f64::INFINITY);
    while rho > target {
        let mut best = None;
        for k in [R, T, S] {
            let mut trial = idx;
            for next in idx[k] + 1..=high[k] {
                trial[k] = next;
                let error = measure(trial, rho);
                if error < rho {
                    let cost = bits[k][next] - bits[k][idx[k]];
                    let gain = (rho - error) / cost as f64;
                    if best.is_none_or(|(score, _, _)| gain > score) {
                        best = Some((gain, trial, error));
                    }
                    break;
                }
            }
        }
        let Some((_, trial, error)) = best else {
            if rho <= 1. {
                break;
            }
            // Equal worst probes can block every single-channel improvement.
            idx = high;
            if measure(idx, 1.) > 1. {
                return None;
            }
            break;
        };
        idx = trial;
        rho = error;
    }
    for k in [S, T, R] {
        for lower in (0..idx[k]).rev() {
            let mut trial = idx;
            trial[k] = lower;
            if measure(trial, target) > target {
                if idx[k] - lower >= 4 {
                    break;
                }
                continue;
            }
            idx = trial;
        }
    }
    Some(idx)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Search {
    Strip,
    Full,
    Raw,
}
// Parents precede children. Mark a shared prefix just once, then consume
// the sorted indices in reverse order when re-running the rate search.
fn affected_chains(src: &SourceClip, failed: &[usize], stop: Option<usize>) -> Vec<usize> {
    let mut marked = vec![false; src.bones.len()];
    let mut affected = Vec::new();
    for &d in failed {
        let mut next = Some(d);
        while let Some(j) = next {
            if marked[j] {
                break;
            }
            marked[j] = true;
            affected.push(j);
            if Some(j) == stop {
                break;
            }
            next = src.bones[j].parent;
        }
    }
    affected.sort_unstable();
    affected
}

fn segment(
    src: &SourceClip,
    tracks: &[Track],
    i: usize,
    search: Search,
    raw_scalars: bool,
) -> Block {
    let span = src.span(i);
    let n = span.len();
    let count = src.bones.len();
    let full = full_resident_mask(n as u8);
    let mut mask = full;
    let mut grid = Grid::new(src, 2 * span.start..2 * span.end - 1);
    if search == Search::Strip
        && src.config.enable_frame_stripping
        && tracks[..3 * count]
            .iter()
            .any(|tr| tr.class == Class::Animated)
    {
        for f in 1..n - 1 {
            let candidate = mask & !(1 << f);
            if grid.strip_ok(span.start, candidate, n) {
                mask = candidate;
            }
        }
    }
    let pairs = intervals(n, mask);
    let mut data: Vec<_> = (0..tracks.len()).map(|_| None).collect();
    let mut channels: [LazyChannel; 3] = Default::default();
    let mut bits: [Vec<u32>; 3] = Default::default();
    let mut pending: Vec<_> = (0..count).collect();
    let mut level = vec![0; count];
    const TARGETS: [f64; 3] = [0.9, 0.45, 0.15];
    while let Some(j) = pending.pop() {
        let b = &src.bones[j];
        let original = &b.samples[span.clone()];
        for k in [R, T, S] {
            channels[k].reset(src, &tracks[k * count + j], j, i, pairs.len(), &mut bits[k]);
        }
        let high = bits.each_ref().map(|v| v.len() - 1);
        let raw = search == Search::Raw || level[j] == TARGETS.len();
        let idx = if raw || high == [0; 3] {
            high
        } else {
            let target = if level[j] == 0 && b.parent.is_none() && b.children.is_empty() {
                1.
            } else {
                TARGETS[level[j]]
            };
            // The additive half-weight probe must compare against the source,
            // even when this joint was already encoded on an earlier attempt.
            if level[j] != 0 && src.raw.additive_mode != AdditiveMode::None {
                for (t, x) in grid.locals[j].iter_mut().enumerate() {
                    *x = error_metric::reference(b, 2 * span.start + t);
                }
            }
            let mut cache = grid.cache(j);
            let choice = select(&bits, target, |idx, cap| {
                let probes = probes(
                    &mut channels,
                    idx,
                    b.step,
                    &pairs,
                    original,
                    src.config.scale_floor,
                );
                if probes[S].valid != Some(true) {
                    return f64::INFINITY;
                }
                cache.ratio_capped(cap, |t| {
                    transform(core::array::from_fn(|k| probes[k].values[t]))
                })
            });
            if let Some(idx) = choice {
                idx
            } else {
                if mask != full {
                    drop(grid);
                    drop(data);
                    return segment(src, tracks, i, Search::Full, raw_scalars);
                }
                let failed = cache.offenders(|t| {
                    transform(core::array::from_fn(|k| {
                        channels[k].probes[high[k]].values[t]
                    }))
                });
                if failed.is_empty() {
                    return segment(src, tracks, i, Search::Raw, raw_scalars);
                }
                // Every retry advances at least j. The last level commits raw
                // channels on this chain and leaves final judgment to certify.
                for k in affected_chains(src, &failed, Some(j)) {
                    level[k] = (level[k] + 1).min(TARGETS.len());
                    pending.push(k);
                }
                continue;
            }
        };
        let probes = probes(
            &mut channels,
            idx,
            b.step,
            &pairs,
            original,
            src.config.scale_floor,
        );
        for (t, x) in grid.locals[j].iter_mut().enumerate() {
            *x = transform(core::array::from_fn(|k| probes[k].values[t]));
        }
        for (k, probe) in probes.into_iter().enumerate() {
            let id = k * count + j;
            if tracks[id].class == Class::Animated {
                data[id] = Some(core::mem::take(&mut probe.encoded));
            }
        }
    }
    let uniform_scale = grid.locals.iter().all(|xs| {
        xs.iter()
            .step_by(2)
            .all(|x| x.scale.x == x.scale.y && x.scale.y == x.scale.z)
    });
    let mut values = Vec::new();
    for (s, curve) in src.scalars.iter().enumerate() {
        let id = 3 * count + s;
        let tr = &tracks[id];
        if tr.class != Class::Animated {
            continue;
        }
        let segment = tr.segment(src, i);
        let mut enc = Encoded::default();
        let orig = &curve.values[span.clone()];
        let fits = |a: f32, b: f32| (f64::from(a) - f64::from(b)).abs() <= curve.tolerance;
        for w in segment.widths() {
            if raw_scalars && w != WIDTH_RAW {
                continue;
            }
            segment.encode_into(w, &mut enc, &mut values);
            if w == WIDTH_RAW
                || values.iter().enumerate().all(|(f, v)| {
                    fits(v[0], orig[f])
                        && (f + 1 == n
                            || curve.step[span.start + f]
                            || fits(
                                math::lerp_f32(v[0], values[f + 1][0], 0.5),
                                math::lerp_f32(orig[f], orig[f + 1], 0.5),
                            ))
                })
            {
                data[id] = Some(enc);
                break;
            }
        }
    }
    Block {
        mask,
        uniform_scale,
        data,
    }
}
fn build(src: &SourceClip, exact: bool, raw_scalars: bool, parallel: bool) -> Plan {
    let mut tracks = tracks(src, exact);
    fold(src, &mut tracks, exact, raw_scalars);
    let search = if exact { Search::Raw } else { Search::Strip };
    let encode = |i| segment(src, &tracks, i, search, raw_scalars);
    let indices = 0..src.segments();
    #[cfg(feature = "rayon")]
    if parallel && indices.len() > 1 {
        use rayon::prelude::*;
        let segments = indices.into_par_iter().map(encode).collect();
        return Plan { tracks, segments };
    }
    #[cfg(not(feature = "rayon"))]
    let _ = parallel;
    let segments = indices.map(encode).collect();
    Plan { tracks, segments }
}
pub(crate) fn optimize(src: &SourceClip) -> Plan {
    build(src, false, false, true)
}
pub(crate) fn recover_all(src: &SourceClip, raw_scalars: bool) -> Plan {
    build(src, true, raw_scalars, true)
}
#[cfg(test)]
pub(crate) fn serial(src: &SourceClip) -> Plan {
    build(src, false, false, false)
}

pub(crate) enum Recovery {
    Full,
    Chains,
    Folds,
    Raw,
}

fn store_raw(
    src: &SourceClip,
    tr: &Track,
    i: usize,
    block: &mut Block,
    id: usize,
    values: &mut Vec<Value>,
) {
    let w = if tr.kind == R {
        WIDTH_QUAT_F32
    } else {
        WIDTH_RAW
    };
    let enc = block.data[id].get_or_insert_default();
    tr.segment(src, i).encode_into(w, enc, values);
    if tr.kind == S {
        block.uniform_scale &= values.iter().all(|v| v[0] == v[1] && v[1] == v[2]);
    }
}

pub(crate) fn recover_scalars(src: &SourceClip, plan: &mut Plan) {
    let mut values = Vec::new();
    for (id, tr) in plan.tracks.iter().enumerate().skip(3 * src.bones.len()) {
        if tr.class == Class::Animated {
            for (i, block) in plan.segments.iter_mut().enumerate() {
                store_raw(src, tr, i, block, id, &mut values);
            }
        }
    }
}

pub(crate) fn recover_segments(
    src: &SourceClip,
    plan: &mut Plan,
    failed: &[Vec<usize>],
    recovery: Recovery,
    raw_scalars: bool,
) -> bool {
    let mut changed = false;
    let count = src.bones.len();
    let mut values = Vec::new();
    for (i, joints) in failed.iter().enumerate() {
        if joints.is_empty() {
            continue;
        }
        match recovery {
            Recovery::Full => {
                if plan.segments[i].mask != full_resident_mask(src.span(i).len() as u8) {
                    plan.segments[i] = segment(src, &plan.tracks, i, Search::Full, raw_scalars);
                    changed = true;
                }
            }
            Recovery::Chains | Recovery::Folds => {
                for j in affected_chains(src, joints, None) {
                    for k in [R, T, S] {
                        let id = k * count + j;
                        let tr = &mut plan.tracks[id];
                        if matches!(recovery, Recovery::Chains) {
                            if tr.class == Class::Animated {
                                store_raw(src, tr, i, &mut plan.segments[i], id, &mut values);
                                changed = true;
                            }
                        } else if tr.class != Class::Animated {
                            // Track classification is clip-wide. If f32 FK rejected
                            // a fold, release only that channel across all segments.
                            let v = fixed_value(tr, src.bones[j].raw_default);
                            if tr.values.iter().any(|&x| x != v) {
                                tr.animate(src);
                                for (index, block) in plan.segments.iter_mut().enumerate() {
                                    store_raw(src, tr, index, block, id, &mut values);
                                }
                                changed = true;
                            }
                        }
                    }
                }
            }
            Recovery::Raw => {
                plan.segments[i] = segment(src, &plan.tracks, i, Search::Raw, raw_scalars);
                changed = true;
            }
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_channel_reclaims_a_non_monotonic_dip_without_duplicate_probes() {
        let mut seen = [false; 26];
        let chosen = select(
            &[(0..26).collect(), vec![0], vec![0]],
            0.9,
            |[w, _, _], cap| {
                assert_eq!(cap, 0.9);
                assert!(!seen[w]);
                seen[w] = true;
                if w == 11 || w >= 15 { 0.8 } else { 0.95 }
            },
        );
        assert_eq!(chosen, Some([11, 0, 0]));
        assert!(seen.into_iter().filter(|&x| x).count() < 15);
    }

    #[test]
    fn rate_search_skips_plateaus_and_reclaims_redundant_bits() {
        let candidates = [vec![0, 3], vec![0, 3, 6], vec![0]];
        // Only T at the second higher width makes progress. Never buy a zero-gain R step.
        let chosen = select(
            &candidates,
            1.,
            |idx, _| {
                if idx[T] == 2 { 0.95 } else { 2. }
            },
        );
        assert_eq!(chosen, Some([0, 2, 0]));

        // R has the best initial gain per bit, but T alone suffices eventually.
        let chosen = select(&candidates, 1., |[r, t, _], _| {
            if t == 2 {
                0.8
            } else if r == 1 {
                1.1
            } else {
                2.
            }
        });
        assert_eq!(chosen, Some([0, 2, 0]));
    }
}
