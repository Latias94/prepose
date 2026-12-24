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
    (0..src.times()).all(|t| {
        let reference = error_metric::fk(src, |j| error_metric::reference(&src.bones[j], t));
        let projected = error_metric::fk(src, |j| {
            let mut x = error_metric::reference(&src.bones[j], t);
            x.scale = Vec3::splat(x.scale.x);
            x
        });
        src.bones
            .iter()
            .enumerate()
            .all(|(j, b)| error_metric::error(reference[j], projected[j], b.shell) <= b.tolerance)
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
            let allow_default = k != S || !b.scale_default_floored;
            if allow_default && tr.values.iter().all(|&v| v == default) {
                continue;
            }
            let (mut stored, axis, mut decoded) = quantize::constant(&tr.values, k);
            if k == S && tr.k == 1 {
                stored = [stored[0], stored[0], stored[0], 0.];
                decoded = stored;
            }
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
                            .ratio(true, |t| replace(local[t], k, value))
                            > 1.)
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
struct Rate {
    width: u8,
    bits: u32,
    values: Vec<Value>,
}
fn rates(
    src: &SourceClip,
    tr: &Track,
    j: usize,
    i: usize,
    pairs: &[(usize, usize, f32)],
    exact: bool,
) -> Vec<Rate> {
    let b = &src.bones[j];
    let k = tr.kind;
    if tr.class != Class::Animated {
        let v = if tr.class == Class::Default {
            channel(b.raw_default, k)
        } else if k == R {
            math::quat_reconstruct_dropped([tr.stored[0], tr.stored[1], tr.stored[2]], tr.axis)
                .to_array()
        } else {
            tr.stored
        };
        return vec![Rate {
            width: 0,
            bits: 0,
            values: vec![v; pairs.len()],
        }];
    }
    let segment = tr.segment(src, i);
    let mut out = vec![];
    for width in segment.widths() {
        if exact && width != if k == R { WIDTH_QUAT_F32 } else { WIDTH_RAW } {
            continue;
        }
        let (encoded, decoded) = segment.encode(width);
        let values: Vec<_> = pairs
            .iter()
            .map(|&(l, r, a)| {
                if b.step[k] {
                    decoded[l]
                } else {
                    interpolate(decoded[l], decoded[r], a, k == R)
                }
            })
            .collect();
        if !exact
            && k == S
            && !values
                .iter()
                .step_by(2)
                .zip(&tr.values[src.span(i)])
                .all(|(&v, &orig)| scale_ok(v, orig, src.config.scale_floor))
        {
            continue;
        }
        out.push(Rate {
            width,
            bits: encoded.bits,
            values,
        });
    }
    out
}
fn select(
    candidates: &[Vec<Rate>; 3],
    target: f64,
    mut measure: impl FnMut([usize; 3]) -> f64,
) -> Option<[usize; 3]> {
    let mut idx = [0; 3];
    let mut rho = measure(idx);
    while rho > target {
        let mut best = None;
        for k in [R, T, S] {
            let mut trial = idx;
            for next in idx[k] + 1..candidates[k].len() {
                trial[k] = next;
                let error = measure(trial);
                if error < rho {
                    let bits = candidates[k][next].bits - candidates[k][idx[k]].bits;
                    let gain = (rho - error) / bits as f64;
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
            idx = core::array::from_fn(|k| candidates[k].len() - 1);
            if measure(idx) > 1. {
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
            if measure(trial) > target {
                break;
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
    let mut mask = full_resident_mask(n as u8);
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
    let mut uniform_scale = true;
    let mut data: Vec<_> = (0..tracks.len()).map(|_| None).collect();
    for j in (0..count).rev() {
        let mut options: [Vec<Rate>; 3] = core::array::from_fn(|k| {
            rates(
                src,
                &tracks[k * count + j],
                j,
                i,
                &pairs,
                search == Search::Raw,
            )
        });
        let choice = if options.iter().any(Vec::is_empty) {
            None
        } else if search == Search::Raw || options.iter().all(|v| v.len() == 1) {
            Some([0; 3])
        } else {
            // Leave headroom for accumulated f32 rounding on joint chains.
            let b = &src.bones[j];
            let target = if b.parent.is_some() || !b.children.is_empty() {
                0.9
            } else {
                1.
            };
            let mut cache = grid.cache(j);
            select(&options, target, |idx| {
                cache.ratio(false, |t| {
                    transform(core::array::from_fn(|k| options[k][idx[k]].values[t]))
                })
            })
        };
        let Some(idx) = choice else {
            let retry = if mask != full_resident_mask(n as u8) {
                Search::Full
            } else {
                Search::Raw
            };
            drop(grid);
            drop(data);
            return segment(src, tracks, i, retry, raw_scalars);
        };
        let chosen: [Rate; 3] = core::array::from_fn(|k| options[k].swap_remove(idx[k]));
        uniform_scale &= chosen[S]
            .values
            .iter()
            .step_by(2)
            .all(|v| v[0] == v[1] && v[1] == v[2]);
        for (t, x) in grid.locals[j].iter_mut().enumerate() {
            *x = transform(core::array::from_fn(|k| chosen[k].values[t]));
        }
        for k in [R, T, S] {
            let id = k * count + j;
            let tr = &tracks[id];
            if tr.class == Class::Animated {
                data[id] = Some(tr.segment(src, i).encode(chosen[k].width).0);
            }
        }
    }
    for (s, curve) in src.scalars.iter().enumerate() {
        let id = 3 * count + s;
        let tr = &tracks[id];
        if tr.class != Class::Animated {
            continue;
        }
        let segment = tr.segment(src, i);
        for w in segment.widths() {
            if raw_scalars && w != WIDTH_RAW {
                continue;
            }
            let (enc, values) = segment.encode(w);
            if w == WIDTH_RAW
                || values
                    .iter()
                    .zip(&curve.values[span.clone()])
                    .all(|(v, &x)| (v[0] as f64 - x as f64).abs() <= curve.tolerance)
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

pub(crate) fn recover_segments(
    src: &SourceClip,
    plan: &mut Plan,
    failed: &[bool],
    full_only: bool,
) {
    for (i, &retry) in failed.iter().enumerate() {
        if retry
            && (!full_only || plan.segments[i].mask != full_resident_mask(src.span(i).len() as u8))
        {
            let search = if full_only { Search::Full } else { Search::Raw };
            plan.segments[i] = segment(src, &plan.tracks, i, search, false);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rate_search_skips_plateaus_and_reclaims_redundant_bits() {
        let rate = |bits| Rate {
            width: 0,
            bits,
            values: vec![],
        };
        let candidates = [
            vec![rate(0), rate(3)],
            vec![rate(0), rate(3), rate(6)],
            vec![rate(0)],
        ];
        // Only T at the second higher width makes progress. Never buy a zero-gain R step.
        let mut trials = Vec::new();
        let chosen = select(&candidates, 1., |idx| {
            trials.push(idx);
            if idx[T] == 2 { 0.95 } else { 2. }
        });
        assert_eq!(chosen, Some([0, 2, 0]));
        assert!(!trials.contains(&[1, 1, 0]));
        // R has the best initial gain per bit, but T alone suffices eventually.
        let chosen = select(&candidates, 1., |[r, t, _]| {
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
