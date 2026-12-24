use super::*;
use error_metric::Point;
use glam::Affine3A;
use prepose::SampleTime;
use prepose::format::tlv_tag;

type Sphere = (Point, f64);

/// Resolve the full packed clip before computing any inter-segment interval.
/// The sampled envelope includes quarter-frame probes and a sagitta margin.
/// It is not an analytical interval bound for arbitrary transform hierarchies.
pub(crate) fn fill_bounds(src: &SourceClip, bytes: &mut [u8]) -> Result<()> {
    fill_combined_bounds(src, bytes, None)
}

pub(crate) fn fill_combined_bounds(
    src: &SourceClip,
    bytes: &mut [u8],
    dense: Option<prepose::ClipView<'_>>,
) -> Result<()> {
    let clip = verify::parse(src, bytes, false)?;
    let (offset, _) = clip
        .find_tlv(tlv_tag::BNDS)
        .ok_or(CookError::Verification)?;
    let mut bounds = vec![[0.; 4]; src.segments()];
    measure_bounds(src, &clip, &mut bounds)?;
    if let Some(dense) = dense {
        for (i, hot) in bounds.iter_mut().enumerate() {
            let full = dense
                .segment_bounds(i as u32)
                .ok_or(CookError::Verification)?;
            let center = Point::from(Vec3::from_slice(hot));
            let other = Point::from(full.center);
            let distance = (center - other).norm();
            if distance + f64::from(full.radius) <= f64::from(hot[3]) {
                continue;
            }
            if distance + f64::from(hot[3]) <= f64::from(full.radius) {
                *hot = full.center.extend(full.radius).to_array();
            } else {
                *hot = enclose(&[
                    (center, f64::from(hot[3]), 0.),
                    (other, f64::from(full.radius), 0.),
                ])?;
            }
        }
    }
    for (dst, value) in bytes[4 * offset..]
        .chunks_exact_mut(4)
        .zip(bounds.into_iter().flatten())
    {
        dst.copy_from_slice(&value.to_le_bytes());
    }
    Ok(())
}

fn measure_bounds(
    src: &SourceClip,
    clip: &prepose::ClipView,
    bounds: &mut [[f32; 4]],
) -> Result<()> {
    #[cfg(feature = "rayon")]
    if bounds.len() > 1 && rayon::current_num_threads() > 1 {
        use rayon::prelude::*;
        let chunk = bounds.len().div_ceil(rayon::current_num_threads());
        return bounds
            .par_chunks_mut(chunk)
            .enumerate()
            .try_for_each(|(i, out)| measure_chunk(src, clip, i * chunk, out));
    }
    measure_chunk(src, clip, 0, bounds)
}

fn measure_chunk(
    src: &SourceClip,
    clip: &prepose::ClipView,
    first: usize,
    bounds: &mut [[f32; 4]],
) -> Result<()> {
    let mut runtime = verify::Runtime::new(src);
    let mut models = vec![Affine3A::IDENTITY; src.bones.len()];
    let mut probe = |t: usize, out: &mut Vec<Sphere>| -> Result<()> {
        runtime.sample(
            clip,
            SampleTime::new((t / 4) as u32, ((t % 4) * 16384) as u16),
        )?;
        let t = if src.closing.is_some() {
            t
        } else if src.raw.looping && src.n > 1 {
            t % (4 * src.n)
        } else {
            t.min(4 * (src.n - 1))
        };
        out.clear();
        for &weight in src.weights() {
            runtime.decoded_models(src, t, weight, &mut models)?;
            for (b, &m) in src.bones.iter().zip(&models) {
                if !m.is_finite() {
                    return Err(CookError::Overflow);
                }
                out.push(error_metric::extent(m.into(), b.radius));
            }
        }
        Ok(())
    };

    let mut probes: [Vec<Sphere>; 5] = Default::default();
    probe(4 * src.span(first).start, &mut probes[0])?;
    let mut spheres = Vec::new();
    let mut quarters = Vec::new();
    let mut source = Vec::with_capacity(src.bones.len());
    for (i, bound) in bounds.iter_mut().enumerate() {
        spheres.clear();
        quarters.clear();
        for frame in src.span(first + i) {
            // Keep the original source shells even when a fold moves the entire clip.
            for &weight in src.weights() {
                error_metric::Probe::new(src, frame * 2, weight)
                    .forward(&mut source, |j| src.bones[j].samples[frame]);
                for (b, map) in src.bones.iter().zip(&source) {
                    let m = map.shell;
                    let (p, r) = error_metric::extent(m, b.radius);
                    if !m.is_finite() || !r.is_finite() {
                        return Err(CookError::Overflow);
                    }
                    spheres.push((p, r, 0.));
                }
            }
            // Runtime time normalization handles the wrap or clamped last interval.
            for (quarter, out) in probes.iter_mut().enumerate().skip(1) {
                probe(4 * frame + quarter, out)?;
            }
            for j in 0..probes[0].len() {
                let chord = (probes[0][j].0 + probes[4][j].0) * 0.5;
                let sagitta = (probes[2][j].0 - chord).norm();
                for k in [0, 2, 4] {
                    let (p, r) = probes[k][j];
                    spheres.push((p, r, sagitta + 1e-4 * p.norm()));
                }
                for k in [1, 3] {
                    let (p, r) = probes[k][j];
                    quarters.push((p, r, 1e-4 * p.norm()));
                }
            }
            probes.swap(0, 4);
        }
        // Preserve the center and radius when the existing sagitta margin
        // already covers the additional samples. Refit only for excursions.
        *bound = enclose(&spheres)?;
        let center = Point::from(Vec3::from_slice(bound));
        if quarters
            .iter()
            .any(|&(p, r, margin)| (p - center).norm() + r + margin > f64::from(bound[3]))
        {
            spheres.append(&mut quarters);
            *bound = enclose(&spheres)?;
        }
    }
    Ok(())
}
fn enclose(spheres: &[(Point, f64, f64)]) -> Result<[f32; 4]> {
    let mut lo = Point([f64::INFINITY; 3]);
    let mut hi = Point([f64::NEG_INFINITY; 3]);
    for &(p, r, _) in spheres {
        for a in 0..3 {
            lo.0[a] = lo.0[a].min(p.0[a] - r);
            hi.0[a] = hi.0[a].max(p.0[a] + r);
        }
    }
    // Measure the radius about the actual rounded center, then round outward.
    let center = ((lo + hi) * 0.5)
        .narrow()
        .to_array()
        .map(math::sanitize_zero_subnormal);
    let c = Point::from(Vec3::from_array(center));
    let distance = spheres
        .iter()
        .map(|&(p, r, margin)| (p - c).norm() + r + margin)
        .fold(0., f64::max);
    let distance = distance + 1e-5 * (1.0 + distance);
    let mut radius = distance as f32;
    if (radius as f64) < distance {
        radius = f32::from_bits(radius.to_bits() + 1);
    }
    if !radius.is_finite() || !c.finite() {
        return Err(CookError::Overflow);
    }
    Ok([center[0], center[1], center[2], radius])
}
fn schedule(src: &SourceClip, out: &mut Vec<u32>) {
    let n = src.bones.len();
    let mut depth = vec![0; n];
    let mut levels: Vec<Vec<u16>> = vec![];
    for (j, b) in src.bones.iter().enumerate() {
        let d = b.parent.map_or(0, |p| depth[p] + 1);
        depth[j] = d;
        if levels.len() == d {
            levels.push(vec![]);
        }
        levels[d].push(j as u16);
    }
    let len = 3 + levels.len() + n.div_ceil(2);
    out.extend([
        tlv_tag::BFSL,
        len as u32,
        (levels.len() - 1) as u32,
        n as u32,
        0,
    ]);
    let mut end = 0;
    for level in &levels {
        end += level.len();
        out.push(end as u32);
    }
    let mut order = levels.into_iter().flatten();
    while let Some(lo) = order.next() {
        out.push(lo as u32 | (order.next().unwrap_or(0) as u32) << 16);
    }
}
pub(crate) fn append(src: &SourceClip, out: &mut Vec<u32>) {
    if src.bones.is_empty() {
        return;
    }
    if src.config.emit_bnds && src.n > 0 {
        out.extend([tlv_tag::BNDS, 4 * src.segments() as u32]);
        out.resize(out.len() + 4 * src.segments(), 0);
    }
    if src.config.emit_bfsl {
        schedule(src, out);
    }
}
