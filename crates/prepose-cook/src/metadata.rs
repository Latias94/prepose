use super::*;
use error_metric::Point;
use prepose::format::{SUBNORMAL_CUTOFF, tlv_tag};

pub(crate) fn bounds(src: &SourceClip, i: usize, locals: &[Vec<Transform>]) -> Result<[f32; 4]> {
    let mut lo = Point([f64::INFINITY; 3]);
    let mut hi = Point([f64::NEG_INFINITY; 3]);
    let mut spheres = Vec::new();
    for (f, frame) in src.span(i).enumerate() {
        // A quantized extremum may lie just outside the source sphere.
        let source = error_metric::fk(src, |j| src.bones[j].samples[frame]);
        let decoded = error_metric::fk(src, |j| locals[j][2 * f]);
        for world in [source, decoded] {
            for (b, m) in src.bones.iter().zip(world) {
                let (p, r) = error_metric::extent(m, b.radius);
                if !p.finite() || !r.is_finite() {
                    return Err(CookError::Overflow);
                }
                for a in 0..3 {
                    lo.0[a] = lo.0[a].min(p.0[a] - r);
                    hi.0[a] = hi.0[a].max(p.0[a] + r);
                }
                spheres.push((p, r));
            }
        }
    }
    // Measure the radius about the actual rounded center, then round outward.
    let center = ((lo + hi) * 0.5)
        .narrow()
        .to_array()
        .map(math::sanitize_zero_subnormal);
    let c = Point::from(Vec3::from_array(center));
    let distance = spheres
        .into_iter()
        .map(|(p, r)| (p - c).norm() + r)
        .fold(0., f64::max);
    let mut radius = distance as f32;
    if (radius as f64) < distance {
        radius = f32::from_bits(radius.to_bits() + 1);
    }
    if radius > 0. {
        radius = radius.max(SUBNORMAL_CUTOFF);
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
pub(crate) fn append(src: &SourceClip, plan: &optimize::Plan, out: &mut Vec<u32>) -> Result<()> {
    if src.bones.is_empty() {
        return Ok(());
    }
    if src.config.emit_bnds && src.n > 0 {
        out.extend([tlv_tag::BNDS, 4 * src.segments() as u32]);
        for block in &plan.segments {
            out.extend(block.bounds?.map(f32::to_bits));
        }
    }
    if src.config.emit_bfsl {
        schedule(src, out);
    }
    Ok(())
}
