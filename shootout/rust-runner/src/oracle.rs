use crate::clip::{Clip, Trs, read_dump};
use glam::{DAffine3, DVec3};
use serde_json::{Value, json};
use std::{io, path::Path};

// Interpolate in double precision independently of each runtime, including raw.
fn local(a: Trs, b: Trs, t: f64) -> DAffine3 {
    let (a, b) = (a.unpack(), b.unpack());
    let q = a.rotation.as_dquat();
    let mut r = b.rotation.as_dquat();
    if q.dot(r) < 0. {
        r = -r;
    }
    DAffine3::from_scale_rotation_translation(
        a.scale.as_dvec3().lerp(b.scale.as_dvec3(), t),
        (q * (1. - t) + r * t).normalize(),
        a.translation.as_dvec3().lerp(b.translation.as_dvec3(), t),
    )
}
fn models(c: &Clip, keys: &[Trs], includes_midpoints: bool) -> Vec<DAffine3> {
    let mut out = Vec::with_capacity((2 * c.frames - 1) * c.n);
    for i in 0..2 * c.frames - 1 {
        let f = if includes_midpoints { i } else { i / 2 };
        let mid = !includes_midpoints && i % 2 == 1;
        for (j, &parent) in c.parents.iter().enumerate() {
            let a = keys[f * c.n + j];
            let b = if mid { keys[(f + 1) * c.n + j] } else { a };
            let m = local(a, b, if mid { 0.5 } else { 0. });
            out.push(if j == 0 {
                m
            } else {
                out[i * c.n + parent as usize] * m
            });
        }
    }
    out
}
fn shell_mm(a: DAffine3, b: DAffine3, r: f64) -> f64 {
    let d = a.translation - b.translation;
    let mut worst: f64 = 0.;
    for axis in [DVec3::X, DVec3::Y, DVec3::Z] {
        let offset = (a.matrix3 - b.matrix3) * (axis * r);
        worst = worst.max((d + offset).length()).max((d - offset).length());
    }
    worst * 1000.
}
pub type Samples = std::collections::BTreeMap<&'static str, Vec<f64>>;

pub fn p99(errors: &mut [f64]) -> f64 {
    let rank = (errors.len() * 99).div_ceil(100) - 1;
    *errors.select_nth_unstable_by(rank, f64::total_cmp).1
}

pub fn run(c: &Clip, dir: &Path, mut pooled: Option<&mut Samples>) -> io::Result<Vec<Value>> {
    let reference = models(c, &c.keys, false);
    let mut rows = vec![];
    for engine in [
        "raw_trs",
        "prepose_uniform",
        "prepose_layered",
        "acl",
        "ozz",
    ] {
        let path = dir.join(format!("{}.{engine}.spose", c.name));
        if matches!(engine, "acl" | "ozz") && !path.try_exists()? {
            continue;
        }
        let decoded = read_dump(&path, c.n, 2 * c.frames - 1)?;
        let actual = models(c, &decoded, true);
        let mut errors = Vec::with_capacity(reference.len());
        let mut foot: f64 = 0.;
        let mut peak = 0;
        for (i, (&a, b)) in reference.iter().zip(actual).enumerate() {
            let j = i % c.n;
            let e = shell_mm(a, b, c.radii[j] as f64);
            assert!(e.is_finite());
            if c.contacts.contains(&j) {
                foot = foot.max(e);
            }
            if i > 0 && e > errors[peak] {
                peak = i;
            }
            errors.push(e);
        }
        if let Some(all) = pooled.as_deref_mut() {
            all.entry(engine).or_default().extend_from_slice(&errors);
        }
        let max_mm = errors[peak];
        rows.push(json!({
            "clip": c.name, "engine": engine, "max_mm": max_mm,
            "peak_joint": peak % c.n, "peak_frame": (peak / c.n) as f64 * 0.5,
            "p99_mm": p99(&mut errors),
            "contact_mm": foot, "joint_samples": errors.len()
        }));
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pooled_nearest_rank_weights_each_joint_sample_equally() {
        let mut errors = vec![0.; 99];
        errors.push(100.);
        assert_eq!(p99(&mut errors), 0.);
        errors.push(1.);
        assert_eq!(p99(&mut errors), 1.);
    }
    #[test]
    fn translation_and_negative_axis_add() {
        let a = DAffine3::from_scale_rotation_translation(
            DVec3::new(2., 1., 1.),
            glam::DQuat::IDENTITY,
            -DVec3::X,
        );
        assert_eq!(shell_mm(a, DAffine3::IDENTITY, 0.25), 1250.);
    }
    #[test]
    fn antipodal_rotation_has_no_midpoint_error() {
        let a = Trs::from(prepose::Transform::IDENTITY);
        let mut b = a;
        b.0[6] = -1.;
        assert_eq!(local(a, b, 0.5), DAffine3::IDENTITY);
    }

    #[test]
    fn midpoint_composes_interpolated_locals_before_fk() {
        let identity = Trs::from(prepose::Transform::IDENTITY);
        let mut parent = identity;
        parent.0[7] = 3.;
        let mut child = identity;
        child.0[0] = 2.;
        let c = Clip {
            name: "scale".into(),
            contacts: vec![],
            n: 2,
            frames: 2,
            parents: vec![prepose::NO_PARENT, 0],
            radii: vec![0.1; 2],
            rest: vec![prepose::Transform::IDENTITY; 2],
            keys: vec![identity, identity, parent, child],
        };
        let fk = models(&c, &c.keys, false);
        assert_eq!(fk[3].translation.x, 2.);
        assert_eq!(fk[5].translation.x, 6.);
    }
}
