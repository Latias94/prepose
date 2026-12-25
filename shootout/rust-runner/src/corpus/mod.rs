//! Convert external motion into the same 30 Hz exchange format as the fixtures.
mod bvh;
mod gltf;

use crate::clip::{Clip, Trs};
use glam::{Quat, Vec3};
use prepose::{NO_PARENT, Transform, math};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const MAX_JOINTS: usize = 1024; // ozz::animation::Skeleton::kMaxJoints
const MAX_FRAMES: usize = 1500;

#[derive(Clone, Default)]
struct Rig {
    names: Vec<String>,
    parents: Vec<u16>,
    rest: Vec<Transform>,
    ends: Vec<(usize, Vec3)>,
}

impl Rig {
    fn push(&mut self, name: &str, parent: u16, rest: Transform) -> Result<u16> {
        let index = self.rest.len();
        if index >= MAX_JOINTS {
            return Err("skeleton exceeds ozz's 1024 joint limit".into());
        }
        self.names.push(name.to_owned());
        self.parents.push(parent);
        self.rest.push(rest);
        Ok(index as u16)
    }
}

// Invalid source rotations must reach validation, never silently become identity.
fn unit(q: Quat) -> Quat {
    math::quat_safe_norm(q, Quat::NAN)
}

// Offline glTF LINEAR rotation requires shortest-arc spherical interpolation.
fn spherical(a: Quat, mut b: Quat, t: f32) -> Quat {
    let dot = math::quat_dot(a, b);
    if dot < 0. {
        b = -b;
    }
    if dot.abs() > 0.9995 {
        return math::quat_nlerp(a, b, t);
    }
    let angle = dot.abs().acos();
    unit(a * ((1. - t) * angle).sin() + b * (t * angle).sin())
}

fn positions(parents: &[u16], rest: &[Transform]) -> Vec<Vec3> {
    let mut models = Vec::with_capacity(rest.len());
    for (&p, t) in parents.iter().zip(rest) {
        let m = math::affine_from_trs(t.translation, t.rotation, t.scale);
        models.push(if p == NO_PARENT {
            m
        } else {
            math::affine_mul(models[p as usize], m)
        });
    }
    models.into_iter().map(|m| m.translation.into()).collect()
}

pub fn contacts(parents: &[u16], rest: &[Transform], names: &[String]) -> Vec<usize> {
    let named: Vec<_> = names
        .iter()
        .enumerate()
        .filter_map(|(j, name)| {
            let name = name.to_ascii_lowercase();
            ["foot", "ankle", "toe", "heel"]
                .iter()
                .any(|word| name.contains(word))
                .then_some(j)
        })
        .collect();
    if !named.is_empty() {
        return named;
    }
    let pos = positions(parents, rest);
    let mut leaves: Vec<_> = (0..rest.len())
        .filter(|&j| !parents.contains(&(j as u16)))
        .collect();
    leaves.sort_by(|&a, &b| pos[a].y.total_cmp(&pos[b].y));
    leaves.truncate(2);
    leaves
}

fn dimensions(pos: &[Vec3]) -> (f32, f32) {
    let low = pos.iter().copied().reduce(Vec3::min).unwrap();
    let high = pos.iter().copied().reduce(Vec3::max).unwrap();
    let reach = pos
        .iter()
        .map(|p| math::vec3_length(*p - pos[0]))
        .fold(0., f32::max);
    (high.y - low.y, reach)
}

fn bake_units(rig: &mut Rig, keys: &mut [Transform]) {
    let n = rig.rest.len();
    // A uniform change of local coordinate units commutes with rotation. Move
    // large armature scales into descendant translations, including animated ones.
    let mut units = vec![1.; n];
    for j in 0..n {
        let t = rig.rest[j];
        let parent = rig.parents[j];
        let inherited = if parent == NO_PARENT {
            1.
        } else {
            units[parent as usize]
        };
        let s = t.scale.x;
        let uniform = t.scale.is_finite()
            && t.scale.min_element() > 0.
            && (t.scale - Vec3::splat(s)).abs().max_element() <= 1e-5 * s;
        let factor = if uniform && !(0.1..=10.).contains(&s) {
            s
        } else {
            1.
        };
        units[j] = inherited * factor;
        if factor != 1. || inherited != 1. {
            for v in std::iter::once(&mut rig.rest[j]).chain(keys[j..].iter_mut().step_by(n)) {
                v.scale /= factor;
                v.translation *= inherited;
            }
        }
    }
}

fn prepare(mut rig: Rig, mut keys: Vec<Transform>, bvh: bool) -> Result<(Clip, f32, f32)> {
    let n = rig.rest.len();
    let frames = keys.len() / n;
    bake_units(&mut rig, &mut keys);
    let mut pos = positions(&rig.parents, &rig.rest);
    // BVH End Sites extend the rest skeleton without adding animated tracks.
    for &(parent, offset) in &rig.ends {
        pos.push(pos[parent] + offset);
    }
    if pos.iter().any(|p| !p.is_finite()) {
        return Err("non-finite rest skeleton".into());
    }
    let (height, reach) = dimensions(&pos);
    let size = height.max(reach);
    let scale = if !bvh {
        if size > 20. { 0.01 } else { 1. }
    } else if (20.0..50.).contains(&size) {
        0.056444
    } else if size > 3. {
        1.7 / size
    } else {
        1.
    };
    let mut radii = vec![0.05f32; n];
    for &(parent, offset) in &rig.ends {
        radii[parent] = radii[parent]
            .max(math::vec3_length(offset) * scale)
            .min(0.25);
    }
    for (j, &p) in rig.parents.iter().enumerate().skip(1) {
        let p = p as usize;
        radii[p] = radii[p]
            .max(math::vec3_length(pos[p] - pos[j]) * scale)
            .min(0.25);
    }
    let mut previous = vec![Quat::IDENTITY; n];
    for (i, t) in rig.rest.iter_mut().chain(&mut keys).enumerate() {
        let j = i % n;
        t.translation *= scale;
        t.rotation = unit(t.rotation);
        if !t.translation.is_finite() || !t.rotation.is_finite() || !t.scale.is_finite() {
            return Err(format!("invalid transform at joint {j}, pose {}", i / n).into());
        }
        if math::quat_dot(previous[j], t.rotation) < 0. {
            t.rotation = -t.rotation;
        }
        previous[j] = t.rotation;
    }
    let contacts = contacts(&rig.parents, &rig.rest, &rig.names);
    let clip = Clip {
        name: String::new(),
        n,
        frames,
        parents: rig.parents,
        rest: rig.rest,
        radii,
        contacts,
        keys: keys.into_iter().map(Trs::from).collect(),
    };
    Ok((clip, height * scale, scale))
}

fn files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        let path = entry.path();
        if kind.is_dir() {
            files(&path, out)?;
        } else if kind.is_file()
            && path.extension().is_some_and(|e| {
                ["glb", "gltf", "bvh"]
                    .iter()
                    .any(|ext| e.eq_ignore_ascii_case(ext))
            })
        {
            out.push(path);
        }
    }
    Ok(())
}

struct Export<'a> {
    out: &'a Path,
    root: &'a Path,
    manifest: Vec<Value>,
    limit: usize,
}
impl Export<'_> {
    fn write(&mut self, path: &Path, label: &str, rig: Rig, keys: Vec<Transform>) -> Result<()> {
        let stem = path.file_stem().unwrap().to_string_lossy();
        let source = path
            .strip_prefix(self.root)?
            .to_string_lossy()
            .replace('\\', "/");
        let name = format!("{stem}_{label}")
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .take(100)
            .collect::<String>();
        let names = rig.names.clone();
        let (mut clip, height, scale) = prepare(
            rig,
            keys,
            path.extension().unwrap().eq_ignore_ascii_case("bvh"),
        )?;
        clip.name = format!("{:04}_{name}", self.manifest.len());
        clip.save(self.out)?;
        let filename = format!("{}.sclip", clip.name);
        let hash = Sha256::digest(fs::read(self.out.join(&filename))?);
        let sha256: String = hash.iter().map(|b| format!("{b:02x}")).collect();
        let entry = json!({
            "source":source, "animation":label, "joint_names":names,
            "clip":clip.name, "file":filename, "joint_count":clip.n,
            "frame_count":clip.frames, "sample_rate":30, "rig_height_m":height,
            "meters_per_unit":scale, "contacts":clip.contacts, "sha256":sha256
        });
        eprintln!(
            "import {} ({} joints, {} frames, {:.3} m)",
            clip.name, clip.n, clip.frames, height
        );
        self.manifest.push(entry);
        Ok(())
    }
}

pub fn import(root: &Path, out: &Path, limit: usize) -> Result<()> {
    if limit == 0 {
        return Err("--max-clips must be positive".into());
    }
    let root = root.canonicalize()?;
    let mut paths = vec![];
    files(&root, &mut paths)?;
    paths.sort();
    fs::create_dir_all(out)?;
    let mut export = Export {
        root: &root,
        out,
        manifest: vec![],
        limit,
    };
    for path in paths {
        if export.manifest.len() >= limit {
            break;
        }
        let result = if path.extension().unwrap().eq_ignore_ascii_case("bvh") {
            bvh::load(&path, &mut export)
        } else {
            gltf::load(&path, &mut export)
        };
        result.map_err(|e| format!("{}: {e}", path.display()))?;
    }
    if export.manifest.is_empty() {
        return Err("no skeletal animations found".into());
    }
    fs::write(
        out.join("manifest.json"),
        serde_json::to_vec_pretty(&export.manifest)?,
    )?;
    Ok(())
}

#[cfg(test)]
#[test]
fn unit_baking_uses_relative_scale_tolerance() {
    for (s, ratio, bake) in [
        (100., 1.000005, true),
        (0.01, 1.0001, false),
        (100., -1., false),
    ] {
        let mut rig = Rig::default();
        let mut root = Transform::IDENTITY;
        root.scale = Vec3::new(s, s * ratio, s);
        rig.push("root", NO_PARENT, root).unwrap();
        rig.push(
            "tip",
            0,
            Transform {
                translation: Vec3::Y,
                ..Transform::IDENTITY
            },
        )
        .unwrap();
        let mut keys = rig.rest.clone();
        bake_units(&mut rig, &mut keys);
        assert_eq!(keys[1].translation.y, if bake { s } else { 1. });
        assert_eq!(rig.rest[0].scale.x, if bake { 1. } else { s });
        assert!((rig.rest[0].scale.y * keys[1].translation.y - root.scale.y).abs() <= 1e-6 * s);
    }
}
