use super::{Export, MAX_FRAMES, Result, Rig, spherical, unit};
use ::gltf::{
    Document,
    animation::{Interpolation, Property, util::ReadOutputs},
    buffer::Source,
};
use glam::{Quat, Vec3, Vec4};
use prepose::{NO_PARENT, Transform};
use std::{fs, path::Path};

fn relative_buffer_uri(uri: &str) -> Result<String> {
    let mut bytes = uri.bytes();
    let mut decoded = Vec::with_capacity(uri.len());
    while let Some(byte) = bytes.next() {
        decoded.push(if byte == b'%' {
            let mut digit = || {
                bytes
                    .next()
                    .and_then(|b| char::from(b).to_digit(16))
                    .ok_or("invalid URI escape")
            };
            (digit()? * 16 + digit()?) as u8
        } else {
            byte
        });
    }
    let path = String::from_utf8(decoded)?;
    if !Path::new(&path).is_relative() || path.contains([':', '\\', '\0']) {
        return Err("expected relative glTF buffer URI".into());
    }
    Ok(path)
}

fn buffers(path: &Path, root: &Path, doc: &mut ::gltf::Gltf) -> Result<Vec<Vec<u8>>> {
    let mut data = vec![];
    for buffer in doc.document.buffers() {
        let bytes = match buffer.source() {
            Source::Bin => doc.blob.take().ok_or("missing GLB chunk")?,
            Source::Uri(uri) if uri.starts_with("data:") => {
                let (_, b64) = uri
                    .split_once(";base64,")
                    .ok_or("expected base64 data URI")?;
                use base64::Engine as _;
                base64::engine::general_purpose::STANDARD.decode(b64)?
            }
            Source::Uri(uri) => {
                let file = path
                    .parent()
                    .unwrap()
                    .join(relative_buffer_uri(uri)?)
                    .canonicalize()?;
                if !file.starts_with(root) || !file.is_file() {
                    return Err("external buffer outside corpus".into());
                }
                fs::read(file)?
            }
        };
        if bytes.len() < buffer.length() {
            return Err("short glTF buffer".into());
        }
        data.push(bytes);
    }
    Ok(data)
}

fn skeleton(doc: &Document) -> Result<(Rig, Vec<u16>)> {
    let nodes: Vec<_> = doc.nodes().collect();
    let mut parents = vec![None; nodes.len()];
    for node in &nodes {
        for child in node.children() {
            if parents[child.index()].replace(node.index()).is_some() {
                return Err("multiple parents".into());
            }
        }
    }
    // Retain all joints, animated TRS nodes and their complete ancestor chains.
    let mut keep = vec![doc.skins().len() == 0; nodes.len()];
    let joints = doc.skins().flat_map(|s| s.joints());
    let animated = doc
        .animations()
        .flat_map(|a| a.channels())
        .filter(|c| c.target().property() != Property::MorphTargetWeights)
        .map(|c| c.target().node());
    for node in joints.chain(animated) {
        let mut index = Some(node.index());
        while let Some(i) = index {
            if keep[i] {
                break;
            }
            keep[i] = true;
            index = parents[i];
        }
    }
    let mut rig = Rig::default();
    let mut remap = vec![NO_PARENT; nodes.len()];
    let mut queue: Vec<_> = (0..nodes.len())
        .filter(|&i| keep[i] && parents[i].is_none())
        .collect();
    let root = if queue.len() > 1 {
        rig.push("virtual_root", NO_PARENT, Transform::IDENTITY)?
    } else {
        NO_PARENT
    };
    let mut cursor = 0;
    while cursor < queue.len() {
        let i = queue[cursor];
        cursor += 1;
        let node = &nodes[i];
        let parent = parents[i].map_or(root, |p| remap[p]);
        let (t, q, s) = node.transform().decomposed();
        let rest = Transform::new(Vec3::from(t), unit(Quat::from_array(q)), Vec3::from(s));
        remap[i] = rig.push(node.name().unwrap_or(""), parent, rest)?;
        queue.extend(node.children().map(|c| c.index()).filter(|&k| keep[k]));
    }
    if queue.len() != keep.iter().filter(|&&k| k).count() {
        return Err("cyclic skeleton".into());
    }
    Ok((rig, remap))
}

struct Curve {
    joint: usize,
    property: Property,
    mode: Interpolation,
    times: Vec<f32>,
    values: Vec<Vec4>,
}
impl Curve {
    fn read(c: ::gltf::animation::Channel<'_>, remap: &[u16], data: &[Vec<u8>]) -> Result<Self> {
        let reader = c.reader(|b| Some(&data[b.index()]));
        let times: Vec<_> = reader.read_inputs().ok_or("missing timestamps")?.collect();
        let values: Vec<_> = match reader.read_outputs().ok_or("missing samples")? {
            ReadOutputs::Translations(v) | ReadOutputs::Scales(v) => {
                v.map(|v| Vec3::from(v).extend(0.)).collect()
            }
            ReadOutputs::Rotations(v) => v.into_f32().map(Vec4::from).collect(),
            ReadOutputs::MorphTargetWeights(_) => return Err("expected TRS".into()),
        };
        let mode = c.sampler().interpolation();
        let stride = if mode == Interpolation::CubicSpline {
            3
        } else {
            1
        };
        if times.is_empty()
            || times.iter().any(|x| !x.is_finite() || *x < 0.)
            || times.windows(2).any(|w| w[1] <= w[0])
            || values.len() != times.len() * stride
            || values.iter().any(|v| !v.is_finite())
        {
            return Err("invalid glTF sampler".into());
        }
        Ok(Self {
            joint: remap[c.target().node().index()] as usize,
            property: c.target().property(),
            mode,
            times,
            values,
        })
    }
    fn sample(&self, t: f32) -> Vec4 {
        let next = self.times.partition_point(|&x| x <= t);
        let i = next.saturating_sub(1);
        let cubic = self.mode == Interpolation::CubicSpline;
        let key = |i: usize| self.values[if cubic { 3 * i + 1 } else { i }];
        let a = key(i);
        if next == 0 || next == self.times.len() || self.mode == Interpolation::Step {
            return a;
        }
        let b = key(next);
        let dt = self.times[next] - self.times[i];
        let u = (t - self.times[i]) / dt;
        if cubic {
            // glTF tangents are derivatives per second. Preserve authored signs
            // until after component-wise Hermite interpolation, even for XYZW.
            let u2 = u * u;
            let u3 = u * u2;
            a * (2. * u3 - 3. * u2 + 1.)
                + self.values[3 * i + 2] * (dt * (u3 - 2. * u2 + u))
                + b * (3. * u2 - 2. * u3)
                + self.values[3 * next] * (dt * (u3 - u2))
        } else if self.property == Property::Rotation {
            let q = |v: Vec4| unit(Quat::from_array(v.to_array()));
            Vec4::from(spherical(q(a), q(b), u).to_array())
        } else {
            prepose::math::vec3_lerp(a.truncate(), b.truncate(), u).extend(0.)
        }
    }
    fn apply(&self, t: f32, pose: &mut [Transform]) {
        let v = self.sample(t);
        let dst = &mut pose[self.joint];
        match self.property {
            Property::Translation => dst.translation = v.truncate(),
            Property::Scale => dst.scale = v.truncate(),
            Property::Rotation => dst.rotation = unit(Quat::from_array(v.to_array())),
            Property::MorphTargetWeights => unreachable!(),
        }
    }
}

pub(super) fn load(path: &Path, export: &mut Export) -> Result<()> {
    let mut doc = ::gltf::Gltf::open(path)?;
    if doc.animations().len() == 0 {
        return Ok(());
    }
    let data = buffers(path, export.root, &mut doc)?;
    let (rig, remap) = skeleton(&doc)?;
    for animation in doc.animations() {
        if export.manifest.len() >= export.limit {
            break;
        }
        let curves: Vec<_> = animation
            .channels()
            .filter(|c| c.target().property() != Property::MorphTargetWeights)
            .map(|c| Curve::read(c, &remap, &data))
            .collect::<Result<_>>()?;
        if curves.is_empty() {
            continue;
        }
        let duration = curves
            .iter()
            .map(|c| *c.times.last().unwrap())
            .fold(0., f32::max);
        let frames = ((duration * 30.).round() + 1.).clamp(8., MAX_FRAMES as f32) as usize;
        let mut keys = rig.rest.repeat(frames);
        for (f, pose) in keys.chunks_exact_mut(rig.rest.len()).enumerate() {
            for curve in &curves {
                curve.apply(f as f32 / 30., pose);
            }
        }
        let label = animation
            .name()
            .map(str::to_owned)
            .unwrap_or_else(|| format!("animation_{}", animation.index()));
        export.write(path, &label, rig.clone(), keys)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn external_buffer_uris_decode_utf8_once_and_preserve_plus() {
        assert_eq!(
            relative_buffer_uri("walk%20cycle.bin").unwrap(),
            "walk cycle.bin"
        );
        assert_eq!(
            relative_buffer_uri("a+%c3%a9/%2520.bin").unwrap(),
            "a+é/%20.bin"
        );
        for uri in [
            "%",
            "%fa",
            "%GG",
            "%2froot.bin",
            "C%3A%5Cfile.bin",
            "https://example.org/a",
        ] {
            assert!(relative_buffer_uri(uri).is_err());
        }
    }

    #[test]
    fn step_linear_and_hermite_use_track_timestamps() {
        let mut curve = Curve {
            joint: 0,
            property: Property::Translation,
            mode: Interpolation::Step,
            times: vec![1., 3.],
            values: vec![Vec4::ZERO, Vec4::X],
        };
        assert_eq!(curve.sample(0.), Vec4::ZERO);
        assert_eq!(curve.sample(2.), Vec4::ZERO);
        assert_eq!(curve.sample(3.), Vec4::X);
        curve.mode = Interpolation::Linear;
        assert_eq!(curve.sample(2.), Vec4::X * 0.5);
        curve.mode = Interpolation::CubicSpline;
        curve.values = vec![
            Vec4::ZERO,
            Vec4::ZERO,
            Vec4::X,
            Vec4::ZERO,
            Vec4::X,
            Vec4::ZERO,
        ];
        assert_eq!(curve.sample(2.), Vec4::X * 0.75);
        assert_eq!(curve.sample(5.), Vec4::X);
        curve.property = Property::Rotation;
        curve.values[1] = Vec4::W;
        let mut pose = [Transform::IDENTITY];
        curve.apply(2., &mut pose);
        assert!(pose[0].rotation.is_normalized());
        curve.mode = Interpolation::Linear;
        curve.values = vec![Vec4::W, -Vec4::W];
        curve.apply(2., &mut pose);
        assert_eq!(pose[0].rotation, Quat::IDENTITY);
    }

    #[test]
    fn unordered_forest_keeps_one_root_and_bakes_armature_units() {
        let doc = ::gltf::Gltf::from_slice(
            br#"{
            "asset":{"version":"2.0"},"nodes":[
                {"name":"Tip","translation":[0,0.02,0]},
                {"name":"Other"},
                {"name":"Armature","children":[0],"scale":[100,100,100]}]
        }"#,
        )
        .unwrap();
        let (rig, map) = skeleton(&doc).unwrap();
        assert_eq!(map, [3, 1, 2]);
        assert_eq!(rig.parents, [NO_PARENT, 0, 0, 2]);
        let mut keys = rig.rest.repeat(8);
        keys[7].translation.y = 0.04;
        let (clip, height, scale) = super::super::prepare(rig, keys, false).unwrap();
        assert_eq!(scale, 1.);
        assert_eq!(height, 2.);
        assert_eq!(clip.rest[2].scale, Vec3::ONE);
        assert_eq!(clip.keys[7].unpack().translation.y, 4.);
        assert_eq!(clip.contacts, [1, 3]);
        assert_eq!(clip.timed_joint(), 3);
    }
}
