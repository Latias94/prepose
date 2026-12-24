//! Skeletal glTF 2.0 fixtures. Meshes, textures and morph weights are not imported.
#![forbid(unsafe_code)]

mod writer;
pub use writer::{TestRig, build_test_glb};

use base64::{Engine, engine::general_purpose::STANDARD};
use glam::{Affine3A, Mat4, Quat, Vec3};
use gltf::{
    Gltf,
    accessor::{DataType, Dimensions},
    animation::{Interpolation, Property, util::ReadOutputs},
    buffer::Source,
};
use prepose::{DefaultPoseSource, NO_PARENT, Transform, math};
use prepose_cook::{RawClip, RawInterpolation, RawJointTrack, RawKeyframeTrack, RawSkeleton};
use std::{
    fs,
    path::{Component, Path},
};

/// One animation with skin and channel indices remapped to runtime order.
#[derive(Clone, Debug)]
pub struct LoadedGltfClip {
    /// Animation name or stable index-based fallback.
    pub name: String,
    /// Parent-before-child skeleton, including intermediate transform nodes.
    pub skeleton: RawSkeleton,
    /// Authored keys for resampling at 30 Hz.
    pub clip: RawClip,
    /// Palette in skeleton order, using inverse rest transforms for missing entries.
    pub inverse_bind: Vec<Affine3A>,
    /// Original node index to joint index. Unrelated scene nodes are omitted for skins.
    pub original_to_topo: Vec<Option<u16>>,
}

/// Load an in-memory GLB or JSON document with embedded buffers.
pub fn load_glb_bytes(bytes: &[u8]) -> Result<Vec<LoadedGltfClip>, String> {
    load(bytes, None)
}

/// Load a GLB or JSON document, resolving local buffers relative to the document.
pub fn load_gltf_path(path: &Path) -> Result<Vec<LoadedGltfClip>, String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    load(&bytes, path.parent()).map_err(|e| format!("{}: {e}", path.display()))
}

fn read_uri(uri: &str, base: Option<&Path>) -> Result<Vec<u8>, String> {
    if let Some(data) = uri.strip_prefix("data:") {
        let (_, payload) = data
            .split_once(";base64,")
            .ok_or("Expected base64 buffer URI")?;
        return STANDARD.decode(payload).map_err(|e| e.to_string());
    }
    let base = base.ok_or("External buffers require a document path")?;
    let mut decoded = Vec::new();
    let mut bytes = uri.bytes();
    while let Some(b) = bytes.next() {
        decoded.push(if b == b'%' {
            let mut hex = || {
                bytes
                    .next()
                    .and_then(|b| (b as char).to_digit(16))
                    .ok_or("Bad URI escape")
            };
            (hex()? * 16 + hex()?) as u8
        } else {
            b
        });
    }
    let name = String::from_utf8(decoded).map_err(|e| e.to_string())?;
    let path = Path::new(&name);
    if name.contains([':', '\\'])
        || path
            .components()
            .any(|c| !matches!(c, Component::Normal(_) | Component::CurDir))
    {
        return Err(format!("Expected a relative buffer path: {uri}"));
    }
    fs::read(base.join(path)).map_err(|e| format!("{uri}: {e}"))
}

fn load(bytes: &[u8], base: Option<&Path>) -> Result<Vec<LoadedGltfClip>, String> {
    let Gltf {
        document: doc,
        mut blob,
    } = Gltf::from_slice(bytes).map_err(|e| e.to_string())?;
    let mut buffers = Vec::new();
    for buffer in doc.buffers() {
        let bytes = match buffer.source() {
            Source::Bin => blob.take().ok_or("Missing GLB binary chunk")?,
            Source::Uri(uri) => read_uri(uri, base)?,
        };
        if bytes.len() < buffer.length() {
            return Err(format!("Short buffer {}", buffer.index()));
        }
        buffers.push(bytes);
    }
    let data = |b: gltf::Buffer<'_>| buffers.get(b.index()).map(Vec::as_slice);
    let (skeleton, map) = topology(&doc)?;
    let n = skeleton.parents.len();
    let mut inverse_bind = inverse_rest(&skeleton);
    let mut authored = vec![false; n];
    for skin in doc.skins() {
        let Some(accessor) = skin.inverse_bind_matrices() else {
            continue;
        };
        check_accessor(&accessor, Dimensions::Mat4, false)?;
        let mut matrices = skin
            .reader(data)
            .read_inverse_bind_matrices()
            .ok_or("Invalid inverse bind accessor")?;
        for node in skin.joints() {
            let j = map[node.index()].ok_or("Missing skin joint")? as usize;
            let matrix =
                Mat4::from_cols_array_2d(&matrices.next().ok_or("Missing inverse bind matrix")?);
            let bind = Affine3A::from_mat4(matrix);
            if !matrix.is_finite() || (authored[j] && inverse_bind[j] != bind) {
                return Err(format!("Invalid or conflicting inverse bind at joint {j}"));
            }
            inverse_bind[j] = bind;
            authored[j] = true;
        }
    }
    let mut clips = Vec::new();
    for animation in doc.animations() {
        let mut joints = vec![RawJointTrack::default(); n];
        let mut animated = false;
        for channel in animation.channels() {
            let target = channel.target();
            let property = target.property();
            if property == Property::MorphTargetWeights {
                continue;
            }
            let j = map[target.node().index()].ok_or("Missing animation target")? as usize;
            let sampler = channel.sampler();
            let rotation = property == Property::Rotation;
            check_accessor(&sampler.input(), Dimensions::Scalar, false)?;
            check_accessor(
                &sampler.output(),
                if rotation {
                    Dimensions::Vec4
                } else {
                    Dimensions::Vec3
                },
                rotation,
            )?;
            let reader = channel.reader(data);
            let times: Vec<f64> = reader
                .read_inputs()
                .ok_or("Invalid animation input")?
                .map(|time| {
                    // Snap only f32 representations of exact grid times. A rounded-up
                    // STEP timestamp would otherwise delay the transition by a frame.
                    let t = f64::from(time);
                    let grid = (t * 30.).round() / 30.;
                    if grid as f32 == time { grid } else { t }
                })
                .collect();
            let mode = sampler.interpolation();
            let joint = &mut joints[j];
            match reader.read_outputs().ok_or("Invalid animation output")? {
                ReadOutputs::Translations(v) => {
                    joint.translation = Some(track(times, mode, v.map(Vec3::from_array))?)
                }
                ReadOutputs::Scales(v) => {
                    joint.scale = Some(track(times, mode, v.map(Vec3::from_array))?)
                }
                ReadOutputs::Rotations(v) => {
                    joint.rotation = Some(track(times, mode, v.into_f32().map(Quat::from_array))?)
                }
                ReadOutputs::MorphTargetWeights(_) => continue,
            }
            animated = true;
        }
        if animated {
            clips.push(LoadedGltfClip {
                name: animation
                    .name()
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("animation_{}", animation.index())),
                skeleton: skeleton.clone(),
                inverse_bind: inverse_bind.clone(),
                original_to_topo: map.clone(),
                clip: RawClip {
                    joints,
                    default_pose_source: DefaultPoseSource::SkeletonBindPose,
                    ..Default::default()
                },
            });
        }
    }
    Ok(clips)
}

fn check_accessor(a: &gltf::Accessor<'_>, dims: Dimensions, rotation: bool) -> Result<(), String> {
    if a.count() == 0
        || a.dimensions() != dims
        || (a.data_type() != DataType::F32
            && !(rotation && a.normalized() && a.data_type() != DataType::U32))
        || a.view()
            .and_then(|v| v.stride())
            .is_some_and(|s| s < a.size())
        || a.sparse()
            .is_some_and(|s| s.count() == 0 || s.count() > a.count())
    {
        return Err(format!("Invalid animation or skin accessor {}", a.index()));
    }
    Ok(())
}

fn track<T: Copy>(
    times_sec: Vec<f64>,
    mode: Interpolation,
    output: impl Iterator<Item = T>,
) -> Result<RawKeyframeTrack<T>, String> {
    let interpolation = match mode {
        Interpolation::Linear => RawInterpolation::Linear,
        Interpolation::Step => RawInterpolation::Step,
        Interpolation::CubicSpline => RawInterpolation::CubicSpline,
    };
    let mut values: Vec<_> = output.collect();
    let cubic = mode == Interpolation::CubicSpline;
    if times_sec.iter().any(|t| !t.is_finite() || *t < 0.)
        || times_sec.windows(2).any(|t| t[0] >= t[1])
        || values.len() != times_sec.len() * if cubic { 3 } else { 1 }
    {
        return Err("Invalid animation times or value count".into());
    }
    let (in_tangents, out_tangents) = if cubic {
        let column = |i| values.as_chunks::<3>().0.iter().map(|v| v[i]).collect();
        let (incoming, keys, outgoing) = (column(0), column(1), column(2));
        values = keys;
        (Some(incoming), Some(outgoing))
    } else {
        (None, None)
    };
    Ok(RawKeyframeTrack::Sparse {
        times_sec,
        values,
        in_tangents,
        out_tangents,
        interpolation,
    })
}

fn topology(doc: &gltf::Document) -> Result<(RawSkeleton, Vec<Option<u16>>), String> {
    let nodes: Vec<_> = doc.nodes().collect();
    let mut parent = vec![None; nodes.len()];
    for node in &nodes {
        for child in node.children() {
            if parent[child.index()].replace(node.index()).is_some() {
                return Err("Node has multiple parents".into());
            }
        }
    }
    // Include all branches for unskinned rigs. For skins keep animated nodes,
    // joints and their ancestors, even when a spacer is not in skin.joints.
    let mut keep = vec![doc.skins().len() == 0; nodes.len()];
    let mut include = |mut i: usize| {
        while !keep[i] {
            keep[i] = true;
            let Some(p) = parent[i] else { break };
            i = p;
        }
    };
    for skin in doc.skins() {
        for joint in skin.joints() {
            include(joint.index());
        }
    }
    for animation in doc.animations() {
        for channel in animation.channels() {
            if channel.target().property() != Property::MorphTargetWeights {
                include(channel.target().node().index());
            }
        }
    }
    let mut pending: Vec<_> = (0..nodes.len()).filter(|&i| parent[i].is_none()).collect();
    let mut map = vec![None; nodes.len()];
    let mut skeleton = RawSkeleton::default();
    let mut visited = 0;
    while let Some(i) = pending.pop() {
        visited += 1;
        pending.extend(nodes[i].children().map(|child| child.index()));
        if !keep[i] {
            continue;
        }
        let j = skeleton.parents.len();
        if j >= prepose::MAX_JOINTS {
            return Err("Too many joints".into());
        }
        map[i] = Some(j as u16);
        skeleton
            .parents
            .push(parent[i].and_then(|p| map[p]).unwrap_or(NO_PARENT));
        let (t, r, s) = nodes[i].transform().decomposed();
        let rest = Transform::new(
            Vec3::from_array(t),
            Quat::from_array(r),
            Vec3::from_array(s),
        );
        if !rest.is_finite() {
            return Err(format!("Invalid rest transform at node {i}"));
        }
        skeleton.rest_pose.push(rest);
    }
    if visited != nodes.len() {
        return Err("Cycle in node hierarchy".into());
    }
    Ok((skeleton, map))
}

fn inverse_rest(sk: &RawSkeleton) -> Vec<Affine3A> {
    let mut result = Vec::with_capacity(sk.parents.len());
    for (&parent, x) in sk.parents.iter().zip(&sk.rest_pose) {
        // Invert TRS as S^-1 R^-1 T^-1, then append the parent's inverse.
        // A collapsed axis has no inverse. Use identity for singular binds.
        let scale_inv = Vec3::ONE / x.scale;
        let rotation_inv = math::quat_safe_norm(x.rotation, Quat::IDENTITY).conjugate();
        let local = math::affine_mul(
            Affine3A::from_scale(scale_inv),
            math::affine_from_trs(
                math::quat_mul_vec3(rotation_inv, -x.translation),
                rotation_inv,
                Vec3::ONE,
            ),
        );
        let model = if parent == NO_PARENT {
            local
        } else {
            math::affine_mul(local, result[parent as usize])
        };
        result.push(if model.is_finite() {
            model
        } else {
            Affine3A::IDENTITY
        });
    }
    result
}
