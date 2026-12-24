//! Fast-path LOD forward kinematics, mapped skinning palettes, and dual-quaternion export.
//!
//! Use [`local_to_model`] or [`local_to_skinning_matrices`] for full-rig evaluation,
//! `CompiledLodMask` + [`local_to_model_lod`] for far-LOD crowd fast lanes,
//! [`local_to_skinning_matrices_mapped`] / [`local_to_skinning_affines_mapped`] for
//! glTF/mesh-order joint palettes, and [`local_to_dual_quats`] for rigid DQS skinning.
//!
//! # Far-LOD ancestor closure example
//!
//! ```
//! # #[cfg(feature = "alloc")] {
//! use glam::{Affine3A, Quat, Vec3};
//! use prepose::{
//!     CompiledLodMask, LocalPose, NO_PARENT, ScaleInheritance, SkeletonView, Transform,
//!     local_to_model_lod,
//! };
//!
//! let parents = [NO_PARENT, 0, 1, 0];
//! let rest_transforms = [
//!     Transform::IDENTITY,
//!     Transform::new(Vec3::Y, Quat::IDENTITY, Vec3::ONE),
//!     Transform::new(Vec3::Y, Quat::IDENTITY, Vec3::ONE),
//!     Transform::new(Vec3::X, Quat::IDENTITY, Vec3::ONE),
//! ];
//! let rest = LocalPose::from_transforms(&rest_transforms);
//! let sk = SkeletonView { parents: &parents, rest_pose: rest.as_ref(), skeleton_hash: 0 };
//!
//! // Compile only joint 2 and its ancestors [0, 1, 2], skipping branch 3.
//! let lod = CompiledLodMask::compile(&parents, &[2])?;
//! assert_eq!(lod.active_joints(), &[0, 1, 2]);
//!
//! let mut models = [Affine3A::IDENTITY; 4];
//! local_to_model_lod(
//!     &sk,
//!     rest.as_ref(),
//!     lod.active_joints(),
//!     Affine3A::IDENTITY,
//!     ScaleInheritance::FullAffine,
//!     &mut models,
//! )?;
//! assert_eq!(Vec3::from(models[2].translation), Vec3::Y * 2.0);
//! # }
//! # Ok::<(), prepose::FkError>(())
//! ```

use crate::{NO_PARENT, math};
#[cfg(feature = "alloc")]
use alloc::boxed::Box;
use glam::{Affine3A, Mat4, Quat, Vec3, Vec3A};

use crate::error::FkError;
use crate::types::{DualQuat, LocalPoseRef, ScaleInheritance, SkeletonView};

/// Precompiled active-joint ancestor closure for fast far-LOD partial FK.
#[cfg(feature = "alloc")]
#[cfg_attr(docsrs, doc(cfg(feature = "alloc")))]
#[derive(Clone, Debug)]
pub struct CompiledLodMask {
    /// Active DFS joint indices in topological parent-before-child order.
    pub active_joints: Box<[u16]>,
}

#[cfg(feature = "alloc")]
impl CompiledLodMask {
    /// Mark the supplied leaves and all ancestors, retaining skeleton order.
    pub fn compile(parents: &[u16], active_leaves: &[u16]) -> Result<Self, FkError> {
        validate_topology(parents)?;
        let mut active = alloc::vec![false; parents.len()];
        for &leaf in active_leaves {
            check_bone(leaf, parents.len())?;
            let mut j = leaf as usize;
            while !active[j] {
                active[j] = true;
                let parent = parents[j];
                if parent == NO_PARENT {
                    break;
                }
                j = parent as usize;
            }
        }
        // Only u16 leaves and their lower-indexed ancestors can be active.
        let active_joints = active
            .into_iter()
            .enumerate()
            .filter_map(|(j, used)| used.then_some(j as u16))
            .collect();
        Ok(Self { active_joints })
    }

    /// Sorted ancestor-closed joint indices for [`local_to_model_lod`].
    pub fn active_joints(&self) -> &[u16] {
        &self.active_joints
    }
}

fn validate_topology(parents: &[u16]) -> Result<(), FkError> {
    for (joint, &parent) in parents.iter().enumerate() {
        if parent != NO_PARENT && parent as usize >= joint {
            return Err(FkError::InvalidTopology { joint, parent });
        }
    }
    Ok(())
}

fn check_len(expected: usize, actual: usize) -> Result<(), FkError> {
    if expected != actual {
        return Err(FkError::LengthMismatch { expected, actual });
    }
    Ok(())
}

fn check_bone(bone: u16, skeleton_len: usize) -> Result<(), FkError> {
    if bone as usize >= skeleton_len {
        return Err(FkError::PaletteBoneOutOfBounds { bone, skeleton_len });
    }
    Ok(())
}

fn validate_models(
    parents: &[u16],
    locals: LocalPoseRef<'_>,
    models: &[Affine3A],
) -> Result<(), FkError> {
    check_len(parents.len(), locals.joint_count())?;
    check_len(parents.len(), models.len())?;
    validate_topology(parents)
}

/// Compute model transforms for the full skeleton in topological order.
pub fn local_to_model(
    skeleton: &SkeletonView<'_>,
    locals: LocalPoseRef<'_>,
    character_root: Affine3A,
    scale_inheritance: ScaleInheritance,
    models: &mut [Affine3A],
) -> Result<(), FkError> {
    validate_models(skeleton.parents, locals, models)?;
    evaluate(
        skeleton.parents,
        locals,
        0..locals.joint_count(),
        character_root,
        scale_inheritance,
        models,
    );
    Ok(())
}

/// Evaluate a sorted, ancestor-closed subset, leaving inactive model slots unchanged.
pub fn local_to_model_lod(
    skeleton: &SkeletonView<'_>,
    locals: LocalPoseRef<'_>,
    active_joints: &[u16],
    character_root: Affine3A,
    scale_inheritance: ScaleInheritance,
    models: &mut [Affine3A],
) -> Result<(), FkError> {
    validate_models(skeleton.parents, locals, models)?;
    for (i, &bone) in active_joints.iter().enumerate() {
        check_bone(bone, skeleton.parents.len())?;
        let joint = bone as usize;
        let parent = skeleton.parents[joint];
        if (i != 0 && active_joints[i - 1] >= bone)
            || (parent != NO_PARENT && active_joints[..i].binary_search(&parent).is_err())
        {
            return Err(FkError::InvalidTopology { joint, parent });
        }
    }
    evaluate(
        skeleton.parents,
        locals,
        active_joints.iter().copied().map(usize::from),
        character_root,
        scale_inheritance,
        models,
    );
    Ok(())
}

// Reuse output slots for character-space frames until every child has read its
// parent. This preserves quaternion signs and rotations even on collapsed axes.
fn store_frame(slot: &mut Affine3A, position: Vec3, q: Quat) {
    slot.translation = position.into();
    slot.matrix3.x_axis = Vec3A::new(q.x, q.y, q.z);
    slot.matrix3.y_axis.x = q.w;
}

fn frame_rotation(slot: &Affine3A) -> Quat {
    let v = slot.matrix3.x_axis;
    Quat::from_xyzw(v.x, v.y, v.z, slot.matrix3.y_axis.x)
}

fn frames(
    parents: &[u16],
    locals: LocalPoseRef<'_>,
    joints: impl Iterator<Item = usize>,
    models: &mut [Affine3A],
) {
    for j in joints {
        let parent = parents[j];
        let t = locals.translation(j);
        let q = locals.rotation(j);
        if parent == NO_PARENT {
            store_frame(&mut models[j], t, q);
        } else {
            let p = parent as usize;
            let pq = frame_rotation(&models[p]);
            let position =
                Vec3::from(models[p].translation) + math::quat_mul_vec3(pq, locals.scale(p) * t);
            let rotation = math::quat_safe_norm(math::quat_mul(pq, q), pq);
            store_frame(&mut models[j], position, rotation);
        }
    }
}

fn evaluate(
    parents: &[u16],
    locals: LocalPoseRef<'_>,
    joints: impl Iterator<Item = usize> + Clone,
    root: Affine3A,
    inheritance: ScaleInheritance,
    models: &mut [Affine3A],
) {
    match inheritance {
        ScaleInheritance::FullAffine => {
            for j in joints {
                let parent = parents[j];
                let frame = if parent == NO_PARENT {
                    root
                } else {
                    models[parent as usize]
                };
                let t = locals.transform(j);
                models[j] = math::affine_mul(
                    frame,
                    math::affine_from_trs(t.translation, t.rotation, t.scale),
                );
            }
        }
        ScaleInheritance::IgnoreParentScale => {
            frames(parents, locals, joints.clone(), models);
            for j in joints {
                let model = math::affine_from_trs(
                    models[j].translation.into(),
                    frame_rotation(&models[j]),
                    locals.scale(j),
                );
                models[j] = if root == Affine3A::IDENTITY {
                    model
                } else {
                    math::affine_mul(root, model)
                };
            }
        }
    }
}

fn validate_palette(
    n: usize,
    palette: Option<&[u16]>,
    inverse_bind: &[Affine3A],
    out_len: usize,
) -> Result<(), FkError> {
    let slots = palette.map_or(n, |bones| bones.len());
    check_len(slots, inverse_bind.len())?;
    check_len(slots, out_len)?;
    if let Some(bones) = palette {
        for &bone in bones {
            check_bone(bone, n)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn skin<T>(
    skeleton: &SkeletonView<'_>,
    locals: LocalPoseRef<'_>,
    character_root: Affine3A,
    space_from_world: Affine3A,
    scale_inheritance: ScaleInheritance,
    palette: Option<&[u16]>,
    inverse_bind: &[Affine3A],
    model_scratch: &mut [Affine3A],
    out: &mut [T],
    convert: impl Fn(Affine3A) -> T,
) -> Result<(), FkError> {
    validate_palette(skeleton.parents.len(), palette, inverse_bind, out.len())?;
    local_to_model(
        skeleton,
        locals,
        character_root,
        scale_inheritance,
        model_scratch,
    )?;
    for (slot, dst) in out.iter_mut().enumerate() {
        let bone = palette.map_or(slot, |bones| bones[slot] as usize);
        let bound = math::affine_mul(model_scratch[bone], inverse_bind[slot]);
        *dst = convert(math::affine_mul(space_from_world, bound));
    }
    Ok(())
}

/// Compute full-skeleton GPU skinning [`Mat4`] palette (`space_from_world * model[j] * inv_bind[j]`).
#[allow(clippy::too_many_arguments)]
pub fn local_to_skinning_matrices(
    skeleton: &SkeletonView<'_>,
    locals: LocalPoseRef<'_>,
    character_root: Affine3A,
    space_from_world: Affine3A,
    scale_inheritance: ScaleInheritance,
    inverse_bind: &[Affine3A],
    model_scratch: &mut [Affine3A],
    out: &mut [Mat4],
) -> Result<(), FkError> {
    skin(
        skeleton,
        locals,
        character_root,
        space_from_world,
        scale_inheritance,
        None,
        inverse_bind,
        model_scratch,
        out,
        math::affine_to_mat4,
    )
}

/// Compute mapped/subset/reordered GPU skinning [`Mat4`] palette (`out[slot] = space * model[palette[slot]] * inv_bind[slot]`).
#[allow(clippy::too_many_arguments)]
pub fn local_to_skinning_matrices_mapped(
    skeleton: &SkeletonView<'_>,
    locals: LocalPoseRef<'_>,
    character_root: Affine3A,
    space_from_world: Affine3A,
    scale_inheritance: ScaleInheritance,
    palette_bones: &[u16],
    inverse_bind: &[Affine3A],
    model_scratch: &mut [Affine3A],
    out: &mut [Mat4],
) -> Result<(), FkError> {
    skin(
        skeleton,
        locals,
        character_root,
        space_from_world,
        scale_inheritance,
        Some(palette_bones),
        inverse_bind,
        model_scratch,
        out,
        math::affine_to_mat4,
    )
}

/// Compute mapped/subset/reordered GPU skinning [`Affine3A`] palette.
#[allow(clippy::too_many_arguments)]
pub fn local_to_skinning_affines_mapped(
    skeleton: &SkeletonView<'_>,
    locals: LocalPoseRef<'_>,
    character_root: Affine3A,
    space_from_world: Affine3A,
    scale_inheritance: ScaleInheritance,
    palette_bones: &[u16],
    inverse_bind: &[Affine3A],
    model_scratch: &mut [Affine3A],
    out: &mut [Affine3A],
) -> Result<(), FkError> {
    skin(
        skeleton,
        locals,
        character_root,
        space_from_world,
        scale_inheritance,
        Some(palette_bones),
        inverse_bind,
        model_scratch,
        out,
        core::convert::identity,
    )
}

/// Export unit [`DualQuat`] skinning transforms for rigid (unit-scale) skeletons.
#[allow(clippy::too_many_arguments)]
pub fn local_to_dual_quats(
    skeleton: &SkeletonView<'_>,
    locals: LocalPoseRef<'_>,
    character_root: Affine3A,
    space_from_world: Affine3A,
    palette_bones: &[u16],
    inverse_bind: &[Affine3A],
    model_scratch: &mut [Affine3A],
    out: &mut [DualQuat],
) -> Result<(), FkError> {
    let n = skeleton.parents.len();
    validate_models(skeleton.parents, locals, model_scratch)?;
    validate_palette(n, Some(palette_bones), inverse_bind, out.len())?;
    for j in 0..n {
        let q = locals.rotation(j);
        if !locals.translation(j).is_finite()
            || !q.is_finite()
            || (math::quat_dot(q, q) - 1.0).abs() > 1e-2
        {
            return Err(FkError::UnsupportedScaleForDualQuat);
        }
        if !locals.all_scales_unit() {
            let scale = locals.scale(j);
            if !scale.is_finite() || (scale - Vec3::ONE).abs().max_element() > 1e-5 {
                return Err(FkError::UnsupportedScaleForDualQuat);
            }
        }
    }
    for matrix in [character_root, space_from_world]
        .iter()
        .chain(inverse_bind)
    {
        if !is_rigid(matrix) {
            return Err(FkError::UnsupportedScaleForDualQuat);
        }
    }
    // Keep the signed local quaternion product through palette composition.
    // Extracting a fresh quaternion per final matrix can flip adjacent bones.
    let root_q = rigid_rotation(&character_root);
    let space_q = rigid_rotation(&space_from_world);
    frames(skeleton.parents, locals, 0..n, model_scratch);
    for (slot, &bone) in palette_bones.iter().enumerate() {
        let frame = &model_scratch[bone as usize];
        let q = frame_rotation(frame);
        let model_q = math::quat_mul(root_q, q);
        let bound_q = math::quat_mul(model_q, rigid_rotation(&inverse_bind[slot]));
        let rotation = math::quat_mul(space_q, bound_q);
        let model = math::affine_mul(
            character_root,
            math::affine_from_trs(frame.translation.into(), q, Vec3::ONE),
        );
        let skin = math::affine_mul(
            space_from_world,
            math::affine_mul(model, inverse_bind[slot]),
        );
        out[slot] = math::dual_quat_from_tr(skin.translation.into(), rotation);
    }
    Ok(())
}

fn is_rigid(a: &Affine3A) -> bool {
    const EPS: f32 = 1e-3;
    let x = Vec3::from(a.matrix3.x_axis);
    let y = Vec3::from(a.matrix3.y_axis);
    let z = Vec3::from(a.matrix3.z_axis);
    a.translation.is_finite()
        && [x, y, z]
            .into_iter()
            .all(|v| (math::vec3_length_sq(v) - 1.0).abs() <= EPS)
        && math::vec3_dot(x, y).abs() <= EPS
        && math::vec3_dot(x, z).abs() <= EPS
        && math::vec3_dot(y, z).abs() <= EPS
        && (math::vec3_dot(math::vec3_cross(x, y), z) - 1.0).abs() <= EPS
}

// Shepperd's method. Choose the largest squared component to keep the
// denominator well conditioned, including rotations at half a turn.
fn rigid_rotation(a: &Affine3A) -> Quat {
    let x = a.matrix3.x_axis;
    let y = a.matrix3.y_axis;
    let z = a.matrix3.z_axis;
    let trace = x.x + y.y + z.z;
    let largest = x.x.max(y.y).max(z.z);
    let q = if trace >= largest {
        let d = 2.0 * math::sqrt_f32(1.0 + trace);
        Quat::from_xyzw((y.z - z.y) / d, (z.x - x.z) / d, (x.y - y.x) / d, d * 0.25)
    } else if largest == x.x {
        let d = 2.0 * math::sqrt_f32(1.0 + x.x - y.y - z.z);
        Quat::from_xyzw(d * 0.25, (y.x + x.y) / d, (z.x + x.z) / d, (y.z - z.y) / d)
    } else if largest == y.y {
        let d = 2.0 * math::sqrt_f32(1.0 + y.y - x.x - z.z);
        Quat::from_xyzw((y.x + x.y) / d, d * 0.25, (z.y + y.z) / d, (z.x - x.z) / d)
    } else {
        let d = 2.0 * math::sqrt_f32(1.0 + z.z - x.x - y.y);
        Quat::from_xyzw((z.x + x.z) / d, (z.y + y.z) / d, d * 0.25, (x.y - y.x) / d)
    };
    math::quat_safe_norm(q, Quat::IDENTITY)
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;
    use crate::{LocalPose, Transform};
    use ScaleInheritance::*;

    fn skeleton<'a>(parents: &'a [u16], pose: &'a LocalPose) -> SkeletonView<'a> {
        SkeletonView {
            parents,
            rest_pose: pose.as_ref(),
            skeleton_hash: 0,
        }
    }
    fn rigid(t: Vec3, q: Quat) -> Affine3A {
        math::affine_from_trs(t, q, Vec3::ONE)
    }

    #[test]
    fn compensation_preserves_offsets_and_rotation_on_collapsed_axes() {
        let turn = Quat::from_xyzw(0.0, 0.0, 0.6, 0.8);
        let pose = LocalPose::from_transforms(&[
            Transform::new(Vec3::Y, Quat::IDENTITY, Vec3::new(3.0, 1.0, 0.0)),
            Transform::new(Vec3::X, turn, Vec3::ONE),
            Transform::new(Vec3::Z, Quat::IDENTITY, Vec3::ONE),
        ]);
        let sk = skeleton(&[NO_PARENT, 0, 1], &pose);
        let mut models = [Affine3A::IDENTITY; 3];
        local_to_model(
            &sk,
            pose.as_ref(),
            Affine3A::IDENTITY,
            FullAffine,
            &mut models,
        )
        .unwrap();
        let shear =
            |a: Affine3A| math::vec3_dot(a.matrix3.x_axis.into(), a.matrix3.y_axis.into()).abs();
        assert!(shear(models[1]) > 0.5);
        local_to_model(
            &sk,
            pose.as_ref(),
            Affine3A::IDENTITY,
            IgnoreParentScale,
            &mut models,
        )
        .unwrap();
        assert!(shear(models[1]) < 1e-6);
        assert_eq!(models[1], rigid(Vec3::new(3.0, 1.0, 0.0), turn));
        assert_eq!(models[2], rigid(Vec3::new(3.0, 1.0, 1.0), turn));
        let root = math::affine_from_trs(Vec3::Y, turn, Vec3::new(2.0, 1.0, 3.0));
        let expected = models.map(|m| math::affine_mul(root, m));
        local_to_model(&sk, pose.as_ref(), root, IgnoreParentScale, &mut models).unwrap();
        assert_eq!(models, expected);
    }

    #[test]
    fn lod_matches_full_and_preserves_inactive_slots() {
        let parents = [NO_PARENT, 0, 1, 1, 0, 4, NO_PARENT];
        let pose = LocalPose::from_transforms(
            &[Transform::new(
                Vec3::X,
                Quat::from_xyzw(0.6, 0.0, 0.0, 0.8),
                Vec3::new(1.2, 0.8, 1.0),
            ); 7],
        );
        let sk = skeleton(&parents, &pose);
        let lod = CompiledLodMask::compile(&parents, &[6, 3, 3, 5]).unwrap();
        assert_eq!(lod.active_joints(), &[0, 1, 3, 4, 5, 6]);
        let root = rigid(Vec3::Z, Quat::IDENTITY);
        for mode in [FullAffine, IgnoreParentScale] {
            let mut full = [Affine3A::IDENTITY; 7];
            let mut partial = full;
            local_to_model(&sk, pose.as_ref(), root, mode, &mut full).unwrap();
            local_to_model_lod(
                &sk,
                pose.as_ref(),
                lod.active_joints(),
                root,
                mode,
                &mut partial,
            )
            .unwrap();
            for &j in lod.active_joints() {
                assert_eq!(partial[j as usize], full[j as usize]);
            }
            assert_eq!(partial[2], Affine3A::IDENTITY);
            for invalid in [&[0, 3], &[1, 0], &[0, 0], &[0, 7]] {
                assert!(
                    local_to_model_lod(&sk, pose.as_ref(), invalid, root, mode, &mut partial)
                        .is_err()
                );
            }
        }
        assert!(matches!(
            CompiledLodMask::compile(&[0], &[]),
            Err(FkError::InvalidTopology {
                joint: 0,
                parent: 0
            })
        ));
        assert!(matches!(
            CompiledLodMask::compile(&parents, &[7]),
            Err(FkError::PaletteBoneOutOfBounds { bone: 7, .. })
        ));
    }

    #[test]
    fn mapped_palettes_and_dual_quats_transform_the_same_vertices() {
        let q = Quat::from_xyzw(0.0, 0.6, 0.0, 0.8);
        let pose = LocalPose::from_transforms(&[
            Transform::new(Vec3::X, -q, Vec3::ONE),
            Transform::new(Vec3::Y, Quat::from_xyzw(0.8, 0.0, 0.0, 0.6), Vec3::ONE),
            Transform::new(Vec3::Z, q, Vec3::ONE),
        ]);
        let sk = skeleton(&[NO_PARENT, 0, 1], &pose);
        let root = rigid(
            Vec3::new(-2.0, 1.0, 0.5),
            Quat::from_xyzw(0.0, 0.0, 0.8, 0.6),
        );
        let space = rigid(Vec3::Z, q);
        let bind = [
            rigid(Vec3::Y, Quat::from_xyzw(1.0, 0.0, 0.0, 0.0)),
            rigid(Vec3::X, Quat::from_xyzw(0.0, 0.8, 0.0, 0.6)),
        ];
        let palette = [2, 0];
        let mut scratch = [Affine3A::IDENTITY; 3];
        let mut matrices = [Mat4::IDENTITY; 2];
        let mut affines = [Affine3A::IDENTITY; 2];
        let mut dq = [DualQuat::IDENTITY; 2];
        local_to_skinning_matrices_mapped(
            &sk,
            pose.as_ref(),
            root,
            space,
            FullAffine,
            &palette,
            &bind,
            &mut scratch,
            &mut matrices,
        )
        .unwrap();
        local_to_skinning_affines_mapped(
            &sk,
            pose.as_ref(),
            root,
            space,
            FullAffine,
            &palette,
            &bind,
            &mut scratch,
            &mut affines,
        )
        .unwrap();
        assert_eq!(matrices, affines.map(math::affine_to_mat4));
        let mut full = [Mat4::IDENTITY; 3];
        local_to_skinning_matrices(
            &sk,
            pose.as_ref(),
            root,
            space,
            FullAffine,
            &[bind[1], Affine3A::IDENTITY, bind[0]],
            &mut scratch,
            &mut full,
        )
        .unwrap();
        assert_eq!(matrices, [full[2], full[0]]);
        local_to_dual_quats(
            &sk,
            pose.as_ref(),
            root,
            space,
            &palette,
            &bind,
            &mut scratch,
            &mut dq,
        )
        .unwrap();
        for (d, m) in dq.into_iter().zip(matrices) {
            let t = math::quat_mul(d.dual, d.real.conjugate());
            for v in [
                Vec3::ZERO,
                Vec3::new(0.35, -0.8, 2.0),
                Vec3::new(-1.0, 3.0, 1.0),
            ] {
                let p = math::quat_mul_vec3(d.real, v) + 2.0 * Vec3::new(t.x, t.y, t.z);
                let expected = m.transform_point3(v);
                assert!((p - expected).abs().max_element() < 1e-5);
            }
        }
        assert_eq!(
            local_to_skinning_matrices_mapped(
                &sk,
                pose.as_ref(),
                root,
                space,
                FullAffine,
                &[0, 3],
                &bind,
                &mut scratch,
                &mut matrices
            ),
            Err(FkError::PaletteBoneOutOfBounds {
                bone: 3,
                skeleton_len: 3
            })
        );
    }

    #[test]
    fn dual_quats_reject_invalid_rigid_inputs_even_off_palette() {
        let id = Affine3A::IDENTITY;
        let mut bad_root = id;
        bad_root.translation.x = f32::INFINITY;
        for (t, q, root) in [
            (Vec3::ZERO, Quat::IDENTITY, bad_root),
            (Vec3::splat(f32::NAN), Quat::IDENTITY, id),
            (Vec3::ZERO, Quat::from_array([f32::NAN; 4]), id),
            (Vec3::ZERO, Quat::from_array([0.0; 4]), id),
            (Vec3::ZERO, Quat::IDENTITY * 1.1, id),
        ] {
            let pose =
                LocalPose::from_transforms(&[Transform::IDENTITY, Transform::new(t, q, Vec3::ONE)]);
            let sk = skeleton(&[NO_PARENT, 0], &pose);
            assert_eq!(
                local_to_dual_quats(
                    &sk,
                    pose.as_ref(),
                    root,
                    id,
                    &[0],
                    &[id],
                    &mut [id; 2],
                    &mut [DualQuat::IDENTITY]
                ),
                Err(FkError::UnsupportedScaleForDualQuat)
            );
        }
    }

    #[test]
    fn dual_quats_require_rigid_inputs_and_preserve_sign() {
        let id = Affine3A::IDENTITY;
        let export = |scale, root, space, bind| {
            let pose =
                LocalPose::from_transforms(&[Transform::new(Vec3::X, -Quat::IDENTITY, scale)]);
            let sk = skeleton(&[NO_PARENT], &pose);
            let mut out = [DualQuat::IDENTITY];
            local_to_dual_quats(
                &sk,
                pose.as_ref(),
                root,
                space,
                &[0],
                &[bind],
                &mut [id],
                &mut out,
            )
            .map(|()| out[0])
        };
        assert_eq!(export(Vec3::ONE, id, id, id).unwrap().real, -Quat::IDENTITY);
        for scale in [Vec3::new(2.0, 1.0, 1.0), Vec3::new(1.0, -1.0, 1.0)] {
            let bad = math::affine_from_trs(Vec3::ZERO, Quat::IDENTITY, scale);
            for result in [
                export(scale, id, id, id),
                export(Vec3::ONE, bad, id, id),
                export(Vec3::ONE, id, bad, id),
                export(Vec3::ONE, id, id, bad),
            ] {
                assert_eq!(result, Err(FkError::UnsupportedScaleForDualQuat));
            }
        }
    }
}
