use super::fixtures::Rig;
use glam::{Affine3A, Mat4};
use prepose::{
    ClipBindingRef, ClipView, LocalPose, SampleTime, ScaleInheritance, SkeletonView, Transform,
    local_to_skinning_matrices,
};

#[derive(Default, Debug)]
pub struct Errors {
    translation: f32,
    rotation: f32,
    scale: f32,
    model: f32,
    skin: f32,
}

fn compare(
    field: &str,
    index: usize,
    actual: &[f32],
    reference: &[f32],
    limit: f32,
    max: &mut f32,
) {
    assert_eq!(actual.len(), reference.len());
    for (lane, (&gpu, &cpu)) in actual.iter().zip(reference).enumerate() {
        let error = (gpu - cpu).abs();
        assert!(
            error < limit,
            "{field}[{index}][{lane}] GPU {gpu}, CPU {cpu}, abs error {error:e}"
        );
        *max = max.max(error);
    }
}

pub struct Output<'a> {
    pub locals: &'a [Transform],
    pub models: Vec<Mat4>,
    pub skins: Vec<Mat4>,
}

impl Output<'_> {
    pub fn check(
        &self,
        rig: &Rig,
        times: &[SampleTime],
        start: usize,
        mode: ScaleInheritance,
        errors: &mut Errors,
    ) {
        let view = ClipView::parse(&rig.bytes).unwrap();
        let rest = LocalPose::from_transforms(&rig.skeleton.rest_pose);
        let skeleton = SkeletonView {
            parents: &rig.skeleton.parents,
            rest_pose: rest.as_ref(),
            skeleton_hash: view.header().skeleton_hash,
        };
        let n = skeleton.parents.len();
        let mut pose = LocalPose::identity(n, true);
        let mut models = vec![Affine3A::IDENTITY; n];
        let mut skin = vec![Mat4::IDENTITY; n];
        let mut maxima = Errors::default();
        for (row, &time) in times.iter().enumerate() {
            view.sample_pose(
                time,
                ClipBindingRef::Identity { joint_count: n },
                Some(rest.as_ref()),
                &mut pose.as_mut(),
            )
            .unwrap();
            local_to_skinning_matrices(
                &skeleton,
                pose.as_ref(),
                Affine3A::IDENTITY,
                Affine3A::IDENTITY,
                mode,
                &rig.inverse_bind,
                &mut models,
                &mut skin,
            )
            .unwrap();
            for j in 0..n {
                let i = start + row * n + j;
                let cpu = pose.as_ref().transform(j);
                let gpu = self.locals[i];
                assert_eq!([gpu._pad0, gpu._pad1], [0.0; 2]);
                compare(
                    "translation",
                    i,
                    &gpu.translation.to_array(),
                    &cpu.translation.to_array(),
                    1e-5,
                    &mut maxima.translation,
                );
                // Direct comparison enforces the CPU hemisphere even for q and -q.
                compare(
                    "rotation",
                    i,
                    &gpu.rotation.to_array(),
                    &cpu.rotation.to_array(),
                    1e-5,
                    &mut maxima.rotation,
                );
                compare(
                    "scale",
                    i,
                    &gpu.scale.to_array(),
                    &cpu.scale.to_array(),
                    1e-5,
                    &mut maxima.scale,
                );
                compare(
                    "model",
                    i,
                    &self.models[i].to_cols_array(),
                    &Mat4::from(models[j]).to_cols_array(),
                    1e-4,
                    &mut maxima.model,
                );
                compare(
                    "skin",
                    i,
                    &self.skins[i].to_cols_array(),
                    &skin[j].to_cols_array(),
                    1e-4,
                    &mut maxima.skin,
                );
            }
        }
        eprintln!("{} {mode:?}, {} times, {maxima:?}", rig.name, times.len());
        errors.translation = errors.translation.max(maxima.translation);
        errors.rotation = errors.rotation.max(maxima.rotation);
        errors.scale = errors.scale.max(maxima.scale);
        errors.model = errors.model.max(maxima.model);
        errors.skin = errors.skin.max(maxima.skin);
    }
}
