//! Live cook, random access, blending and model-space comparison for the browser.
#![forbid(unsafe_code)]

mod rig;

use core::{
    cell::RefCell,
    future::poll_fn,
    pin::Pin,
    task::{Context, Poll, Waker},
};
use glam::{Affine3A, Vec3};
use prepose::{
    AdditivePose, BlendLayer, BlendModeConfig, BoundingSphere, ClipBindingRef, ClipHeader,
    ClipView, LocalPose, PoseAccumulator, PoseBlender, SampleTime, ScaleInheritance, SimdLevel,
    SimdMode, SkeletonView, Transform, local_to_model, math, sample_time_from_seconds_f64,
};
use prepose_cook::{CookReport, PrecisionOutcome, cook};
use std::rc::Rc;
use wasm_bindgen::prelude::*;

fn inheritance(ignore: bool) -> ScaleInheritance {
    if ignore {
        ScaleInheritance::IgnoreParentScale
    } else {
        ScaleInheritance::FullAffine
    }
}

fn positions(models: &[Affine3A]) -> Vec<f32> {
    models
        .iter()
        .flat_map(|m| m.translation.to_array())
        .collect()
}

fn interpolate(frames: &[Vec<Transform>], time: SampleTime, out: &mut LocalPose) {
    let i = time.frame as usize;
    let alpha = time.alpha_f32();
    let mut dst = out.as_mut();
    for (j, (a, b)) in frames[i]
        .iter()
        .zip(&frames[(i + 1) % frames.len()])
        .enumerate()
    {
        dst.set_transform(
            j,
            Transform::new(
                math::vec3_lerp(a.translation, b.translation, alpha),
                math::quat_nlerp(a.rotation, b.rotation, alpha),
                math::vec3_lerp(a.scale, b.scale, alpha),
            ),
        );
    }
}

struct Pipeline {
    scale_inheritance: ScaleInheritance,
    parents: Vec<u16>,
    rest: LocalPose,
    frames: Vec<Vec<Transform>>,
    inverse_bind: Vec<Affine3A>,
    a: LocalPose,
    b: LocalPose,
    twist: AdditivePose,
    acc: PoseAccumulator,
    out: LocalPose,
    decoded: Vec<Affine3A>,
    reference: Vec<Affine3A>,
    root: Vec3,
    scalars: [f32; 3],
    sphere: BoundingSphere,
}

#[derive(Clone, Copy)]
struct Controls {
    seconds: f64,
    blend: f32,
    twist: f32,
}

impl Pipeline {
    fn sample(&mut self, view: ClipView<'_>, time: SampleTime, second: bool) {
        let out = if second { &mut self.b } else { &mut self.a };
        view.sample_pose(
            time,
            ClipBindingRef::Identity {
                joint_count: self.parents.len(),
            },
            Some(self.rest.as_ref()),
            &mut out.as_mut(),
        )
        .unwrap();
    }
    fn evaluate(&mut self, view: ClipView<'_>, controls: Controls, simd_mode: SimdMode) {
        let clock = |t| sample_time_from_seconds_f64(view.header(), t).unwrap_or(SampleTime::ZERO);
        let (a, b) = (clock(controls.seconds), clock(controls.seconds + 0.35));
        let config = BlendModeConfig {
            simd_mode,
            ..Default::default()
        };
        self.root = view.sample_root(a).unwrap().0;
        view.sample_scalars(a, &mut self.scalars).unwrap();
        self.sphere = view
            .segment_bounds(a.frame >> view.header().segment_shift)
            .unwrap();
        for reference in [false, true] {
            if reference {
                interpolate(&self.frames, a, &mut self.a);
                interpolate(&self.frames, b, &mut self.b);
            } else {
                self.sample(view, a, false);
                self.sample(view, b, true);
            }
            let layers = [
                (self.a.as_ref(), 1. - controls.blend),
                (self.b.as_ref(), controls.blend),
            ]
            .map(|(pose, weight)| BlendLayer {
                pose,
                weight,
                joint_mask: None,
                coverage_mask: None,
            });
            let rest = self.rest.as_ref();
            let mut out = self.out.as_mut();
            PoseBlender::blend_layers(&layers, rest, &config, &mut self.acc.as_mut(), &mut out)
                .unwrap();
            PoseBlender::apply_additive_local(
                &mut out,
                self.twist.as_ref(),
                controls.twist,
                None,
                None,
                &config,
            )
            .unwrap();
            let skeleton = SkeletonView {
                parents: &self.parents,
                rest_pose: rest,
                skeleton_hash: view.header().skeleton_hash,
            };
            let models = if reference {
                &mut self.reference
            } else {
                &mut self.decoded
            };
            local_to_model(
                &skeleton,
                out.as_ref(),
                Affine3A::IDENTITY,
                self.scale_inheritance,
                models,
            )
            .unwrap();
        }
    }
    fn digest(&mut self, view: ClipView<'_>, mode: SimdMode) -> blake3::Hash {
        let mut hash = blake3::Hasher::new();
        hash.update(view.as_bytes());
        for seconds in [0., 0.317, 1.125, 1.999, -0.0625] {
            self.evaluate(
                view,
                Controls {
                    seconds,
                    blend: 0.375,
                    twist: 0.625,
                },
                mode,
            );
            for (&model, &bind) in self.decoded.iter().zip(&self.inverse_bind) {
                for value in math::affine_mul(model, bind).to_cols_array() {
                    hash.update(&value.to_le_bytes());
                }
            }
            for value in self.root.to_array().into_iter().chain(self.scalars) {
                hash.update(&value.to_le_bytes());
            }
        }
        hash.finalize()
    }
}

enum Query {
    Frame(Controls),
    Joint(f64, usize),
    Benchmark(f64, u32),
    Verify(Controls),
}
struct State {
    pipeline: Pipeline,
    query: Query,
    joint: Transform,
    hashes: [blake3::Hash; 2],
    depth: u32,
    header: Option<ClipHeader>,
}

/// A validated clip and reusable working buffers for one browser session.
#[wasm_bindgen]
pub struct PreposeSandbox {
    report: Rc<CookReport>,
    state: Rc<RefCell<State>>,
    mounted: Pin<Box<dyn Future<Output = ()>>>,
    controls: Controls,
}

impl core::fmt::Debug for PreposeSandbox {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PreposeSandbox")
            .field("bytes", &self.compressed_bytes())
            .finish_non_exhaustive()
    }
}

// Keep the immutable bytes and their borrowed ClipView together in a pinned
// future. One synchronous poll handles one query. No executor, leaked storage,
// per-frame validation or self-referential pointers are needed.
async fn mount(report: Rc<CookReport>, state: Rc<RefCell<State>>) {
    let view = ClipView::parse(&report.bytes).unwrap();
    state.borrow_mut().header = Some(*view.header());
    state.borrow_mut().depth = view.bfs_schedule().unwrap().max_depth();
    poll_fn(|_| {
        let State {
            pipeline,
            query,
            joint,
            hashes,
            ..
        } = &mut *state.borrow_mut();
        match *query {
            Query::Frame(c) => pipeline.evaluate(view, c, SimdMode::Auto),
            Query::Joint(seconds, i) => {
                let time = sample_time_from_seconds_f64(view.header(), seconds)
                    .unwrap_or(SampleTime::ZERO);
                *joint = view
                    .sample_joint(time, i, Some(pipeline.rest.as_ref().transform(i)))
                    .unwrap();
            }
            Query::Benchmark(seconds, count) => {
                let time = sample_time_from_seconds_f64(view.header(), seconds)
                    .unwrap_or(SampleTime::ZERO);
                for _ in 0..count {
                    pipeline.sample(view, time, false);
                    core::hint::black_box(&pipeline.a);
                }
            }
            Query::Verify(c) => {
                *hashes =
                    [SimdMode::Scalar4, SimdMode::Auto].map(|mode| pipeline.digest(view, mode));
                pipeline.evaluate(view, c, SimdMode::Auto);
            }
        }
        Poll::Pending
    })
    .await
}
impl PreposeSandbox {
    fn run(&mut self, query: Query) {
        self.state.borrow_mut().query = query;
        assert!(
            self.mounted
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        );
    }
    fn header(&self) -> ClipHeader {
        self.state.borrow().header.unwrap()
    }
}

#[wasm_bindgen]
impl PreposeSandbox {
    /// Cook one of the four source rigs and mount the resulting pclip.
    #[wasm_bindgen(constructor)]
    pub fn new(
        rig_id: u32,
        precision_id: u32,
        strip_frames: bool,
        ignore_parent_scale: bool,
    ) -> Self {
        let rig::Source {
            skeleton,
            frames,
            clip,
        } = rig::generate(rig_id);
        let n = skeleton.parents.len();
        let cfg = rig::config(n, precision_id, strip_frames, ignore_parent_scale);
        let report = Rc::new(cook(&skeleton, &clip, &cfg).expect("valid procedural clip"));
        let rest = LocalPose::from_transforms(&skeleton.rest_pose);
        let mut inverse_bind = vec![Affine3A::IDENTITY; n];
        let sk = SkeletonView {
            parents: &skeleton.parents,
            rest_pose: rest.as_ref(),
            skeleton_hash: 0,
        };
        local_to_model(
            &sk,
            rest.as_ref(),
            Affine3A::IDENTITY,
            cfg.scale_inheritance,
            &mut inverse_bind,
        )
        .unwrap();
        // All bind rotations and scales are identity, so inversion is exact.
        for m in &mut inverse_bind {
            m.translation = -m.translation;
        }
        let scale = rig_id == 3;
        let mut twist = AdditivePose::identity(n, scale);
        for i in 1..=3 {
            twist.as_mut().set_rotation(i, rig::rotation(0., 0.4, 0.));
        }
        let pipeline = Pipeline {
            scale_inheritance: cfg.scale_inheritance,
            parents: skeleton.parents,
            rest,
            frames,
            inverse_bind,
            twist,
            a: LocalPose::identity(n, scale),
            b: LocalPose::identity(n, scale),
            out: LocalPose::identity(n, scale),
            acc: PoseAccumulator::new(n, scale),
            decoded: vec![Affine3A::IDENTITY; n],
            reference: vec![Affine3A::IDENTITY; n],
            root: Vec3::ZERO,
            scalars: [0.; 3],
            sphere: BoundingSphere::default(),
        };
        let controls = Controls {
            seconds: 0.,
            blend: 0.,
            twist: 0.,
        };
        let state = Rc::new(RefCell::new(State {
            pipeline,
            query: Query::Frame(controls),
            joint: Transform::IDENTITY,
            hashes: [blake3::Hash::from([0; 32]); 2],
            depth: 0,
            header: None,
        }));
        let mounted = Box::pin(mount(report.clone(), state.clone()));
        let mut sandbox = Self {
            report,
            state,
            mounted,
            controls,
        };
        sandbox.run(Query::Frame(controls));
        sandbox
    }
    /// Evaluate both branches with the FK convention chosen at construction.
    /// The final argument is retained for browser compatibility. Changing scale
    /// inheritance requires cooking a new session with matching bounds.
    pub fn eval_frame(
        &mut self,
        time_sec: f64,
        blend_weight: f32,
        additive_weight: f32,
        _ignore_parent_scale: bool,
    ) {
        self.controls = Controls {
            seconds: time_sec,
            blend: if blend_weight.is_finite() {
                blend_weight.clamp(0., 1.)
            } else {
                0.
            },
            twist: if additive_weight.is_finite() {
                additive_weight.clamp(-1., 1.)
            } else {
                0.
            },
        };
        self.run(Query::Frame(self.controls));
    }
    /// Repeat just the decode kernel to amortize browser timer granularity.
    pub fn benchmark_decode(&mut self, time_sec: f64, repeats: u32) {
        self.run(Query::Benchmark(time_sec, repeats.clamp(1, 256)));
    }
    /// Number of joints in topological order.
    pub fn joint_count(&self) -> usize {
        self.header().joint_count as usize
    }
    /// Parent indices, with 65535 for the pelvis.
    pub fn parents(&self) -> Vec<u16> {
        self.state.borrow().pipeline.parents.clone()
    }
    /// Interleaved model-space XYZ coordinates in metres.
    pub fn decoded_positions(&self) -> Vec<f32> {
        positions(&self.state.borrow().pipeline.decoded)
    }
    /// Model-space XYZ from the original keys.
    pub fn reference_positions(&self) -> Vec<f32> {
        positions(&self.state.borrow().pipeline.reference)
    }
    /// Joint-origin distance after blending and FK, distinct from shell error.
    pub fn per_joint_error_mm(&self) -> Vec<f32> {
        let p = &self.state.borrow().pipeline;
        p.decoded
            .iter()
            .zip(&p.reference)
            .map(|(a, b)| math::vec3_length((a.translation - b.translation).into()) * 1000.)
            .collect()
    }
    /// Active clip A BNDS center and radius.
    pub fn segment_bound_sphere(&self) -> Vec<f32> {
        let s = self.state.borrow().pipeline.sphere;
        s.center.extend(s.radius).to_array().to_vec()
    }
    /// Cycle-local root displacement in metres.
    pub fn root_position(&self) -> Vec<f32> {
        self.state.borrow().pipeline.root.to_array().to_vec()
    }
    /// Morph, left IK, right IK.
    pub fn scalar_values(&self) -> Vec<f32> {
        self.state.borrow().pipeline.scalars.to_vec()
    }
    /// Raw size estimated by the cooker.
    pub fn raw_bytes(&self) -> usize {
        self.report.raw_bytes_estimate
    }
    /// Actual file length including metadata.
    pub fn compressed_bytes(&self) -> usize {
        self.report.total_bytes
    }
    /// Raw estimate divided by file length.
    pub fn compression_ratio(&self) -> f64 {
        self.report.compression_ratio
    }
    /// Maximum measured bone shell error.
    pub fn max_error_mm(&self) -> f64 {
        self.report.max_bone_error_mm()
    }
    /// 99th percentile bone shell error.
    pub fn p99_error_mm(&self) -> f64 {
        self.report.p99_bone_error_mm()
    }
    /// Largest error relative to the corresponding budget.
    pub fn max_normalized_ratio(&self) -> f64 {
        self.report.max_normalized_error_ratio
    }
    /// Whether real-decode verification met the budgets.
    pub fn is_certified(&self) -> bool {
        self.report.precision_outcome == PrecisionOutcome::Certified
    }
    /// Loop period, including the seam interval.
    pub fn duration_sec(&self) -> f64 {
        let h = self.header();
        f64::from(h.logical_frames) / h.sample_rate_f64()
    }
    /// Number of packed segments.
    pub fn segment_count(&self) -> u32 {
        self.header().segment_count
    }
    /// Maximum depth read from BFSL.
    pub fn bfs_max_depth(&self) -> u32 {
        self.state.borrow().depth
    }
    /// Whether the optimizer actually removed keys.
    pub fn is_stripped(&self) -> bool {
        self.header().has_stripped_frames()
    }
    /// Raw clip A local translation and quaternion, empty for an invalid joint.
    pub fn sample_joint_o1(&mut self, time_sec: f64, joint_idx: usize) -> Vec<f32> {
        if joint_idx >= self.joint_count() {
            return Vec::new();
        }
        self.run(Query::Joint(time_sec, joint_idx));
        let t = self.state.borrow().joint;
        t.translation
            .to_array()
            .into_iter()
            .chain(t.rotation.to_array())
            .collect()
    }
    /// Actual backend chosen for this build.
    pub fn auto_backend(&self) -> String {
        format!("{:?}", SimdLevel::resolve(SimdMode::Auto))
    }
    /// Hash decoded skinning, root and scalar samples twice. Empty means mismatch.
    pub fn verify_parity_blake3(&mut self) -> String {
        self.run(Query::Verify(self.controls));
        let [a, b] = self.state.borrow().hashes;
        if a == b {
            a.to_hex().to_string()
        } else {
            String::new()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scale_inheritance_is_fixed_when_cooking_the_session() {
        let positions = [false, true].map(|ignore| {
            let mut rig = PreposeSandbox::new(3, 0, false, ignore);
            rig.eval_frame(0.3, 0., 0., ignore);
            let decoded = rig.decoded_positions();
            let reference = rig.reference_positions();
            rig.eval_frame(0.3, 0., 0., !ignore);
            assert_eq!(decoded, rig.decoded_positions());
            assert_eq!(reference, rig.reference_positions());
            decoded
        });
        assert_ne!(positions[0], positions[1]);
    }

    #[test]
    fn all_rigs_certify_and_agree() {
        std::thread::scope(|scope| {
            for (id, count, frames) in [(0, 24, 75), (1, 65, 120), (2, 128, 64), (3, 24, 75)] {
                scope.spawn(move || {
                    let mut rig = PreposeSandbox::new(id, 0, id == 0, false);
                    assert_eq!(rig.is_stripped(), id == 0);
                    assert!(
                        rig.is_certified(),
                        "rig {id}: {}",
                        rig.max_normalized_ratio()
                    );
                    assert_eq!(rig.joint_count(), count);
                    assert_eq!(rig.header().logical_frames, frames);
                    assert!(rig.bfs_max_depth() > 0);
                    for t in [-0.003, 0.317, rig.duration_sec()] {
                        rig.eval_frame(t, 0.45, 0.8, false);
                        let positions = rig.decoded_positions();
                        assert_eq!(positions.len(), 3 * count);
                        assert!(positions.iter().all(|value| value.is_finite()));
                        assert!(
                            rig.per_joint_error_mm()
                                .iter()
                                .all(|v| v.is_finite() && *v < 2.)
                        );
                        assert!(rig.segment_bound_sphere()[3] > 0.);
                        assert_eq!(rig.sample_joint_o1(t, count - 1).len(), 7);
                    }
                    if id == 0 {
                        for f in 0..frames {
                            rig.eval_frame(f64::from(f) / 30., 0., 0., false);
                            let xyz = rig.reference_positions();
                            assert!(xyz[19 * 3 + 1].min(xyz[23 * 3 + 1]).abs() < 1e-6);
                        }
                    }
                    let before = rig.decoded_positions();
                    assert_eq!(rig.verify_parity_blake3().len(), 64);
                    assert_eq!(before, rig.decoded_positions());
                });
            }
        });
    }
}
