//! Deterministic glTF 2.0 fixture encoder with tightly packed little-endian accessors.
#![forbid(unsafe_code)]

use crate::make_humanoid_fixture;
use prepose::{NO_PARENT, math};
use prepose_cook::RawKeyframeTrack;
use serde_json::{Value, json};

/// Authored fixtures distributed with the regression suite.
#[derive(Clone, Copy, Debug)]
pub enum TestRig {
    /// Skinned, reversed node order and dense 30 Hz motion.
    HumanoidStride,
    /// Two independent unskinned chains with sparse jumps and Hermite scales.
    MechanicalStepSpline,
}

#[derive(Default)]
struct Writer {
    bin: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
    samplers: Vec<Value>,
    channels: Vec<Value>,
}

impl Writer {
    fn floats<const N: usize>(
        &mut self,
        kind: &str,
        rows: impl IntoIterator<Item = [f32; N]>,
    ) -> usize {
        let offset = self.bin.len();
        for row in rows {
            for v in row {
                self.bin.extend(v.to_le_bytes());
            }
        }
        let length = self.bin.len() - offset;
        let index = self.views.len();
        self.views
            .push(json!({"buffer":0,"byteOffset":offset,"byteLength":length}));
        self.accessors.push(
            json!({"bufferView":index,"componentType":5126,"count":length/(4*N),"type":kind}),
        );
        index
    }

    fn times(&mut self, times: &[f32]) -> usize {
        let i = self.floats("SCALAR", times.iter().map(|&t| [t]));
        self.accessors[i]["min"] = json!([times[0]]);
        self.accessors[i]["max"] = json!([times.last().unwrap()]);
        i
    }

    fn channel(
        &mut self,
        node: usize,
        path: &str,
        interpolation: &str,
        input: usize,
        output: usize,
    ) {
        self.channels
            .push(json!({"sampler":self.samplers.len(),"target":{"node":node,"path":path}}));
        self.samplers
            .push(json!({"input":input,"output":output,"interpolation":interpolation}));
    }

    fn finish(self, mut doc: Value, name: &str) -> Vec<u8> {
        doc["asset"] = json!({"version":"2.0","generator":"prepose-bench"});
        doc["scene"] = json!(0);
        doc["buffers"] = json!([{"byteLength":self.bin.len()}]);
        doc["bufferViews"] = Value::Array(self.views);
        doc["accessors"] = Value::Array(self.accessors);
        doc["animations"] =
            json!([{"name":name,"channels":self.channels,"samplers":self.samplers}]);
        let mut json = serde_json::to_vec(&doc).unwrap();
        json.resize(json.len().next_multiple_of(4), b' ');
        let mut glb = b"glTF".to_vec();
        glb.extend(2u32.to_le_bytes());
        glb.extend(((28 + json.len() + self.bin.len()) as u32).to_le_bytes());
        for (tag, bytes) in [(b"JSON", json), (b"BIN\0", self.bin)] {
            glb.extend((bytes.len() as u32).to_le_bytes());
            glb.extend(tag);
            glb.extend(bytes);
        }
        glb
    }
}

/// Build a complete GLB without loading any files or invoking external tools.
pub fn build_test_glb(rig: TestRig) -> Vec<u8> {
    let mut w = Writer::default();
    match rig {
        TestRig::HumanoidStride => {
            let f = make_humanoid_fixture(24, 60, 0x5741_4c4b, false);
            let mut nodes = Vec::new();
            let times = w.times(&(0..60).map(|i| i as f32 / 30.).collect::<Vec<_>>());
            for j in (0..24).rev() {
                let mut node =
                    json!({"translation":f.skeleton.rest_pose[j].translation.to_array()});
                let children: Vec<_> = (0..24)
                    .filter(|&i| f.skeleton.parents[i] == j as u16)
                    .map(|i| 23 - i)
                    .collect();
                if !children.is_empty() {
                    node["children"] = json!(children);
                }
                if f.skeleton.parents[j] == NO_PARENT {
                    node["name"] = json!("Pelvis");
                }
                nodes.push(node);
                if let Some(RawKeyframeTrack::Uniform(q)) = &f.clip.joints[j].rotation {
                    let out = w.floats("VEC4", q.iter().map(|q| q.to_array()));
                    w.channel(23 - j, "rotation", "LINEAR", times, out);
                }
                if let Some(RawKeyframeTrack::Uniform(t)) = &f.clip.joints[j].translation {
                    let out = w.floats("VEC3", t.iter().map(|v| v.to_array()));
                    w.channel(23 - j, "translation", "LINEAR", times, out);
                }
            }
            let ibm = w.floats(
                "MAT4",
                f.inverse_bind
                    .iter()
                    .map(|&m| math::affine_to_mat4(m).to_cols_array()),
            );
            // Attach the skin to a minimal triangle with unsigned-byte joint indices.
            let pos = w.floats("VEC3", [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]);
            w.accessors[pos]["min"] = json!([0, 0, 0]);
            w.accessors[pos]["max"] = json!([1, 1, 0]);
            let indices = w.views.len();
            w.views
                .push(json!({"buffer":0,"byteOffset":w.bin.len(),"byteLength":12}));
            w.bin.extend([0u8; 12]);
            w.accessors
                .push(json!({"bufferView":indices,"componentType":5121,"count":3,"type":"VEC4"}));
            let weights = w.floats("VEC4", [[1., 0., 0., 0.]; 3]);
            for i in [pos, indices, weights] {
                w.views[i]["target"] = json!(34962);
            }
            nodes.push(json!({"mesh":0,"skin":0}));
            w.finish(json!({"nodes":nodes,"scenes":[{"nodes":[23,24]}],
                "skins":[{"joints":(0..24).rev().collect::<Vec<_>>(),"skeleton":23,"inverseBindMatrices":ibm}],
                "meshes":[{"primitives":[{"attributes":{"POSITION":pos,"JOINTS_0":indices,"WEIGHTS_0":weights}}]}]
            }),"humanoid_stride")
        }
        TestRig::MechanicalStepSpline => {
            let nodes: Vec<_> = (0..12)
                .map(|i| {
                    let mut node = json!({"translation":[0.,0.12,0.]});
                    if i % 6 != 0 {
                        node["children"] = json!([i - 1]);
                    }
                    node
                })
                .collect();
            let times = w.times(&[0., 0.5, 1., 1.5, 2.]);
            let t = w.floats("VEC3", [0., 0.2, -0.1, 0.3, 0.].map(|x| [x, 0.12, 0.]));
            w.channel(11, "translation", "STEP", times, t);
            let scale = w.floats(
                "VEC3",
                [1., 1.3, 0.8, 1.2, 1.]
                    .into_iter()
                    .enumerate()
                    .flat_map(|(i, x)| {
                        [
                            if i == 0 { [0.; 3] } else { [-0.25, 0.1, 0.] },
                            [x, 1., 0.9],
                            if i == 4 { [0.; 3] } else { [0.4, 0., 0.1] },
                        ]
                    }),
            );
            w.channel(5, "scale", "CUBICSPLINE", times, scale);
            w.finish(
                json!({"nodes":nodes,"scenes":[{"nodes":[5,11]}]}),
                "mechanical_step_spline",
            )
        }
    }
}
