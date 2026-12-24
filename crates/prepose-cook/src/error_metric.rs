//! Double-precision shell probes and frozen descendant transforms for rate searches.
use super::*;
#[derive(Clone, Copy, Default)]
pub(crate) struct Point(pub [f64; 3]);
impl From<Vec3> for Point {
    fn from(v: Vec3) -> Self {
        Self(v.to_array().map(f64::from))
    }
}
impl Point {
    pub fn narrow(self) -> Vec3 {
        Vec3::from_array(self.0.map(|x| x as f32))
    }
    pub fn finite(self) -> bool {
        self.0.into_iter().all(f64::is_finite)
    }
    fn dot(self, rhs: Self) -> f64 {
        let [x, y, z] = self.0;
        let [a, b, c] = rhs.0;
        (x * a + y * b) + z * c
    }
    pub fn norm(self) -> f64 {
        math::sqrt_f64(self.dot(self))
    }
}
impl core::ops::Add for Point {
    type Output = Self;
    fn add(self, v: Self) -> Self {
        Self(core::array::from_fn(|i| self.0[i] + v.0[i]))
    }
}
impl core::ops::Sub for Point {
    type Output = Self;
    fn sub(self, v: Self) -> Self {
        Self(core::array::from_fn(|i| self.0[i] - v.0[i]))
    }
}
impl core::ops::Mul<f64> for Point {
    type Output = Self;
    fn mul(self, v: f64) -> Self {
        Self(self.0.map(|x| x * v))
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Affine {
    columns: [Point; 3],
    translation: Point,
}
impl Affine {
    const IDENTITY: Self = Self {
        columns: [
            Point([1., 0., 0.]),
            Point([0., 1., 0.]),
            Point([0., 0., 1.]),
        ],
        translation: Point([0.; 3]),
    };
    pub fn rotation([x, y, z, w]: [f64; 4]) -> Self {
        let k = 2. / ((x * x + y * y) + (z * z + w * w));
        Self {
            columns: [
                Point([
                    1. - k * (y * y + z * z),
                    k * (x * y + w * z),
                    k * (x * z - w * y),
                ]),
                Point([
                    k * (x * y - w * z),
                    1. - k * (x * x + z * z),
                    k * (y * z + w * x),
                ]),
                Point([
                    k * (x * z + w * y),
                    k * (y * z - w * x),
                    1. - k * (x * x + y * y),
                ]),
            ],
            ..Self::IDENTITY
        }
    }
    pub fn apply(self, v: Point) -> Point {
        let [a, b, c] = self.columns;
        let [x, y, z] = v.0;
        a * x + b * y + c * z
    }
    pub fn is_finite(self) -> bool {
        self.translation.finite() && self.columns.into_iter().all(Point::finite)
    }
}
impl Affine {
    fn concat(self, b: Self) -> Self {
        Self {
            columns: b.columns.map(|v| self.apply(v)),
            translation: self.translation + self.apply(b.translation),
        }
    }
}

use core::ops::Range;

pub(crate) fn blend(a: Transform, b: Transform, alpha: f32, step: [bool; 3]) -> Transform {
    if alpha == 0. {
        return a;
    }
    Transform::new(
        if step[T] {
            a.translation
        } else {
            math::vec3_lerp(a.translation, b.translation, alpha)
        },
        if step[R] {
            a.rotation
        } else {
            math::quat_nlerp(a.rotation, b.rotation, alpha)
        },
        if step[S] {
            a.scale
        } else {
            math::vec3_lerp(a.scale, b.scale, alpha)
        },
    )
}
pub(crate) fn reference(b: &preprocess::Bone, t: usize) -> Transform {
    let f = t / 2;
    if t % 2 == 0 {
        b.samples[f]
    } else {
        blend(
            b.samples[f],
            b.samples[(f + 1) % b.samples.len()],
            0.5,
            b.step,
        )
    }
}
// In compensated mode the child receives the rigid parent frame. The shell
// still sees the joint's own scale. Both maps compose without matrix inversion.
#[derive(Clone, Copy)]
struct Maps {
    shell: Affine,
    child: Affine,
}
fn compose(parent: Affine, x: Transform, mode: ScaleInheritance) -> Maps {
    let rigid = Affine {
        translation: Point::from(x.translation),
        ..Affine::rotation(x.rotation.to_array().map(f64::from))
    };
    let mut scaled = rigid;
    for (v, s) in scaled.columns.iter_mut().zip(x.scale.to_array()) {
        *v = *v * s as f64;
    }
    let shell = parent.concat(scaled);
    let child = if mode == ScaleInheritance::FullAffine {
        shell
    } else {
        parent.concat(rigid)
    };
    Maps { shell, child }
}
fn forward(src: &SourceClip, mut sample: impl FnMut(usize) -> Transform) -> Vec<Maps> {
    let mut world: Vec<Maps> = Vec::with_capacity(src.bones.len());
    for (j, b) in src.bones.iter().enumerate() {
        let parent = b.parent.map_or(Affine::IDENTITY, |p| world[p].child);
        world.push(compose(parent, sample(j), src.config.scale_inheritance));
    }
    world
}
pub(crate) fn fk(src: &SourceClip, sample: impl FnMut(usize) -> Transform) -> Vec<Affine> {
    forward(src, sample).into_iter().map(|x| x.shell).collect()
}
pub(crate) fn error(a: Affine, b: Affine, r: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return f64::INFINITY;
    }
    let d = a.translation - b.translation;
    let mut max = d.dot(d);
    for (u, v) in a.columns.into_iter().zip(b.columns) {
        let p = d + (u - v) * r;
        max = max.max(p.dot(p));
    }
    math::sqrt_f64(max)
}
pub(crate) fn matching_endpoints(src: &SourceClip) -> bool {
    let start = fk(src, |j| src.bones[j].samples[0]);
    let end = fk(src, |j| src.bones[j].samples[src.n - 1]);
    src.bones
        .iter()
        .enumerate()
        .all(|(j, b)| error(start[j], end[j], b.shell) <= b.tolerance)
}

/// Nearest resident endpoints for each frame and half-frame of a segment.
pub(crate) fn intervals(n: usize, mask: u32) -> Vec<(usize, usize, f32)> {
    (0..2 * n - 1)
        .map(|t| {
            let left = 31
                - (mask & prepose::format::full_resident_mask((t / 2 + 1) as u8)).leading_zeros()
                    as usize;
            let right = (mask & !prepose::format::full_resident_mask(t.div_ceil(2) as u8))
                .trailing_zeros() as usize;
            let alpha = if left == right {
                0.
            } else {
                (t - 2 * left) as f32 / (2 * (right - left)) as f32
            };
            (left, right, alpha)
        })
        .collect()
}

/// Reference ancestors stay immutable throughout a leaves-to-root search.
pub(crate) struct Grid<'a> {
    src: &'a SourceClip<'a>,
    world: Vec<Vec<Maps>>,
    pub locals: Vec<Vec<Transform>>,
}
impl<'a> Grid<'a> {
    pub fn new(src: &'a SourceClip, times: Range<usize>) -> Self {
        let locals: Vec<Vec<_>> = src
            .bones
            .iter()
            .map(|b| times.clone().map(|t| reference(b, t)).collect())
            .collect();
        let world = (0..times.len())
            .map(|t| forward(src, |j| locals[j][t]))
            .collect();
        Self { src, world, locals }
    }
    pub fn strip_ok(&self, first: usize, mask: u32, n: usize) -> bool {
        intervals(n, mask)
            .into_iter()
            .enumerate()
            .all(|(t, (l, r, a))| {
                if r <= l + 1 {
                    return true;
                }
                let worlds = forward(self.src, |j| {
                    let b = &self.src.bones[j];
                    blend(b.samples[first + l], b.samples[first + r], a, b.step)
                });
                self.src.bones.iter().enumerate().all(|(j, b)| {
                    error(self.world[t][j].shell, worlds[j].shell, b.shell)
                        <= self.src.config.strip_tolerance_factor as f64 * b.tolerance
                })
            })
    }
    pub fn cache(&self, j: usize) -> Cache<'_> {
        let mut nodes = vec![(j, 0)];
        let mut i = 0;
        while i < nodes.len() {
            let b = nodes[i].0;
            nodes.extend(self.src.bones[b].children.iter().map(|&c| (c, i)));
            i += 1;
        }
        let mut relative = Vec::with_capacity(nodes.len() * self.world.len());
        let mode = self.src.config.scale_inheritance;
        for (t, _) in self.world.iter().enumerate() {
            let base = relative.len();
            relative.push(Maps {
                shell: Affine::IDENTITY,
                child: Affine::IDENTITY,
            });
            for &(d, p) in &nodes[1..] {
                relative.push(compose(relative[base + p].child, self.locals[d][t], mode));
            }
        }
        Cache {
            src: self.src,
            world: &self.world,
            nodes,
            relative,
        }
    }
}
pub(crate) struct Cache<'a> {
    src: &'a SourceClip<'a>,
    world: &'a [Vec<Maps>],
    nodes: Vec<(usize, usize)>,
    relative: Vec<Maps>,
}
impl Cache<'_> {
    pub fn ratio(&self, mut local: impl FnMut(usize) -> Transform) -> f64 {
        let mut rho = 0_f64;
        let b = &self.src.bones[self.nodes[0].0];
        for (t, world) in self.world.iter().enumerate() {
            let parent = b.parent.map_or(Affine::IDENTITY, |p| world[p].child);
            let candidate = compose(parent, local(t), self.src.config.scale_inheritance);
            for (idx, &(j, _)) in self.nodes.iter().enumerate() {
                let joint = &self.src.bones[j];
                let model = if idx == 0 {
                    candidate.shell
                } else {
                    candidate
                        .child
                        .concat(self.relative[t * self.nodes.len() + idx].shell)
                };
                rho = rho.max(error(world[j].shell, model, joint.shell) / joint.tolerance);
            }
        }
        rho
    }
}

pub(crate) fn extent(m: Affine, r: f64) -> (Point, f64) {
    // Largest singular value bounded by sqrt(max row sum of |A^T A|).
    let bound = m
        .columns
        .map(|a| m.columns.map(|b| a.dot(b).abs()).into_iter().sum::<f64>())
        .into_iter()
        .fold(0., f64::max);
    (m.translation, math::sqrt_f64(bound) * r)
}
