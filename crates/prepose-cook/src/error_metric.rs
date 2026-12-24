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
impl From<glam::Affine3A> for Affine {
    fn from(m: glam::Affine3A) -> Self {
        let col = |v: glam::Vec3A| Point::from(Vec3::from(v));
        let a = m.matrix3;
        Self {
            columns: [a.x_axis, a.y_axis, a.z_axis].map(col),
            translation: col(m.translation),
        }
    }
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
// In compensated mode (Maya `segmentScaleCompensate`), a child's local
// translation is scaled by its direct parent's local scale (so limbs stay
// attached), while child orientation and scale compose against the parent's
// rigid frame without inheriting parent shear.
#[derive(Clone, Copy)]
pub(crate) struct Maps {
    pub shell: Affine,
    child: Affine,
    local_scale: [f64; 3],
}
pub(crate) const fn working_bytes_per_bone_frame() -> usize {
    4 * size_of::<Maps>() + 5 * size_of::<Transform>() + 3 * size_of::<Value>()
}
impl Maps {
    const IDENTITY: Self = Self {
        shell: Affine::IDENTITY,
        child: Affine::IDENTITY,
        local_scale: [1.0; 3],
    };
}
fn compose(parent: Maps, x: Transform, mode: ScaleInheritance) -> Maps {
    let local_scale = x.scale.to_array().map(f64::from);
    let t_local = if mode == ScaleInheritance::IgnoreParentScale {
        let t = Point::from(x.translation);
        Point([
            t.0[0] * parent.local_scale[0],
            t.0[1] * parent.local_scale[1],
            t.0[2] * parent.local_scale[2],
        ])
    } else {
        Point::from(x.translation)
    };
    let rigid = Affine {
        translation: t_local,
        ..Affine::rotation(x.rotation.to_array().map(f64::from))
    };
    let mut scaled = rigid;
    for (v, s) in scaled.columns.iter_mut().zip(local_scale) {
        *v = *v * s;
    }
    let shell = parent.child.concat(scaled);
    let child = if mode == ScaleInheritance::FullAffine {
        shell
    } else {
        parent.child.concat(rigid)
    };
    Maps {
        shell,
        child,
        local_scale,
    }
}
pub(crate) fn forward(
    src: &SourceClip,
    world: &mut Vec<Maps>,
    mut sample: impl FnMut(usize) -> Transform,
) {
    world.clear();
    append_frame(src, world, &mut sample);
}
fn append_frame(
    src: &SourceClip,
    world: &mut Vec<Maps>,
    mut sample: impl FnMut(usize) -> Transform,
) {
    let base = world.len();
    for (j, b) in src.bones.iter().enumerate() {
        let parent = b.parent.map_or(Maps::IDENTITY, |p| world[base + p]);
        world.push(compose(parent, sample(j), src.config.scale_inheritance));
    }
}
pub(crate) fn fk(src: &SourceClip, sample: impl FnMut(usize) -> Transform) -> Vec<Affine> {
    let mut world = Vec::with_capacity(src.bones.len());
    forward(src, &mut world, sample);
    world.into_iter().map(|x| x.shell).collect()
}
pub(crate) fn error(a: Affine, b: Affine, r: f64) -> f64 {
    let d = a.translation - b.translation;
    let diff = core::array::from_fn(|i| a.columns[i] - b.columns[i]);
    // For every |p| <= r, |d + E p| <= |d| + r sqrt(||E^T E||_inf).
    let e = d.norm() + r * spectral_bound(diff);
    if e.is_finite() { e } else { f64::INFINITY }
}

pub(crate) fn additive_error(src: &SourceClip, a: Quat, b: Quat, r: f64) -> f64 {
    if src.raw.additive_mode == AdditiveMode::None || a == b {
        return 0.;
    }
    let half = |q| {
        Affine::rotation(
            math::quat_nlerp(Quat::IDENTITY, q, 0.5)
                .to_array()
                .map(f64::from),
        )
    };
    error(half(a), half(b), r)
}

pub(crate) fn matching_endpoints(src: &SourceClip) -> bool {
    let last = src.n - 1;
    [false, true].into_iter().all(|mid| {
        let local = |j: usize, f: usize| {
            let b = &src.bones[j];
            if mid {
                blend(b.samples[last - 1], b.samples[f], 0.5, b.step)
            } else {
                b.samples[f]
            }
        };
        let start = fk(src, |j| local(j, 0));
        let end = fk(src, |j| local(j, last));
        src.bones.iter().enumerate().all(|(j, b)| {
            let a = local(j, 0);
            let z = local(j, last);
            same_signs(a.scale, z.scale)
                && error(start[j], end[j], b.shell)
                    .max(additive_error(src, a.rotation, z.rotation, b.shell))
                    < 0.25 * b.tolerance
        })
    })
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
    world: Vec<Maps>,
    scratch: Vec<Maps>,
    pub locals: Vec<Vec<Transform>>,
}
impl<'a> Grid<'a> {
    pub fn new(src: &'a SourceClip, times: Range<usize>) -> Self {
        let locals: Vec<Vec<_>> = src
            .bones
            .iter()
            .map(|b| times.clone().map(|t| reference(b, t)).collect())
            .collect();
        let mut world = Vec::with_capacity(times.len() * src.bones.len());
        for (t, _) in times.enumerate() {
            append_frame(src, &mut world, |j| locals[j][t]);
        }
        Self {
            src,
            world,
            locals,
            scratch: Vec::new(),
        }
    }
    pub fn strip_ok(&mut self, first: usize, mask: u32, n: usize) -> bool {
        intervals(n, mask)
            .into_iter()
            .enumerate()
            .all(|(t, (l, r, a))| {
                if r <= l + 1 {
                    return true;
                }
                let mut valid = true;
                forward(self.src, &mut self.scratch, |j| {
                    let b = &self.src.bones[j];
                    let x = blend(b.samples[first + l], b.samples[first + r], a, b.step);
                    let original = self.locals[j][t];
                    if t % 2 == 0 {
                        valid &= scale_ok(x.scale, original.scale, self.src.config.scale_floor);
                    }
                    valid &= additive_error(self.src, original.rotation, x.rotation, b.shell)
                        <= self.src.config.strip_tolerance_factor as f64 * b.tolerance;
                    x
                });
                valid
                    && self.src.bones.iter().enumerate().all(|(j, b)| {
                        error(
                            self.world[t * self.src.bones.len() + j].shell,
                            self.scratch[j].shell,
                            b.shell,
                        ) <= self.src.config.strip_tolerance_factor as f64 * b.tolerance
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
        Cache {
            grid: self,
            sub_maps: if self.src.config.scale_inheritance == ScaleInheritance::IgnoreParentScale {
                vec![Maps::IDENTITY; nodes.len()]
            } else {
                Vec::new()
            },
            nodes,
            relative: Vec::new(),
        }
    }
}
pub(crate) struct Cache<'a> {
    grid: &'a Grid<'a>,
    nodes: Vec<(usize, usize)>,
    relative: Vec<Affine>,
    sub_maps: Vec<Maps>,
}
impl Cache<'_> {
    /// Above the cap only the fact that the probe failed is meaningful.
    pub fn ratio_capped(&mut self, cap: f64, local: impl FnMut(usize) -> Transform) -> f64 {
        self.measure(cap, local, |_| {})
    }
    pub fn offenders(&mut self, local: impl FnMut(usize) -> Transform) -> Vec<usize> {
        let mut failed = Vec::new();
        self.measure(f64::INFINITY, local, |j| failed.push(j));
        failed.sort_unstable();
        failed.dedup();
        failed
    }
    fn measure(
        &mut self,
        cap: f64,
        mut local: impl FnMut(usize) -> Transform,
        mut fail: impl FnMut(usize),
    ) -> f64 {
        let mut rho = 0_f64;
        let src = self.grid.src;
        let root = self.nodes[0].0;
        let b = &src.bones[root];
        let mode = src.config.scale_inheritance;
        let stride = self.nodes.len() - 1;
        for (t, world) in self.grid.world.chunks_exact(src.bones.len()).enumerate() {
            let parent = b.parent.map_or(Maps::IDENTITY, |p| world[p]);
            let x = local(t);
            let candidate = compose(parent, x, mode);
            let own = error(world[root].shell, candidate.shell, b.shell).max(additive_error(
                src,
                self.grid.locals[root][t].rotation,
                x.rotation,
                b.shell,
            )) / b.tolerance;
            if own > cap {
                return own;
            }
            if own > 1. {
                fail(root);
            }
            rho = rho.max(own);
            if stride == 0 {
                continue;
            }
            let base = t * stride;
            if mode == ScaleInheritance::IgnoreParentScale {
                self.sub_maps[0] = candidate;
            }
            for (idx, &(j, p)) in self.nodes[1..].iter().enumerate() {
                let joint = &src.bones[j];
                let model = if mode == ScaleInheritance::FullAffine {
                    // Probes visit a prefix of the grid. Extend that prefix only after
                    // the joint itself passed, especially for whole-clip folding.
                    if self.relative.len() == base + idx {
                        if self.relative.is_empty() {
                            self.relative
                                .reserve(stride * self.grid.locals[root].len().min(63));
                        }
                        let mut parent = Maps::IDENTITY;
                        if p != 0 {
                            parent.child = self.relative[base + p - 1];
                        }
                        self.relative
                            .push(compose(parent, self.grid.locals[j][t], mode).shell);
                    }
                    candidate.child.concat(self.relative[base + idx])
                } else {
                    self.sub_maps[idx + 1] =
                        compose(self.sub_maps[p], self.grid.locals[j][t], mode);
                    self.sub_maps[idx + 1].shell
                };
                let ratio = error(world[j].shell, model, joint.shell) / joint.tolerance;
                if ratio > cap {
                    return ratio;
                }
                if ratio > 1. {
                    fail(j);
                }
                rho = rho.max(ratio);
            }
        }
        rho
    }
}

fn same_signs(a: Vec3, b: Vec3) -> bool {
    a.to_array().map(f32::is_sign_negative) == b.to_array().map(f32::is_sign_negative)
}
pub(crate) fn scale_ok(v: Vec3, original: Vec3, min: f32) -> bool {
    v.abs().min_element() >= min && same_signs(v, original)
}
fn spectral_bound(columns: [Point; 3]) -> f64 {
    let [a, b, c] = columns;
    let ab = a.dot(b).abs();
    let ac = a.dot(c).abs();
    let bc = b.dot(c).abs();
    // Every non-finite matrix entry contaminates its column's squared
    // length. Check these before max(), which can suppress a NaN.
    let (aa, bb, cc) = (a.dot(a), b.dot(b), c.dot(c));
    if !(aa.is_finite() && bb.is_finite() && cc.is_finite()) {
        return f64::INFINITY;
    }
    let bound = (aa + ab + ac).max(ab + bb + bc).max(ac + bc + cc);
    math::sqrt_f64(bound)
}
pub(crate) fn extent(m: Affine, r: f64) -> (Point, f64) {
    (m.translation, spectral_bound(m.columns) * r)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nonfinite_columns_cannot_be_hidden_by_the_spectral_maximum() {
        for column in 0..3 {
            let mut model = Affine::IDENTITY;
            model.columns[column].0[0] = f64::NAN;
            assert_eq!(error(model, Affine::IDENTITY, 0.03), f64::INFINITY);
        }
    }

    #[test]
    fn shell_covers_negative_axis_when_positive_errors_cancel() {
        let mut m = Affine::IDENTITY;
        m.translation.0[0] = 0.00009;
        m.columns[0].0[0] = 0.995;
        assert!(error(m, Affine::IDENTITY, 0.03) >= 0.00024);
    }
}
