use glam::{Quat, Vec3};
use prepose::{NO_PARENT, Transform, math};
use std::{
    f32::consts::{PI, TAU},
    fs, io,
    path::Path,
};

pub type Case = (&'static str, usize, usize);
pub const CASES: [Case; 4] = [
    ("locomotion_24j_90f", 24, 90),
    ("humanoid_65j_120f", 65, 120),
    ("crowd_128j_64f", 128, 64),
    ("mocap_agile_65j_180f", 65, 180),
];

pub struct SplitMix(pub u64);
impl SplitMix {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn noise(&mut self) -> f32 {
        (self.next() >> 40) as f32 / 8388608.0 - 1.0
    }
}

// Keep the raw baseline densely packed even when native transforms have padding.
#[derive(Clone, Copy)]
pub struct Trs(pub [f32; 10]);
impl Trs {
    pub fn unpack(self) -> Transform {
        Transform::new(
            Vec3::from_slice(&self.0),
            Quat::from_slice(&self.0[3..]),
            Vec3::from_slice(&self.0[7..]),
        )
    }
    fn read(data: &mut &[u8]) -> Self {
        let v = Self(std::array::from_fn(|_| f32::from_bits(word(data))));
        assert!(
            v.0.iter().all(|x| x.is_finite())
                && (v.unpack().rotation.length_squared() - 1.).abs() < 0.01,
            "invalid TRS"
        );
        v
    }
    pub fn write(self, data: &mut Vec<u8>) {
        for x in self.0 {
            data.extend(x.to_le_bytes());
        }
    }
}
impl From<Transform> for Trs {
    fn from(v: Transform) -> Self {
        let [x, y, z] = v.translation.to_array();
        let [a, b, c, d] = v.rotation.to_array();
        let [u, w, h] = v.scale.to_array();
        Self([x, y, z, a, b, c, d, u, w, h])
    }
}
fn word(data: &mut &[u8]) -> u32 {
    let (head, rest) = data.split_at(4);
    *data = rest;
    u32::from_le_bytes(head.try_into().unwrap())
}
pub fn read_dump(path: &Path, n: usize, samples: usize) -> io::Result<Vec<Trs>> {
    let bytes = fs::read(path)?;
    let mut data = bytes.as_slice();
    assert_eq!(
        data.len(),
        8 + samples * n * 40,
        "invalid dump: {}",
        path.display()
    );
    assert_eq!(word(&mut data) as usize, samples);
    assert_eq!(word(&mut data) as usize, n);
    Ok((0..n * samples).map(|_| Trs::read(&mut data)).collect())
}

pub struct Clip {
    pub name: String,
    pub contacts: Vec<usize>,
    pub n: usize,
    pub frames: usize,
    pub parents: Vec<u16>,
    pub radii: Vec<f32>,
    pub rest: Vec<Transform>,
    pub keys: Vec<Trs>,
}
impl Clip {
    pub fn timed_joint(&self) -> usize {
        let target = 37.min(self.n / 2);
        (0..self.n)
            .filter(|&j| {
                self.keys
                    .chunks_exact(self.n)
                    .skip(1)
                    .any(|f| f[j].0 != self.keys[j].0)
            })
            .min_by_key(|&j| j.abs_diff(target))
            .unwrap_or(target)
    }
    pub fn save(&self, dir: &Path) -> io::Result<()> {
        let mut data = b"SCLP".to_vec();
        for x in [1, self.n as u32, self.frames as u32, 30f32.to_bits(), 0] {
            data.extend(x.to_le_bytes());
        }
        for &j in &self.parents {
            data.extend((j as i16 as i32).to_le_bytes());
        }
        for x in &self.radii {
            data.extend(x.to_le_bytes());
        }
        for &v in &self.rest {
            Trs::from(v).write(&mut data);
        }
        for v in &self.keys {
            v.write(&mut data);
        }
        fs::write(dir.join(format!("{}.sclip", self.name)), data)
    }
    pub fn load(path: &Path, manifest: &serde_json::Value) -> io::Result<Self> {
        let name = path.file_stem().unwrap().to_string_lossy().into_owned();
        let bytes = fs::read(path)?;
        let mut data = bytes.as_slice();
        let invalid =
            || io::Error::new(io::ErrorKind::InvalidData, format!("Invalid sclip: {name}"));
        if data.len() < 24
            || word(&mut data) != u32::from_le_bytes(*b"SCLP")
            || word(&mut data) != 1
        {
            return Err(invalid());
        }
        let n = word(&mut data) as usize;
        let frames = word(&mut data) as usize;
        if !(1..=1024).contains(&n)
            || !(2..=1500).contains(&frames)
            || word(&mut data) != 30f32.to_bits()
            || word(&mut data) != 0
            || data.len() != n * (48 + 40 * frames)
        {
            return Err(invalid());
        }
        let parents: Vec<_> = (0..n)
            .map(|j| {
                let p = word(&mut data);
                assert!(if j == 0 { p == u32::MAX } else { p < j as u32 });
                p as u16
            })
            .collect();
        let radii = (0..n)
            .map(|_| f32::from_bits(word(&mut data)))
            .collect::<Vec<_>>();
        assert!(radii.iter().all(|r| r.is_finite() && *r > 0.));
        let rest: Vec<_> = (0..n).map(|_| Trs::read(&mut data).unpack()).collect();
        let keys = (0..n * frames).map(|_| Trs::read(&mut data)).collect();
        let contacts = if let Some(entry) = manifest
            .as_array()
            .and_then(|a| a.iter().find(|e| e["clip"] == name))
        {
            serde_json::from_value(entry["contacts"].clone())?
        } else if CASES.iter().any(|case| case.0 == name) {
            vec![7, 8, 11, 12]
        } else {
            crate::corpus::contacts(&parents, &rest, &[])
        };
        Ok(Self {
            contacts,
            name,
            n,
            frames,
            parents,
            radii,
            rest,
            keys,
        })
    }

    pub fn generate((name, n, frames): Case) -> Self {
        let mut parents = vec![
            NO_PARENT, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 3, 13, 14, 15, 3, 17, 18, 19,
        ];
        let mut rest = vec![Vec3::Y * 0.81];
        rest.extend([Vec3::Y * 0.16; 4]);
        for side in [-1., 1.] {
            rest.extend([
                Vec3::new(side * 0.11, -0.05, 0.),
                -Vec3::Y * 0.38,
                -Vec3::Y * 0.38,
                Vec3::new(0., -0.08, 0.12),
            ]);
        }
        for side in [-1., 1.] {
            rest.push(Vec3::new(side * 0.18, 0.04, 0.));
            rest.extend([Vec3::X * (side * 0.25); 3]);
        }
        for j in 21..n {
            let face = n == 128 && (66..84).contains(&j);
            parents.push(if j % 6 == 0 || face { 4 } else { j as u16 - 1 });
            rest.push(if face {
                Vec3::new((j % 6) as f32 * 0.02 - 0.05, (j % 3) as f32 * 0.03, 0.09)
            } else if j < 24 {
                Vec3::X * 0.035
            } else {
                Vec3::new((j / 6) as f32 * 0.018 - 0.12, -0.05, -0.03)
                    * if j % 6 == 0 { 1. } else { 0.5 }
            });
        }
        let rest: Vec<_> = rest
            .into_iter()
            .map(|v| Transform::new(v, Quat::IDENTITY, Vec3::ONE))
            .collect();
        let radii = (0..n)
            .map(|j| match j {
                4 => 0.4,
                16 | 20 => 0.75,
                7 | 11 => 0.16,
                0..=20 => 0.08,
                _ => 0.03,
            })
            .collect();
        let mut keys = Vec::with_capacity(n * frames);
        let mut rng = SplitMix(0x51c1_1000 + frames as u64);
        for f in 0..frames {
            let mut pose = rest.clone();
            animate(&mut pose, f as f32, frames == 180, &mut rng);
            keys.extend(pose.into_iter().map(Trs::from));
        }
        Self {
            contacts: vec![7, 8, 11, 12],
            name: name.into(),
            n,
            frames,
            parents,
            radii,
            rest,
            keys,
        }
    }
}

fn ease(x: f32) -> f32 {
    let u = x.clamp(0., 1.);
    u * u * (3. - 2. * u)
}
fn animate(p: &mut [Transform], f: f32, agile: bool, rng: &mut SplitMix) {
    let n = p.len();
    let cycle = f
        / (if agile {
            19.
        } else if n == 128 {
            32.
        } else {
            30.
        });
    let phase = TAU * cycle;
    let turn = if agile {
        PI * (ease((f - 32.) / 6.) - ease((f - 87.) / 5.) + ease((f - 135.) / 7.))
    } else {
        0.
    };
    let strike = if agile {
        (1. - ((f % 27. - 8.) / 3.).abs()).max(0.).powi(2)
    } else {
        0.
    };
    let height = 0.68 + 0.016 * (2. * phase).cos() - 0.085 * strike;
    p[0].translation = Vec3::new(
        if agile {
            0.48 * (phase * 0.35).sin()
        } else {
            0.
        },
        height + 0.13,
        if agile {
            0.28 * turn.cos() + 0.13 * strike
        } else {
            0.92 * cycle
        },
    );
    p[0].rotation = Quat::from_rotation_y(turn);
    for (j, v) in p.iter_mut().enumerate().take(5).skip(1) {
        let lag = phase - j as f32 * 0.24;
        v.rotation = math::quat_mul(
            Quat::from_rotation_y(0.075 * lag.sin() + strike * 0.15),
            Quat::from_rotation_z(0.033 * lag.cos()),
        );
    }
    for (side, hip, arm) in [(0., 5, 13), (0.5, 9, 17)] {
        // Two-link sagittal IK. Cancel root travel during stance, then lift and recover.
        let u = (cycle + side).fract();
        let swing = ((u - 0.52) / 0.48).max(0.);
        let z = 0.92 * (0.26 - u + ease(swing));
        let y = height - 0.105 * (PI * swing).sin();
        let bend = (math::sqrt_f32(y * y + z * z) / 0.76).min(1.).acos();
        let thigh = -z.atan2(y) - bend;
        p[hip].rotation = Quat::from_rotation_x(thigh);
        p[hip + 1].rotation = Quat::from_rotation_x(2. * bend);
        p[hip + 2].rotation = Quat::from_rotation_x(-thigh - 2. * bend + 0.3 * (TAU * swing).sin());
        if n > 24 {
            p[hip + 3].rotation =
                Quat::from_rotation_x(0.28 * (1. - ((u - 0.52) / 0.08).abs()).max(0.));
        }
        let sign = if side == 0. { -1. } else { 1. };
        let pump = (TAU * u).cos();
        p[arm].rotation = math::quat_mul(
            Quat::from_rotation_y(sign * (0.44 * pump + 0.5 * strike + turn)),
            Quat::from_rotation_z(-1.15 * sign),
        );
        p[arm + 1].rotation = Quat::from_rotation_x(-0.43 * pump + strike);
        p[arm + 2].rotation = Quat::from_rotation_y(-sign * (0.48 + 0.2 * pump + 0.7 * strike));
        if n > 24 {
            p[arm + 3].rotation = Quat::from_rotation_z(0.16 * pump);
        }
    }
    if n == 65 && !agile {
        // Look across the body, then reach with the right arm while walking.
        let glance = ease((f - 12.) / 14.) - ease((f - 75.) / 18.);
        let reach = ease((f - 31.) / 12.) - ease((f - 63.) / 15.);
        p[4].rotation = math::quat_mul(p[4].rotation, Quat::from_rotation_y(0.65 * glance));
        p[3].rotation = math::quat_mul(p[3].rotation, Quat::from_rotation_y(0.22 * reach));
        p[17].rotation = math::quat_mul(p[17].rotation, Quat::from_rotation_z(1.25 * reach));
        p[19].rotation = math::quat_mul(p[19].rotation, Quat::from_rotation_y(-0.7 * reach));
    }
    for (j, v) in p.iter_mut().enumerate().skip(21) {
        let fixed = match n {
            24 => j >= 22,
            128 => j >= 26 && j % 2 == 0,
            _ => !agile && j % 4 == 0,
        };
        if fixed {
            if n > 24 && j % 4 == 2 {
                v.rotation = Quat::from_rotation_z(0.09);
            }
            continue;
        }
        let lag = phase * (0.65 + (j % 5) as f32 * 0.19) - j as f32 * 0.41;
        let impulse = (1. - ((f + (j % 6) as f32) % 31. - 9.).abs() / 5.).max(0.);
        if (66..84).contains(&j) {
            v.translation.y += 0.008 * impulse;
            v.scale.y -= 0.12 * impulse;
        }
        v.rotation = math::quat_mul(
            Quat::from_rotation_x(0.11 * lag.sin() + 0.15 * impulse),
            Quat::from_rotation_z(0.055 * (lag * 1.8).cos()),
        );
    }
    if agile {
        for v in p {
            let jitter = math::quat_mul(
                Quat::from_rotation_x(0.004 * rng.noise()),
                Quat::from_rotation_y(0.003 * rng.noise()),
            );
            v.rotation = math::quat_safe_norm(math::quat_mul(v.rotation, jitter), v.rotation);
            v.translation.z += 0.00023 * rng.noise();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixture_structure_and_static_share() {
        assert_eq!(size_of::<Trs>(), 40);
        for case in CASES {
            let clip = Clip::generate(case);
            assert_eq!(clip.parents.len(), clip.n);
            assert_eq!(clip.keys.len(), clip.n * clip.frames);
            let fixed = (0..clip.n)
                .filter(|&j| {
                    clip.keys
                        .chunks_exact(clip.n)
                        .all(|frame| frame[j].0 == clip.keys[j].0)
                })
                .count();
            match clip.n {
                24 => assert_eq!(fixed, 6),
                128 => assert_eq!(fixed, 51),
                _ => assert!(fixed < clip.n / 4),
            }
            for (j, &p) in clip.parents.iter().enumerate().skip(1) {
                assert!((p as usize) < j);
            }
        }
    }
}
