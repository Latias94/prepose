use super::{Export, MAX_FRAMES, Result, Rig, spherical, unit};
use glam::{Quat, Vec3};
use prepose::{NO_PARENT, Transform, math};
use std::{fs, path::Path, str::SplitWhitespace};

struct Parser<'a> {
    tokens: SplitWhitespace<'a>,
    rig: Rig,
    channels: Vec<(usize, Vec3, bool)>,
}
impl<'a> Parser<'a> {
    fn token(&mut self) -> Result<&'a str> {
        self.tokens
            .next()
            .ok_or_else(|| "unexpected end of BVH".into())
    }
    fn expect(&mut self, s: &str) -> Result<()> {
        let actual = self.token()?;
        if actual != s {
            return Err(format!("expected {s}, found {actual}").into());
        }
        Ok(())
    }
    fn number(&mut self) -> Result<f32> {
        let x = self.token()?.parse::<f32>()?;
        if !x.is_finite() {
            return Err("non-finite BVH value".into());
        }
        Ok(x)
    }
    fn offset(&mut self) -> Result<Vec3> {
        self.expect("{")?;
        self.expect("OFFSET")?;
        Ok(Vec3::new(self.number()?, self.number()?, self.number()?))
    }
    fn joint(&mut self, parent: u16) -> Result<()> {
        let name = self.token()?;
        let offset = self.offset()?;
        let j = self.rig.push(
            name,
            parent,
            Transform::new(offset, Quat::IDENTITY, Vec3::ONE),
        )?;
        self.expect("CHANNELS")?;
        let count = self.token()?.parse::<usize>()?;
        for _ in 0..count {
            let channel = self.token()?;
            let axis = match channel.as_bytes()[0] {
                b'X' => Vec3::X,
                b'Y' => Vec3::Y,
                b'Z' => Vec3::Z,
                _ => return Err("bad BVH axis".into()),
            };
            let rotation = match &channel[1..] {
                "rotation" => true,
                "position" => false,
                _ => return Err("bad BVH channel".into()),
            };
            self.channels.push((j as usize, axis, rotation));
        }
        loop {
            match self.token()? {
                "JOINT" => self.joint(j)?,
                "End" => {
                    self.expect("Site")?;
                    let tip = self.offset()?;
                    self.rig.ends.push((j as usize, tip));
                    self.expect("}")?;
                }
                "}" => return Ok(()),
                other => return Err(format!("unexpected hierarchy token {other}").into()),
            }
        }
    }
    fn parse(mut self) -> Result<(Rig, Vec<Transform>)> {
        self.expect("HIERARCHY")?;
        self.expect("ROOT")?;
        self.joint(NO_PARENT)?;
        self.expect("MOTION")?;
        self.expect("Frames")?;
        let count = self.token()?.parse::<usize>()?;
        self.expect("Frame")?;
        self.expect("Time")?;
        let dt = self.token()?.parse::<f64>()?;
        if count == 0 || !dt.is_finite() || dt <= 0. || self.channels.is_empty() {
            return Err("invalid BVH sampling".into());
        }
        // Snap rounded text timestamps such as .0083333 to an exact stride of four.
        let step = 1. / (dt * 30.);
        if !step.is_finite() || step <= 0. {
            return Err("invalid BVH sample step".into());
        }
        let step = if step.round() >= 1. && (step - step.round()).abs() <= 1e-5 * step {
            step.round()
        } else {
            step
        };
        // Keep NTSC rates distinct from 30 Hz. Snap only near-integral grid
        // positions so rounded decimal frame times retain aligned endpoints.
        let snap = |x: f64| {
            if (x - x.round()).abs() <= 1e-7 * x {
                x.round()
            } else {
                x
            }
        };
        let last = (count - 1) as f64;
        let frames = (snap(last / step).floor() + 1.).clamp(8., MAX_FRAMES as f64) as usize;
        let source_time = |frame: usize| snap(frame as f64 * step).min(last);
        let mut keys = Vec::with_capacity(frames * self.rig.rest.len());
        let mut prev = self.rig.rest.clone();
        let mut next = prev.clone();
        let mut frame = 0;
        for f in 0..count {
            let time = source_time(frame);
            let needed = frame < frames && (f as f64) >= time.floor();
            if needed {
                next.copy_from_slice(&self.rig.rest);
            }
            for i in 0..self.channels.len() {
                let (j, axis, rotation) = self.channels[i];
                let value = self.number()?;
                if !needed {
                    continue;
                }
                if rotation {
                    next[j].rotation = math::quat_mul(
                        next[j].rotation,
                        Quat::from_axis_angle(axis, value.to_radians()),
                    );
                } else {
                    next[j].translation += axis * value;
                }
            }
            if !needed {
                continue;
            }
            for t in &mut next {
                t.rotation = unit(t.rotation);
            }
            while frame < frames {
                let t = source_time(frame);
                if t > f as f64 {
                    break;
                }
                if t == f as f64 {
                    keys.extend_from_slice(&next);
                } else {
                    keys.extend(prev.iter().zip(&next).map(|(a, b)| {
                        Transform::new(
                            math::vec3_lerp(a.translation, b.translation, t.fract() as f32),
                            spherical(a.rotation, b.rotation, t.fract() as f32),
                            Vec3::ONE,
                        )
                    }));
                }
                frame += 1;
            }
            std::mem::swap(&mut prev, &mut next);
        }
        if self.tokens.next().is_some() {
            return Err("extra BVH motion data".into());
        }
        Ok((self.rig, keys))
    }
}
fn parse(text: &str) -> Result<(Rig, Vec<Transform>)> {
    let text = text.replace("Frames:", "Frames ").replace("Time:", "Time ");
    Parser {
        tokens: text.split_whitespace(),
        rig: Rig::default(),
        channels: vec![],
    }
    .parse()
}
pub(super) fn load(path: &Path, export: &mut Export) -> Result<()> {
    let (rig, keys) = parse(&fs::read_to_string(path)?)?;
    export.write(path, "motion", rig, keys)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::EulerRot;

    #[test]
    fn aligned_25hz_and_ntsc_endpoints_survive_resampling() {
        for (dt, count, expected) in [("0.04", 26, 31), ("0.033366666", 1001, 1002)] {
            let mut text = format!(
                "HIERARCHY ROOT Base {{ OFFSET 0 0 0 CHANNELS 1 Xposition }} MOTION Frames: {count} Frame Time: {dt}"
            );
            for f in 0..count {
                text.push_str(&format!(" {f}"));
            }
            let (_, keys) = parse(&text).unwrap();
            assert_eq!(keys.len(), expected);
            assert_eq!(keys.last().unwrap().translation.x, (count - 1) as f32);
            let first = 1. / (dt.parse::<f64>().unwrap() * 30.);
            assert_eq!(keys[1].translation.x, first as f32);
        }
    }

    #[test]
    fn six_intrinsic_orders_and_cmu_stride() {
        for (order, convention) in [
            ("XYZ", EulerRot::XYZ),
            ("ZXY", EulerRot::ZXY),
            ("YXZ", EulerRot::YXZ),
            ("ZYX", EulerRot::ZYX),
            ("XZY", EulerRot::XZY),
            ("YZX", EulerRot::YZX),
        ] {
            let channels = order
                .chars()
                .map(|axis| format!("{axis}rotation"))
                .collect::<Vec<_>>()
                .join(" ");
            let mut text=format!("HIERARCHY ROOT Hips {{ OFFSET 1 0 0 CHANNELS 6 Xposition Yposition Zposition {channels}
                JOINT LeftFOOT {{ OFFSET 0 -25 0 CHANNELS 3 Zrotation Xrotation Yrotation
                End Site {{ OFFSET 0 -1 0 }} }} }} MOTION Frames: 32 Frame Time: .0083333\n");
            for frame in 0..32 {
                text.push_str(&format!("{frame} 0 0 20 30 40 0 0 0\n"));
            }
            let (rig, keys) = parse(&text).unwrap();
            assert_eq!(rig.parents, [NO_PARENT, 0]);
            assert_eq!(keys.len(), 16);
            let q = Quat::from_euler(
                convention,
                20f32.to_radians(),
                30f32.to_radians(),
                40f32.to_radians(),
            );
            assert!(math::quat_dot(keys[0].rotation, q) > 0.999999);
            assert_eq!(keys[14].translation.x, 29.);
            let (clip, height, scale) = super::super::prepare(rig, keys, true).unwrap();
            assert_eq!(clip.contacts, [1]);
            assert_eq!(scale, 0.056444);
            assert_eq!(height, 26. * scale);
            assert_eq!(clip.radii, [0.25, scale]);
            assert_eq!(clip.keys[14].0[0], 29. * scale);
        }
    }

    #[test]
    fn short_native_track_holds_last_key_and_rejects_bad_rows() {
        let text = "HIERARCHY ROOT Base { OFFSET 0 0 0 CHANNELS 3 Xrotation Yrotation Zrotation }
            MOTION Frames: 2 Frame Time: .0333333  0 0 0  0 0 350";
        let (rig, keys) = parse(text).unwrap();
        let (clip, _, _) = super::super::prepare(rig, keys, true).unwrap();
        assert_eq!(clip.frames, 8);
        assert_eq!(clip.keys[1].0, clip.keys[7].0);
        assert!(clip.keys[1].unpack().rotation.w > 0.);
        assert!(parse(&text.replace("350", "")).is_err());
        assert!(parse(&text.replace("350", "NaN")).is_err());
        assert!(parse(&format!("{text} 1")).is_err());
    }
}
