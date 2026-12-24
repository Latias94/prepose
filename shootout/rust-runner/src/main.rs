#![forbid(unsafe_code)]

mod bench;
mod clip;
mod oracle;

use clip::{CASES, Clip};
use std::{env, fs, path::PathBuf};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args_os().skip(1);
    let cmd = args.next().ok_or("expected export, bench or oracle")?;
    let mut clips = None;
    let mut dumps = None;
    let mut out = None;
    let mut trials = 21;
    let mut cooks = 3;
    while let Some(flag) = args.next() {
        let value = args.next().ok_or("missing option value")?;
        match flag.to_str() {
            Some("--out-dir") if cmd == "export" => clips = Some(PathBuf::from(value)),
            Some("--clips-dir") => clips = Some(PathBuf::from(value)),
            Some("--dumps-dir") => dumps = Some(PathBuf::from(value)),
            Some("--out-json") => out = Some(PathBuf::from(value)),
            Some("--trials") => trials = value.to_string_lossy().parse::<usize>()?,
            Some("--cook-trials") => cooks = value.to_string_lossy().parse::<usize>()?,
            _ => return Err(format!("unknown flag: {flag:?}").into()),
        }
    }
    let clips = clips.ok_or("missing clip directory")?;
    if cmd == "export" {
        fs::create_dir_all(&clips)?;
        for case in CASES {
            Clip::generate(case).save(&clips)?;
        }
        return Ok(());
    }
    let dumps = dumps.ok_or("missing --dumps-dir")?;
    let out = out.ok_or("missing --out-json")?;
    if trials % 2 == 0 || cooks % 2 == 0 {
        return Err("trial counts must be positive and odd".into());
    }
    let mut rows = vec![];
    for case in CASES {
        let clip = Clip::load(&clips, case)?;
        eprintln!("{} {}", cmd.to_string_lossy(), clip.name);
        if cmd == "bench" {
            fs::create_dir_all(&dumps)?;
            rows.extend(bench::run(&clip, &dumps, trials, cooks)?);
        } else if cmd == "oracle" {
            rows.extend(oracle::run(&clip, &dumps)?);
        } else {
            return Err("expected export, bench or oracle".into());
        }
    }
    fs::write(out, serde_json::to_vec_pretty(&rows)?)?;
    Ok(())
}
