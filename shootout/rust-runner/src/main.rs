#![forbid(unsafe_code)]

mod bench;
mod clip;
mod corpus;
mod oracle;

use clip::{CASES, Clip};
use std::{env, fs, path::PathBuf};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args_os().skip(1);
    let cmd = args
        .next()
        .ok_or("expected export, import-corpus, bench or oracle")?;
    let mut clips = None;
    let mut corpus = None;
    let mut limit = usize::MAX;
    let mut joint = None;
    let mut pooled_out = None;
    let mut dumps = None;
    let mut out = None;
    let mut trials = 21;
    let mut cooks = 3;
    while let Some(flag) = args.next() {
        let value = args.next().ok_or("missing option value")?;
        match flag.to_str() {
            Some("--corpus-dir") if cmd == "import-corpus" => corpus = Some(PathBuf::from(value)),
            Some("--max-clips") if cmd == "import-corpus" => {
                limit = value.to_string_lossy().parse()?
            }
            Some("--joint") if cmd == "bench" => {
                joint = Some(value.to_string_lossy().parse::<usize>()?)
            }
            Some("--out-dir") if cmd == "export" || cmd == "import-corpus" => {
                clips = Some(PathBuf::from(value))
            }
            Some("--clips-dir") => clips = Some(PathBuf::from(value)),
            Some("--dumps-dir") => dumps = Some(PathBuf::from(value)),
            Some("--out-pooled") if cmd == "oracle" => pooled_out = Some(PathBuf::from(value)),
            Some("--out-json") => out = Some(PathBuf::from(value)),
            Some("--trials") => trials = value.to_string_lossy().parse::<usize>()?,
            Some("--cook-trials") => cooks = value.to_string_lossy().parse::<usize>()?,
            _ => return Err(format!("unknown flag: {flag:?}").into()),
        }
    }
    let clips = clips.ok_or("missing clip directory")?;
    if cmd == "import-corpus" {
        return corpus::import(&corpus.ok_or("missing --corpus-dir")?, &clips, limit);
    }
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
    let mut paths = fs::read_dir(&clips)?
        .map(|e| e.map(|e| e.path()))
        .collect::<Result<Vec<_>, _>>()?;
    paths.retain(|p| p.is_file() && p.extension().is_some_and(|e| e == "sclip"));
    paths.sort();
    if paths.is_empty() {
        return Err("no .sclip files".into());
    }
    let manifest = clips.join("manifest.json");
    let manifest = if manifest.try_exists()? {
        serde_json::from_slice(&fs::read(manifest)?)?
    } else {
        serde_json::Value::Null
    };
    let mut pooled = pooled_out.as_ref().map(|_| oracle::Samples::new());
    for path in paths {
        let clip = Clip::load(&path, &manifest)?;
        eprintln!("{} {}", cmd.to_string_lossy(), clip.name);
        if cmd == "bench" {
            fs::create_dir_all(&dumps)?;
            let target = joint.unwrap_or_else(|| clip.timed_joint());
            rows.extend(bench::run(
                &clip,
                &dumps,
                trials,
                cooks,
                (target < clip.n).then_some(target),
            )?);
        } else if cmd == "oracle" {
            rows.extend(oracle::run(&clip, &dumps, pooled.as_mut())?);
        } else {
            return Err("expected export, import-corpus, bench or oracle".into());
        }
    }
    if let (Some(path), Some(mut pooled)) = (pooled_out, pooled) {
        let p99 = pooled
            .iter_mut()
            .map(|(k, v)| (*k, oracle::p99(v)))
            .collect::<std::collections::BTreeMap<_, _>>();
        fs::write(path, serde_json::to_vec_pretty(&p99)?)?;
    }
    fs::write(out, serde_json::to_vec_pretty(&rows)?)?;
    Ok(())
}
