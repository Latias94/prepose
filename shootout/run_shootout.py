#!/usr/bin/env python3
"""Build and compare four skeletal animation runtimes using shared fixtures."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
CLIPS = {
    "locomotion_24j_90f": (24, 90),
    "humanoid_65j_120f": (65, 120),
    "crowd_128j_64f": (128, 64),
    "mocap_agile_65j_180f": (65, 180),
}
ENGINES = {
    "raw_trs": "Raw TRS",
    "prepose_uniform": "prepose uniform",
    "acl": "ACL 2.2",
    "ozz": "ozz-animation",
    "prepose_layered": "prepose layered",
}
HEADERS = {"acl": "includes/acl/compression/compress.h", "rtm": "includes/rtm/vqvf.h",
           "ozz": "include/ozz/animation/runtime/sampling_job.h"}


def odd_count(text):
    n = int(text)
    if n <= 0 or not n % 2:
        raise argparse.ArgumentTypeError("expected a positive odd count")
    return n


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for dep in HEADERS:
        key = dep.upper() + "_DIR"
        p.add_argument(f"--{dep}-dir", type=Path, default=os.getenv(key) or None,
                       help=f"read-only checkout (defaults to {key})")
    p.add_argument("--corpus-dir", type=Path, help="import external glTF/GLB and BVH motion")
    p.add_argument("--max-clips", type=int, help="limit imported animations, in sorted source order")
    p.add_argument("--build-dir", type=Path, help="default: new system temporary directory")
    p.add_argument("--out-json", type=Path, help="default: shootout.json in build directory")
    p.add_argument("--out-md", type=Path, help="default: shootout.md in build directory")
    p.add_argument("--trials", type=odd_count, default=21)
    p.add_argument("--cook-trials", type=odd_count, default=3)
    p.add_argument("--self-test", action="store_true", help="check CLI and reporting without building")
    return p


def protect(path, refs):
    path = path.resolve()
    if any(path.is_relative_to(ref) for ref in refs.values()):
        raise ValueError(f"Output inside a read-only checkout: {path}")
    return path


def paths(args):
    if args.max_clips is not None and (not args.corpus_dir or args.max_clips < 1):
        raise ValueError("--max-clips needs --corpus-dir and a positive count")
    if args.corpus_dir and not args.corpus_dir.is_dir():
        raise ValueError(f"Missing corpus directory {args.corpus_dir}")
    refs = {}
    for dep, header in HEADERS.items():
        path = getattr(args, dep + "_dir")
        if not path or not (path / header).is_file():
            raise ValueError(f"Set --{dep}-dir or {dep.upper()}_DIR to a checkout with {header}")
        refs[dep] = path.resolve()
    if args.build_dir:
        build = protect(args.build_dir, refs)
    else:
        parent = protect(Path(tempfile.gettempdir()), refs)
        build = Path(tempfile.mkdtemp(prefix="shootout-", dir=parent))
    intermediates = ("rust-target", "cpp-build", "clips", "dumps", "rust.json", "cpp.json", "errors.json", "pooled.json")
    for name in intermediates:
        child = protect(build / name, refs)
        if child != build / name or any(ref.is_relative_to(child) for ref in refs.values()):
            raise ValueError(f"Build output overlaps another directory: {child}")
    for clip in CLIPS:
        protect(build / "clips" / f"{clip}.sclip", refs)
        for engine in ENGINES:
            protect(build / "dumps" / f"{clip}.{engine}.spose", refs)
    out = protect(args.out_json or build / "shootout.json", refs)
    md = protect(args.out_md or build / "shootout.md", refs)
    if out == md or any(p.is_relative_to(build / name) for name in intermediates for p in (out, md)):
        raise ValueError("Use distinct paths for the reports and intermediate files")
    return refs, build, out, md


def merge(metrics, errors, clips, procedural=False):
    expected = {(c, e) for c in clips for e in ENGINES}

    def index(rows):
        result = {(r["clip"], r["engine"]): r for r in rows}
        if result.keys() != expected or len(rows) != len(expected):
            raise ValueError("Missing, duplicate or unexpected results")
        return result

    results, stats = index(metrics), index(errors)
    rows = []
    for clip, (n, frames) in clips.items():
        raw = results[clip, "raw_trs"]
        if raw["bytes"] != n * frames * 40:
            raise ValueError(f"Bad raw size for {clip}")
        if procedural and raw["joint_index"] != (37 if n > 37 else None):
            raise ValueError(f"Incorrect procedural joint for {clip}")
        if not procedural and raw["joint_index"] is None:
            raise ValueError(f"Missing timed joint for {clip}")
        for engine in ENGINES:
            row = {**results[clip, engine], **stats[clip, engine]}
            if row["schedule"] != raw["schedule"] or row["joint_samples"] != n * (2 * frames - 1):
                raise ValueError(f"Mismatched sampling for {clip} / {engine}")
            target = raw["joint_index"] if engine != "ozz" else None
            if row["joint_index"] != target or (target is not None and not 0 <= target < n):
                raise ValueError(f"Mismatched timed joint for {clip} / {engine}")
            for key in ("bytes", "sequential_ns", "random_ns", "fk_ns", "joint_ns", "blend_ns",
                        "cook_ms", "rayon_ms", "max_mm", "p99_mm", "contact_mm"):
                optional = ((key == "joint_ns" and ((procedural and n <= 37) or engine == "ozz")) or
                            (key == "blend_ns" and engine == "acl") or
                            (key == "cook_ms" and engine == "raw_trs") or
                            (key == "rayon_ms" and not engine.startswith("prepose_")))
                value = row[key]
                if optional:
                    valid = value is None
                else:
                    valid = (value is not None and math.isfinite(value) and
                             (value >= 0 if key.endswith("_mm") else value > 0))
                if not valid:
                    raise ValueError(f"Invalid {key} for {clip} / {engine}")
            row["ratio"] = raw["bytes"] / row["bytes"]
            row["pass_0_1_mm"] = row["max_mm"] <= 0.1
            rows.append(row)
    return rows


def aggregate(rows, pooled):
    raw_bytes = sum(r["bytes"] for r in rows if r["engine"] == "raw_trs")
    summary = []
    for engine in ENGINES:
        group = [r for r in rows if r["engine"] == engine]
        packed = sum(r["bytes"] for r in group)
        times = sorted(r["random_ns"] for r in group)
        count = len(group)
        worst = max(group, key=lambda r: r["max_mm"])
        passed = sum(r["pass_0_1_mm"] for r in group)
        if not 0 <= pooled[engine] <= worst["max_mm"]:
            raise ValueError(f"Invalid pooled percentile for {engine}")
        summary.append(dict(engine=engine, clips=count, raw_bytes=raw_bytes, packed_bytes=packed,
                            ratio=raw_bytes / packed, median_random_ns=median(times),
                            p95_random_ns=times[math.ceil(count * 0.95) - 1],
                            total_cook_ms=sum(r["cook_ms"] or 0 for r in group),
                            max_mm=worst["max_mm"], worst_clip=worst["clip"], p99_mm=pooled[engine],
                            passed=passed, pass_rate=passed / count))
    return summary


def number(x, digits):
    return "N/A" if x is None else f"{x:,.{digits}f}"


def markdown(meta, rows, summary, clips):
    contact = ("Contact covers named feet, ankles, toes and heels or the lowest leaves."
               if meta.get("manifest") else "Contact covers ankles and toes.")
    lines = ["# Animation shootout", "",
             f"{meta['host']} · {meta['rustc']} · {meta['compiler']} · ozz SIMD {meta['ozz_simd']}", "",
             f"Median of {meta['trials']} × 1,024 operations and {meta['cook_trials']} individual cooks "
             f"after one warmup batch each. Rayon used {meta['rayon_threads']} workers.", "",
             "Uniform prepose, ACL and ozz request 0.1 mm. Layered prepose uses separate budgets. "
             "Errors are measured in model space at all keys and midpoints with six shell probes. "
             f"{contact}", "",
             "Bytes count the clip alone. ozz reports resident Animation size. "
             "FK includes random sampling. ACL decode + RTM FK uses affine matrices. "
             "Blend uses four predecoded layers. N/A marks unavailable operations.", ""]
    lines.extend([f"## Aggregate across {len(clips)} clips", "",
                  "Random timings summarize clip medians. P95 uses nearest rank. P99 pools every joint at every "
                  "key and midpoint. A clip passes if its maximum is ≤ 0.1 mm, including the layered run. "
                  "Cook time sums single-thread medians. Raw TRS requires no cooking.", "",
                  "| Engine | Raw bytes | Packed bytes | Ratio | Median random ns/pose | P95 random ns/pose | Total cook ms | Max mm | P99 mm | Pass rate | Worst clip |",
                  "|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|:--|"])
    for r in summary:
        lines.append(f"| {ENGINES[r['engine']]} | {r['raw_bytes']:,} | {r['packed_bytes']:,} | "
                     f"{r['ratio']:.2f}× | {r['median_random_ns']:,.1f} | {r['p95_random_ns']:,.1f} | "
                     f"{r['total_cook_ms']:,.3f} | {r['max_mm']:.5f} | {r['p99_mm']:.5f} | "
                     f"{r['passed']}/{r['clips']} ({r['pass_rate']:.1%}) | `{r['worst_clip']}` |")
    cooks = [r for r in rows if "precision_outcome" in r]
    if cooks:
        failed = [r for r in cooks if r["precision_outcome"] != "Certified"]
        lines.extend(["", f"prepose certified {len(cooks) - len(failed)}/{len(cooks)} cooks "
                      "against their own per-joint budgets."])
        for r in failed:
            lines.append(f"- `{r['clip']}` {ENGINES[r['engine']]} {r['precision_outcome']}")
    lines.extend(["", "## Per-clip breakdown", ""])
    for clip, (n, frames) in clips.items():
        group = [r for r in rows if r["clip"] == clip]
        index = group[0]["joint_index"]
        joint = 37 if index is None else index
        lines.extend([f"### `{clip}`", "", f"{n} joints · {frames} frames · 30 Hz", "",
                      "| Engine | Bytes | Raw / packed | Cook ms (1 thread) | Rayon ms | Max mm | P99 mm | Contact max mm | ≤ 0.1 mm |",
                      "|:--|--:|--:|--:|--:|--:|--:|--:|:--|"])
        for r in group:
            lines.append(f"| {ENGINES[r['engine']]} | {r['bytes']:,} | {r['ratio']:.2f}× | "
                         f"{number(r['cook_ms'], 3)} | {number(r['rayon_ms'], 3)} | "
                         f"{r['max_mm']:.5f} | {r['p99_mm']:.5f} | {r['contact_mm']:.5f} | "
                         f"{'Pass' if r['pass_0_1_mm'] else 'Fail'} |")
        lines.extend(["", f"| Engine | Sequential ns/pose | Random ns/pose | Joint {joint} ns/joint | Blend ns/pose | Random + FK ns/pose |",
                      "|:--|--:|--:|--:|--:|--:|"])
        for r in group:
            times = [number(r[key], 1) for key in ("sequential_ns", "random_ns", "joint_ns", "blend_ns", "fk_ns")]
            lines.append("| " + " | ".join([ENGINES[r["engine"]]] + times) + " |")
        lines.append("")
    return "\n".join(lines)


def revision(path):
    try:
        return subprocess.check_output(["git", "--no-optional-locks", "-C", path, "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run(args):
    refs, build, out, md = paths(args)
    build.mkdir(parents=True, exist_ok=True)
    rust = build / "rust-target"
    cpp = build / "cpp-build"
    suffix = ".exe" if os.name == "nt" else ""
    runner = rust / "release" / ("shootout-rust" + suffix)
    # Keep each import isolated, even when reusing a build for different limits.
    run_dir = Path(tempfile.mkdtemp(prefix="corpus-", dir=build)) if args.corpus_dir else build
    clip_dir = run_dir / "clips"
    cli = ["--clips-dir", clip_dir, "--dumps-dir", run_dir / "dumps"]
    trials = ["--trials", str(args.trials), "--cook-trials", str(args.cook_trials)]

    def execute(*cmd):
        subprocess.run(cmd, cwd=build, check=True)

    execute("cargo", "build", "--release", "--locked", "--manifest-path",
            HERE / "rust-runner/Cargo.toml", "--target-dir", rust)
    execute("cmake", "-S", HERE / "cpp-runner", "-B", cpp, "-DCMAKE_BUILD_TYPE=Release",
            *(f"-D{k.upper()}_DIR={v}" for k, v in refs.items()))
    execute("cmake", "--build", cpp, "--config", "Release", "--parallel")
    manifest = []
    if args.corpus_dir:
        limit = ["--max-clips", str(args.max_clips)] if args.max_clips else []
        execute(runner, "import-corpus", "--corpus-dir", args.corpus_dir.resolve(),
                "--out-dir", clip_dir, *limit)
        manifest = json.loads((clip_dir / "manifest.json").read_text(encoding="utf-8"))
        clips = {m["clip"]: (m["joint_count"], m["frame_count"]) for m in manifest}
        if not clips or len(clips) != len(manifest):
            raise ValueError("Empty or duplicate corpus manifest")
    else:
        execute(runner, "export", "--out-dir", clip_dir)
        clips = CLIPS
        trials.extend(["--joint", "37"])
    if {p.stem for p in clip_dir.glob("*.sclip")} != clips.keys():
        raise ValueError(f"Unexpected clips in {clip_dir}. Use a clean build directory.")
    digests = {c: hashlib.sha256((clip_dir / f"{c}.sclip").read_bytes()).hexdigest() for c in clips}
    if any(digests[m["clip"]] != m["sha256"] for m in manifest):
        raise ValueError("Unexpected clip digest")
    execute(runner, "bench", *cli, *trials, "--out-json", build / "rust.json")
    execute(cpp / ("shootout_cpp" + suffix), *cli, *trials, "--out-json", build / "cpp.json")
    execute(runner, "oracle", *cli, "--out-json", build / "errors.json", "--out-pooled", build / "pooled.json")

    def load(filename):
        return json.loads((build / filename).read_text(encoding="utf-8"))

    native = load("cpp.json")
    rows = merge(load("rust.json") + native["rows"], load("errors.json"), clips, not manifest)
    summary = aggregate(rows, load("pooled.json"))
    meta = {
        "host": f"{platform.system()} {platform.release()} {platform.machine()}",
        "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "compiler": native["compiler"], "ozz_simd": native["ozz_simd"],
        "revisions": {k: revision(v) for k, v in {**refs, "prepose": HERE}.items()},
        "clip_sha256": digests, "manifest": manifest,
        "trials": args.trials, "cook_trials": args.cook_trials,
        "rayon_threads": next(r["rayon_threads"] for r in rows if "rayon_threads" in r),
        "seed": "0xDEADBEEF", "operations_per_trial": 1024, "uniform_target_mm": 0.1,
    }
    for file in (out, md):
        file.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"metadata": meta, "aggregate": summary, "results": rows}, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    md.write_text(markdown(meta, rows, summary, clips), encoding="utf-8")
    print(f"Wrote {out}\nWrote {md}")


def self_test():
    args = parser().parse_args(["--acl-dir", "a", "--rtm-dir", "r", "--ozz-dir", "o",
                                "--build-dir", "b", "--out-json", "j", "--out-md", "m", "--trials", "5"])
    assert args.trials == 5 and args.cook_trials == 3 and args.out_json == Path("j")
    assert (args.acl_dir, args.rtm_dir, args.ozz_dir, args.build_dir, args.out_md) == tuple(map(Path, "arobm"))
    for invalid in ("0", "2", "-1"):
        try:
            odd_count(invalid)
        except argparse.ArgumentTypeError:
            continue
        raise AssertionError("Accepted invalid trial count")
    try:
        protect(HERE / "child", {"ref": HERE})
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted output in read-only checkout")
    metrics, errors = [], []
    for c, (n, frames) in CLIPS.items():
        for e in ENGINES:
            metrics.append(dict(clip=c, engine=e, schedule=1, bytes=n*frames*(40 if e == "raw_trs" else 10),
                                sequential_ns=1, random_ns=2, fk_ns=4, joint_index=None if n == 24 or e == "ozz" else 37,
                                joint_ns=None if n == 24 or e == "ozz" else 1,
                                blend_ns=None if e == "acl" else 3, cook_ms=None if e == "raw_trs" else 1,
                                rayon_ms=1 if e.startswith("prepose") else None))
            errors.append(dict(clip=c, engine=e, max_mm=0.1, p99_mm=0.05, contact_mm=0.04,
                               joint_samples=n*(2*frames-1)))
    meta = dict(host="test", rustc="test", compiler="test", ozz_simd="test", trials=5, cook_trials=3, rayon_threads=2)
    rows = merge(metrics, errors, CLIPS, True)
    summary = aggregate(rows, dict.fromkeys(ENGINES, 0.06))
    assert summary[1]["ratio"] == 4 and summary[1]["passed"] == 4 and summary[1]["p99_mm"] == 0.06
    text = markdown(meta, rows, summary, CLIPS)
    assert text.count("## `") == 4 and "N/A" in text and "4.00×" in text and "0.05000" in text
    corpus = parser().parse_args(["--corpus-dir", "motion", "--max-clips", "1"])
    assert corpus.corpus_dir == Path("motion") and corpus.max_clips == 1
    small = [dict(r, clip="motion", joint_index=None if r["engine"] == "ozz" else 12,
                  joint_ns=None if r["engine"] == "ozz" else 1) for r in metrics[:len(ENGINES)]]
    probes = [dict(r, clip="motion", max_mm=0.10001) for r in errors[:len(ENGINES)]]
    dynamic = merge(small, probes, {"motion": (24, 90)})
    assert not any(r["pass_0_1_mm"] for r in dynamic)
    metrics[-1]["schedule"] = 2
    try:
        merge(metrics, errors, CLIPS, True)
    except ValueError:
        print("Self-test passed")
        return
    raise AssertionError("Accepted mismatched schedules")


if __name__ == "__main__":
    options = parser().parse_args()
    try:
        if options.self_test:
            self_test()
        else:
            run(options)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Shootout failed: {exc}")
