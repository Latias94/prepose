#!/usr/bin/env python3
"""Static determinism and safety hygiene gate for prepose and prepose-cook."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]

_TRANSCENDENTALS = (
    r"sin|cos|tan|sin_cos|asin|acos|atan|atan2|sinh|cosh|tanh|"
    r"exp|exp2|exp_m1|ln|ln_1p|log2|log10|log|powf|powi|cbrt|hypot"
)

# Transcendentals & non-deterministic primitives banned in non-test runtime code (`crates/prepose/src`).
BANNED_RUNTIME_PATTERNS = [
    (re.compile(r"\bunsafe\b"), "unsafe keyword in #![forbid(unsafe_code)] runtime"),
    (
        re.compile(rf"(?:\.\s*|\bf(?:32|64)::)({_TRANSCENDENTALS})\s*\("),
        "transcendental call in runtime code (must remain transcendental-free)",
    ),
    (
        re.compile(r"(?:\.\s*|\bf(?:32|64)::)mul_add\s*\("),
        "fused mul_add (FMA forbidden for cross-ISA parity)",
    ),
    (
        re.compile(r"(?:\.\s*|\bf(?:32|64)::)recip\s*\("),
        "recip() (use exact 1.0 / x)",
    ),
    (re.compile(r"\bHashMap\b|\bHashSet\b"), "randomized hash container in runtime code"),
    (re.compile(r"\bflush_subnormal\b"), "verim 1e-20 flush_subnormal forbidden in blend accumulators"),
]

BANNED_COOK_PATTERNS = [
    (re.compile(r"\bunsafe\b"), "unsafe keyword in #![forbid(unsafe_code)] cooker"),
    (re.compile(r"\bHashMap\b|\bHashSet\b"), "randomized hash container in deterministic cooker"),
]

# Match ONLY attributes that guarantee test-only compilation:
# `#[cfg(test)]` or `#[cfg(all(..., test, ...))]` without `not(...)` / `any(...)`.
_CFG_TEST_ONLY = re.compile(
    r"^#\[\s*cfg\s*\(\s*(?:test|all\s*\((?:[^()]*,\s*)?test(?:\s*,[^()]*)?\))\s*\)\s*\]$"
)


def strip_cfg_test_and_comments(source: str) -> list[tuple[int, str]]:
    """Return (1-based line_no, code) lines outside comments and test-only #[cfg(test)] items."""
    out: list[tuple[int, str]] = []
    in_block_comment = False
    pending_cfg_test = False
    test_brace_depth: int | None = None

    for line_no, raw in enumerate(source.splitlines(), start=1):
        line = raw
        while True:
            if in_block_comment:
                end = line.find("*/")
                if end == -1:
                    line = ""
                    break
                line = line[end + 2 :]
                in_block_comment = False
            else:
                start = line.find("/*")
                if start == -1:
                    break
                end = line.find("*/", start + 2)
                if end == -1:
                    line = line[:start]
                    in_block_comment = True
                    break
                line = line[:start] + line[end + 2 :]
        if "//" in line:
            line = line[: line.index("//")]

        stripped = line.strip()
        if test_brace_depth is not None:
            test_brace_depth += line.count("{") - line.count("}")
            if test_brace_depth <= 0:
                test_brace_depth = None
            continue

        if _CFG_TEST_ONLY.match(stripped):
            pending_cfg_test = True
            continue

        if pending_cfg_test:
            if stripped.startswith("#["):
                continue
            if "{" in line:
                depth = line.count("{") - line.count("}")
                test_brace_depth = depth if depth > 0 else None
                pending_cfg_test = False
                continue
            if stripped.endswith(";"):
                pending_cfg_test = False
                continue

        if stripped:
            out.append((line_no, line))
    return out


def scan_source(label: str, source: str, patterns: list[tuple[re.Pattern[str], str]]) -> list[str]:
    violations: list[str] = []
    lines = strip_cfg_test_and_comments(source)
    for idx, (line_no, code) in enumerate(lines):
        # Join adjacent line when a dot-method call wraps across a newline (`x\n  .sin()`).
        window = code
        if idx + 1 < len(lines) and lines[idx + 1][1].lstrip().startswith("."):
            window = code + " " + lines[idx + 1][1].lstrip()
        for pat, reason in patterns:
            if pat.search(code) or (window is not code and pat.search(window)):
                violations.append(f"{label}:{line_no}: {reason} -> {code.strip()}")
    return violations


def run_check(root: Path) -> int:
    violations: list[str] = []
    for rel, patterns in [
        ("crates/prepose/src", BANNED_RUNTIME_PATTERNS),
        ("crates/prepose-cook/src", BANNED_COOK_PATTERNS),
    ]:
        for path in sorted((root / rel).rglob("*.rs")):
            violations.extend(
                scan_source(str(path.relative_to(root)), path.read_text(encoding="utf-8"), patterns)
            )

    if violations:
        print("Determinism hygiene check FAILED:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1
    print("Determinism hygiene check passed.")
    return 0


def self_test() -> None:
    good = (
        "pub fn ok(x: f32) -> f32 { x + 1.0 }\n"
        "#[cfg(test)]\nmod tests { fn t() { let _ = 1.0f32.sin(); } }\n"
        "#[cfg(all(test, feature = \"alloc\"))]\nmod alloc_tests { fn t() { let _ = f32::sin(1.0); } }\n"
    )
    assert scan_source("good.rs", good, BANNED_RUNTIME_PATTERNS) == []
    assert len(scan_source("bad_method.rs", "pub fn b(x: f32) -> f32 { x.sin() }\n", BANNED_RUNTIME_PATTERNS)) == 1
    assert len(scan_source("bad_assoc.rs", "pub fn b(x: f32) -> f32 { f32::sin(x) }\n", BANNED_RUNTIME_PATTERNS)) == 1
    assert len(scan_source("bad_multiline.rs", "pub fn b(x: f32) -> f32 {\n  x\n  .sin()\n}\n", BANNED_RUNTIME_PATTERNS)) >= 1
    assert len(
        scan_source(
            "bad_not_test.rs",
            "#[cfg(not(test))]\npub fn b(x: f32) -> f32 { x.sin() }\n",
            BANNED_RUNTIME_PATTERNS,
        )
    ) == 1
    assert len(
        scan_source(
            "bad_any_test.rs",
            "#[cfg(any(test, feature = \"std\"))]\npub fn b(x: f32) -> f32 { f32::mul_add(x, 1.0, 2.0) }\n",
            BANNED_RUNTIME_PATTERNS,
        )
    ) == 1
    assert len(scan_source("map.rs", "use std::collections::HashMap;\n", BANNED_COOK_PATTERNS)) == 1
    print("Determinism hygiene self-tests passed.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    raise SystemExit(run_check(ROOT))


if __name__ == "__main__":
    main()
