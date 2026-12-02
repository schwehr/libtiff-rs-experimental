#!/usr/bin/env python3
# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Build and run Rust + C ABI tests under instrumentation and enforce >99.0% coverage."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

THRESHOLD_PCT = 99.0


def evaluate_summary(summary: dict[str, Any], label: str) -> list[str]:
    """Validate lines, regions, functions (and branches if instrumented) exceed 99.0%."""
    errors: list[str] = []
    for metric in ("lines", "regions", "functions"):
        info = summary.get(metric, {})
        count = info.get("count", 0)
        pct = float(info.get("percent", 0.0))
        if count == 0:
            errors.append(f"{label}: {metric} count is 0")
        elif pct <= THRESHOLD_PCT:
            errors.append(f"{label}: {metric} coverage {pct:.2f}% <= {THRESHOLD_PCT:.1f}%")
    branches = summary.get("branches", {})
    if branches.get("count", 0) > 0:
        bpct = float(branches.get("percent", 0.0))
        if bpct <= THRESHOLD_PCT:
            errors.append(f"{label}: branches coverage {bpct:.2f}% <= {THRESHOLD_PCT:.1f}%")
    return errors


def resolve_llvm_tools() -> tuple[str, str]:
    """Locate llvm-profdata and llvm-cov binaries respecting env overrides."""
    profdata = os.environ.get("LLVM_PROFDATA") or shutil.which("llvm-profdata-21") or "llvm-profdata"
    cov = os.environ.get("LLVM_COV") or shutil.which("llvm-cov-21") or "llvm-cov"
    return profdata, cov


def expected_cdylib_name() -> str:
    """Return platform shared library filename for `c_variadic_abi`."""
    if sys.platform.startswith("win"):
        return "c_variadic_abi.dll"
    if sys.platform == "darwin":
        return "libc_variadic_abi.dylib"
    return "libc_variadic_abi.so"


def extra_cdylib_names() -> list[str]:
    """Return platform shared library filenames for `libtiff-cabi` and `libgeotiff-cabi`."""
    if sys.platform.startswith("win"):
        return ["tiff.dll", "geotiff.dll"]
    if sys.platform == "darwin":
        return ["libtiff.dylib", "libgeotiff.dylib"]
    return ["libtiff.so", "libgeotiff.so"]


def aggregate_crate_metrics(export_json: dict[str, Any], root: Path) -> dict[str, dict[str, Any]]:
    """Group per-file llvm-cov metrics by workspace crate under `crates/<name>/src`."""
    crates: dict[str, dict[str, dict[str, int]]] = {}
    root_resolved = root.resolve()

    for block in export_json.get("data", []):
        for file_entry in block.get("files", []):
            fpath = Path(file_entry["filename"]).resolve()
            try:
                rel = fpath.relative_to(root_resolved)
            except ValueError:
                continue
            parts = rel.parts
            if len(parts) >= 4 and parts[0] == "crates" and parts[2] == "src":
                group = f"crates/{parts[1]}"
            else:
                continue

            g = crates.setdefault(
                group,
                {
                    "lines": {"count": 0, "covered": 0},
                    "regions": {"count": 0, "covered": 0},
                    "functions": {"count": 0, "covered": 0},
                    "branches": {"count": 0, "covered": 0},
                },
            )
            fsummary = file_entry["summary"]
            for metric in ("lines", "regions", "functions", "branches"):
                m = fsummary.get(metric, {})
                cnt = int(m.get("count", 0))
                if metric == "functions":
                    cov = int(m.get("covered", 0))
                else:
                    notcov = int(m.get("notcovered", 0))
                    cov = cnt - notcov if "covered" not in m else int(m.get("covered", 0))
                g[metric]["count"] += cnt
                g[metric]["covered"] += cov

    result: dict[str, dict[str, Any]] = {}
    ws_total = {
        "lines": {"count": 0, "covered": 0},
        "regions": {"count": 0, "covered": 0},
        "functions": {"count": 0, "covered": 0},
        "branches": {"count": 0, "covered": 0},
    }
    for group, metrics in sorted(crates.items()):
        entry: dict[str, Any] = {}
        for metric, counts in metrics.items():
            cnt = counts["count"]
            cov = counts["covered"]
            ws_total[metric]["count"] += cnt
            ws_total[metric]["covered"] += cov
            pct = (100.0 * cov / cnt) if cnt > 0 else 0.0
            entry[metric] = {"count": cnt, "covered": cov, "percent": round(pct, 4)}
        result[group] = entry

    ws_entry: dict[str, Any] = {}
    for metric, counts in ws_total.items():
        cnt = counts["count"]
        cov = counts["covered"]
        pct = (100.0 * cov / cnt) if cnt > 0 else 0.0
        ws_entry[metric] = {"count": cnt, "covered": cov, "percent": round(pct, 4)}
    ws_entry["branches_measured"] = ws_total["branches"]["count"] > 0
    result["workspace_total"] = ws_entry
    return result


def discover_workspace_crates(root: Path) -> set[str]:
    """Discover workspace crate directories (`crates/<name>`) via `cargo metadata`."""
    proc = subprocess.run(
        ["cargo", "metadata", "--no-deps", "--format-version", "1", "--offline"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return set()
    meta = json.loads(proc.stdout)
    root_resolved = root.resolve()
    names: set[str] = set()
    for pkg in meta.get("packages", []):
        mpath = Path(pkg["manifest_path"]).resolve().parent
        try:
            rel = mpath.relative_to(root_resolved)
            if len(rel.parts) == 2 and rel.parts[0] == "crates":
                names.add(rel.as_posix())
        except ValueError:
            continue
    return names


def discover_test_binaries(cov_target_dir: Path, raw_json_lines: str) -> list[Path]:
    """Extract compiled Cargo test executable paths from cargo --message-format=json."""
    bins: list[Path] = []
    for line in raw_json_lines.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        msg = json.loads(line)
        if msg.get("reason") == "compiler-artifact" and msg.get("profile", {}).get("test"):
            exe = msg.get("executable")
            if exe:
                p = Path(exe)
                if p.exists() and str(p).startswith(str(cov_target_dir)):
                    bins.append(p)
    return bins


def discover_crate_objects(
    root: Path, cov_target_dir: Path, raw_json_lines: str
) -> dict[str, list[Path]]:
    """Group compiled Cargo test, CLI binary, and C-ABI shared objects per workspace crate."""
    root_resolved = root.resolve()
    buckets: dict[str, dict[str, list[Path]]] = {}
    for line in raw_json_lines.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        msg = json.loads(line)
        if msg.get("reason") != "compiler-artifact":
            continue
        exe = msg.get("executable")
        manifest = msg.get("manifest_path")
        if not exe or not manifest:
            continue
        p = Path(exe)
        if not p.exists() or not str(p).startswith(str(cov_target_dir)):
            continue
        try:
            rel = Path(manifest).resolve().parent.relative_to(root_resolved)
        except ValueError:
            continue
        if len(rel.parts) != 2 or rel.parts[0] != "crates":
            continue
        pkg = rel.as_posix()
        bucket = buckets.setdefault(
            pkg, {"integ": [], "real_bin": [], "bin_stub": [], "unit": [], "so": []}
        )
        kinds = msg.get("target", {}).get("kind", [])
        is_test = bool(msg.get("profile", {}).get("test"))
        if is_test and "test" in kinds:
            bucket["integ"].append(p)
        elif (not is_test) and "bin" in kinds:
            bucket["real_bin"].append(p)
        elif is_test and kinds == ["bin"]:
            bucket["bin_stub"].append(p)
        elif is_test:
            bucket["unit"].append(p)

    extras = extra_cdylib_names()
    extra_map = {
        "crates/c-variadic-abi": [
            cov_target_dir / "debug" / expected_cdylib_name(),
            cov_target_dir / "c_tests" / "variadic_abi_test",
        ],
        "crates/libtiff-cabi": [cov_target_dir / "debug" / extras[0]],
        "crates/libgeotiff-cabi": [cov_target_dir / "debug" / extras[1]],
    }
    ordered_by_crate: dict[str, list[Path]] = {}
    for pkg, bucket in sorted(buckets.items()):
        so_list = [ep for ep in extra_map.get(pkg, []) if ep.exists()]
        integ_sorted = sorted(bucket["integ"], key=lambda item: item.name, reverse=True)
        bins = bucket["real_bin"] if bucket["real_bin"] else bucket["bin_stub"]
        if so_list and integ_sorted:
            raw_list = integ_sorted + so_list + bins + bucket["unit"]
        else:
            raw_list = bucket["unit"] + integ_sorted + bins + so_list
        deduped: list[Path] = []
        seen: set[Path] = set()
        for item in raw_list:
            if item not in seen:
                seen.add(item)
                deduped.append(item)
        ordered_by_crate[pkg] = deduped
    return ordered_by_crate


def run_coverage(root: Path) -> int:
    """Execute instrumented Rust + C tests, export LCOV/HTML/JSON, and enforce >99.0%."""
    cov_dir = root / "target" / "coverage"
    profraw_dir = cov_dir / "profraw"
    if profraw_dir.exists():
        shutil.rmtree(profraw_dir)
    profraw_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = str(cov_dir)
    env["RUSTFLAGS"] = "-C instrument-coverage"
    env["LLVM_PROFILE_FILE"] = str(profraw_dir / "rust_%p_%m.profraw")

    cdylib_env = env.copy()
    vscript = root / "include" / "c_tests" / "variadic_abi.map"
    vwrapper = root / "scripts" / "versioned_cc.sh"
    extra_pkgs: list[str] = []
    for extra_pkg in ("libtiff-cabi", "libgeotiff-cabi"):
        if (root / "crates" / extra_pkg / "Cargo.toml").is_file():
            extra_pkgs.extend(["-p", extra_pkg])
    if sys.platform.startswith("linux") and vscript.exists() and vwrapper.exists():
        cdylib_env["LIBTIFF_AUTO_VERSION_SCRIPT"] = "1"
        cdylib_env["RUSTFLAGS"] = f"-C instrument-coverage -C linker={vwrapper}"

    if extra_pkgs:
        build_extra = subprocess.run(
            ["cargo", "build", *extra_pkgs, "--offline"],
            cwd=root,
            env=cdylib_env,
            capture_output=True,
            text=True,
            check=False,
        )
        if build_extra.returncode != 0:
            print(build_extra.stderr, file=sys.stderr)
            return 1

    if sys.platform.startswith("linux"):
        debug_dir = cov_dir / "debug"
        for soname, target_name in (("libtiff.so.6", "libtiff.so"), ("libgeotiff.so.5", "libgeotiff.so")):
            target_lib = debug_dir / target_name
            soname_link = debug_dir / soname
            if target_lib.exists() and not soname_link.exists():
                soname_link.symlink_to(target_lib)

    build_proc = subprocess.run(
        ["cargo", "test", "--workspace", "--offline", "--no-run", "--message-format=json"],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if build_proc.returncode != 0:
        print(build_proc.stderr, file=sys.stderr)
        return 1

    build_cdylib = subprocess.run(
        ["cargo", "build", "-p", "c-variadic-abi", "--features", "c-abi-probes", "--offline"],
        cwd=root,
        env=cdylib_env,
        capture_output=True,
        text=True,
        check=False,
    )
    if build_cdylib.returncode != 0:
        print(build_cdylib.stderr, file=sys.stderr)
        return 1

    test_bins = discover_test_binaries(cov_dir, build_proc.stdout)
    if not test_bins:
        print("ERROR: No instrumented Cargo test binaries found.", file=sys.stderr)
        return 1

    for tb in test_bins:
        run_proc = subprocess.run([str(tb)], cwd=root, env=env, check=False)
        if run_proc.returncode != 0:
            print(f"ERROR: Instrumented test binary failed: {tb}", file=sys.stderr)
            return 1

    c_makefile = root / "include" / "c_tests" / "Makefile"
    cdylib_path = cov_dir / "debug" / expected_cdylib_name()
    if c_makefile.exists():
        if not cdylib_path.exists():
            print(f"ERROR: Missing instrumented C-ABI shared library: {cdylib_path}", file=sys.stderr)
            return 1
        c_build = subprocess.run(
            [
                "make",
                "-C",
                str(c_makefile.parent),
                "COV=1",
                f"LIB_DIR={cdylib_path.parent}",
                f"OUT_DIR={cov_dir / 'c_tests'}",
                "run",
            ],
            cwd=root,
            env=env,
            check=False,
        )
        if c_build.returncode != 0:
            print("ERROR: C ABI coverage tests failed.", file=sys.stderr)
            return 1
        c_test_bin = cov_dir / "c_tests" / "variadic_abi_test"
        if c_test_bin.exists():
            test_bins.append(c_test_bin)
        test_bins.append(cdylib_path)
    for extra_name in extra_cdylib_names():
        extra_path = cov_dir / "debug" / extra_name
        if extra_path.exists():
            test_bins.append(extra_path)

    profraws = sorted(str(p) for p in profraw_dir.glob("*.profraw"))
    if not profraws:
        print("ERROR: No .profraw files generated.", file=sys.stderr)
        return 1

    llvm_profdata, llvm_cov = resolve_llvm_tools()
    profdata = cov_dir / "merged.profdata"
    subprocess.run(
        [llvm_profdata, "merge", "-sparse", *profraws, "-o", str(profdata)],
        check=True,
    )

    object_args: list[str] = [str(test_bins[0])]
    for tb in test_bins[1:]:
        object_args.extend(["-object", str(tb)])

    crate_objs = discover_crate_objects(root, cov_dir, build_proc.stdout)
    if crate_objs:
        combined_data: list[Any] = []
        lcov_parts: list[str] = []
        for pkg, objs in crate_objs.items():
            c_args: list[str] = [str(objs[0])]
            for obj in objs[1:]:
                c_args.extend(["-object", str(obj)])
            src_dir = (root / pkg / "src").resolve()
            if src_dir.is_dir():
                c_args.append(str(src_dir))
            exp = subprocess.run(
                [llvm_cov, "export", "-summary-only", f"-instr-profile={profdata}", *c_args],
                capture_output=True,
                text=True,
                check=True,
            )
            combined_data.extend(json.loads(exp.stdout).get("data", []))
            lc = subprocess.run(
                [llvm_cov, "export", "-format=lcov", f"-instr-profile={profdata}", *c_args],
                capture_output=True,
                text=True,
                check=True,
            )
            if lc.stdout:
                lcov_parts.append(lc.stdout)
        export_json = {"data": combined_data}
        lcov_text = "\n".join(lcov_parts)
    else:
        export_proc = subprocess.run(
            [llvm_cov, "export", "-summary-only", f"-instr-profile={profdata}", *object_args],
            capture_output=True,
            text=True,
            check=True,
        )
        export_json = json.loads(export_proc.stdout)
        lcov_proc = subprocess.run(
            [llvm_cov, "export", "-format=lcov", f"-instr-profile={profdata}", *object_args],
            capture_output=True,
            text=True,
            check=True,
        )
        lcov_text = lcov_proc.stdout

    grouped = aggregate_crate_metrics(export_json, root)

    out_path = root / ".agents" / "coverage_latest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(grouped, indent=2) + "\n", encoding="utf-8")
    (root / ".agents" / "coverage_latest.lcov").write_text(lcov_text, encoding="utf-8")
    html_dir = cov_dir / "html"
    html_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            llvm_cov,
            "show",
            "-format=html",
            f"-output-dir={html_dir}",
            f"-instr-profile={profdata}",
            *object_args,
        ],
        check=True,
    )

    errors: list[str] = []
    expected_crates = discover_workspace_crates(root)
    for crate_name in sorted(expected_crates - set(grouped.keys())):
        errors.append(f"Workspace crate `{crate_name}` has no instrumented coverage data")

    for label, summary in grouped.items():
        lines = summary["lines"]["percent"]
        regs = summary["regions"]["percent"]
        funcs = summary["functions"]["percent"]
        br = summary["branches"]
        br_str = f", branches={br['percent']:.2f}% ({br['count']})" if br["count"] > 0 else ""
        print(f"COV {label:25s}: lines={lines:.2f}%, regions={regs:.2f}%, functions={funcs:.2f}%{br_str}")
        errors.extend(evaluate_summary(summary, label))

    if "workspace_total" not in grouped or grouped["workspace_total"]["lines"]["count"] == 0:
        errors.append("workspace_total has zero instrumented lines")

    if errors:
        print("\nCOVERAGE GATE FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("\nOK: All crates and workspace total exceed 99.0% coverage.")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = sys.argv[1:] if argv is None else argv
    root = Path(args[0]).resolve() if args else Path(__file__).resolve().parent.parent
    return run_coverage(root)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
