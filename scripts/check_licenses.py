#!/usr/bin/env python3
# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Verify Apache-2.0 SPDX headers and zero external/C-sys Cargo dependencies."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Iterable

ALLOWED_LICENSES = {"Apache-2.0", "MIT", "BSD-3-Clause", "Unicode-3.0"}
FORBIDDEN_CRATES = {
    "libc",
    "cc",
    "bindgen",
    "cmake",
    "pkg-config",
    "flate2",
    "libz-sys",
    "libz-ng-sys",
    "zstd-sys",
    "lzma-sys",
    "libjpeg-turbo-sys",
    "libwebp-sys",
    "libsqlite3-sys",
    "proj-sys",
}
CHECKED_EXTENSIONS = {
    ".rs",
    ".c",
    ".h",
    ".hxx",
    ".py",
    ".sh",
    ".toml",
    ".yml",
    ".yaml",
    ".md",
    ".map",
    ".exports",
    ".def",
    ".inc",
    ".pc",
}
CHECKED_FILENAMES = {"Dockerfile", "Makefile"}
EXEMPT_PATHS = {
    "LICENSE",
    "NOTICE",
    "TIFF-NOTES.md",
}
SKIP_DIRS = {"target", ".git", "__pycache__", ".agents"}


def iter_repo_files(root: Path) -> Iterable[Path]:
    """Yield workspace source files subject to SPDX header checks."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        rel_dir = Path(dirpath).relative_to(root)
        for name in sorted(filenames):
            rel = rel_dir / name if rel_dir != Path(".") else Path(name)
            rel_str = rel.as_posix()
            if rel_str in EXEMPT_PATHS:
                continue
            if rel.suffix in CHECKED_EXTENSIONS or name in CHECKED_FILENAMES or name.endswith(".pc.in"):
                yield rel


def has_apache_header(path: Path) -> bool:
    """Return True if the first 10 lines contain an Apache-2.0 SPDX identifier."""
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        head = "".join(fh.readline() for _ in range(10))
    return "SPDX-License-Identifier: Apache-2.0" in head


def check_spdx_headers(root: Path) -> list[str]:
    """Return list of workspace paths missing an Apache-2.0 header."""
    missing: list[str] = []
    for rel in iter_repo_files(root):
        if not has_apache_header(root / rel):
            missing.append(rel.as_posix())
    return missing


def check_cargo_metadata(metadata: dict, allow_path_members: bool = False) -> list[str]:
    """Validate zero external/C-sys/copyleft packages in cargo metadata output."""
    errors: list[str] = []
    workspace_ids = set(metadata.get("workspace_members", []))
    for pkg in metadata.get("packages", []):
        pkg_id = pkg.get("id", "")
        name = pkg.get("name", "<unknown>")
        lic = pkg.get("license") or ""
        links = pkg.get("links")
        if name in FORBIDDEN_CRATES:
            errors.append(f"Forbidden C/sys crate present: {name}")
        if links:
            errors.append(f"Native C linkage attribute (`links = {links}`) in crate {name}")
        if allow_path_members:
            if pkg.get("source") is not None:
                errors.append(f"External non-path crate dependency detected: {name} ({pkg_id})")
        elif pkg_id not in workspace_ids:
            errors.append(f"Non-workspace external crate dependency detected: {name} ({pkg_id})")
        if lic not in ALLOWED_LICENSES:
            errors.append(f"Disallowed or missing license `{lic}` on crate {name}")
    return errors


def _load_cargo_metadata(root: Path, manifest_path: Path | None = None) -> dict | None:
    """Execute offline `cargo metadata` for the root or nested workspace manifest."""
    cmd = ["cargo", "metadata", "--format-version", "1", "--offline"]
    if manifest_path is not None:
        cmd.extend(["--manifest-path", str(manifest_path)])
    proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        print(f"ERROR: cargo metadata failed:\n{proc.stderr}", file=sys.stderr)
        return None
    return json.loads(proc.stdout)


def run_checks(root: Path) -> int:
    """Execute SPDX and Cargo metadata hygiene checks against repository root."""
    missing = check_spdx_headers(root)
    if missing:
        print(f"ERROR: Missing Apache-2.0 SPDX header in {len(missing)} file(s):", file=sys.stderr)
        for m in missing:
            print(f"  - {m}", file=sys.stderr)
        return 1

    metadata = _load_cargo_metadata(root)
    if metadata is None:
        return 1

    errors = check_cargo_metadata(metadata)
    fuzz_manifest = root / "fuzz" / "Cargo.toml"
    if fuzz_manifest.is_file():
        fuzz_meta = _load_cargo_metadata(root, fuzz_manifest)
        if fuzz_meta is None:
            return 1
        errors.extend(check_cargo_metadata(fuzz_meta, allow_path_members=True))

    if errors:
        print("ERROR: Cargo dependency/license violation(s):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    pkg_count = len(metadata.get("packages", []))
    print(f"OK: All workspace files carry Apache-2.0 headers; {pkg_count} pure-Rust workspace crate(s) verified.")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = sys.argv[1:] if argv is None else argv
    root = Path(args[0]).resolve() if args else Path(__file__).resolve().parent.parent
    return run_checks(root)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
