#!/usr/bin/env python3
# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Verify shared library symbol exports, symbol versions, and ELF security flags."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path


def parse_nm_dynamic(output: str) -> dict[str, set[str]]:
    """Parse `nm -D --defined-only` output into {symbol: {versions...}}."""
    symbols: dict[str, set[str]] = {}
    for line in output.splitlines():
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        sym_type = parts[-2]
        name_ver = parts[-1]
        if sym_type == "A":
            # Version definition node (e.g., `00000000 A LIBTIFF_4.0`)
            continue
        if "@@" in name_ver:
            name, ver = name_ver.split("@@", 1)
            symbols.setdefault(name, set()).add(ver)
        elif "@" in name_ver:
            name, ver = name_ver.split("@", 1)
            symbols.setdefault(name, set()).add(ver)
        else:
            symbols.setdefault(name_ver, set())
    return symbols


def parse_version_script(map_text: str) -> dict[str, str]:
    """Parse GNU ld version script into {symbol: version_node}."""
    mapping: dict[str, str] = {}
    cleaned = re.sub(r"/\*.*?\*/", "", map_text, flags=re.S)
    cleaned = re.sub(r"#.*", "", cleaned)
    block_re = re.compile(r"([A-Za-z0-9_.-]+)\s*\{([^}]*)\}\s*([^;]*);")
    for match in block_re.finditer(cleaned):
        ver = match.group(1)
        body = match.group(2)
        in_global = False
        for raw_tok in re.split(r"[\s;]+", body):
            tok = raw_tok.strip()
            if not tok:
                continue
            if tok == "global:":
                in_global = True
            elif tok == "local:":
                in_global = False
            elif in_global and tok != "*":
                mapping[tok] = ver
    return mapping


def check_elf_security(readelf_d: str, readelf_l: str) -> list[str]:
    """Verify ELF binary has no TEXTREL, has BIND_NOW/RELRO, and has NX GNU_STACK."""
    errors: list[str] = []
    if re.search(r"\bTEXTREL\b", readelf_d):
        errors.append("ELF contains forbidden DT_TEXTREL (SELinux execmod violation)")
    if "BIND_NOW" not in readelf_d:
        errors.append("ELF missing BIND_NOW (-Wl,-z,now)")
    if "GNU_RELRO" not in readelf_l:
        errors.append("ELF missing GNU_RELRO (-Wl,-z,relro)")
    for line in readelf_l.splitlines():
        if "GNU_STACK" in line:
            if re.search(r"\s[RW]*E[RW]*(?:\s|$)", line):
                errors.append(f"ELF has executable GNU_STACK: {line.strip()}")
            break
    else:
        errors.append("ELF missing PT_GNU_STACK program header")
    return errors


def compare_exports(
    actual: dict[str, set[str]],
    expected_map: dict[str, str],
) -> list[str]:
    """Verify every expected symbol exists and carries the expected version node."""
    errors: list[str] = []
    for sym, expected_ver in sorted(expected_map.items()):
        if sym not in actual:
            errors.append(f"Missing exported symbol `{sym}` (expected version `{expected_ver}`)")
        elif expected_ver not in actual[sym]:
            found = ", ".join(sorted(actual[sym])) or "<unversioned>"
            errors.append(
                f"Version mismatch for `{sym}`: expected `{expected_ver}`, found `{found}`"
            )
    return errors


def verify_elf_binary(so_path: Path, map_path: Path) -> list[str]:
    """Run nm + readelf checks on a built ELF shared library against a version map."""
    nm_out = subprocess.check_output(["nm", "-D", "--defined-only", str(so_path)], text=True)
    dyn_out = subprocess.check_output(["readelf", "-d", str(so_path)], text=True)
    seg_out = subprocess.check_output(["readelf", "-lW", str(so_path)], text=True)

    actual = parse_nm_dynamic(nm_out)
    expected = parse_version_script(map_path.read_text(encoding="utf-8"))
    errors = check_elf_security(dyn_out, seg_out)
    errors.extend(compare_exports(actual, expected))
    return errors


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint: check_abi_symbols.py <shared.so> <version.map> [--json-out path]."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) < 2:
        print("Usage: check_abi_symbols.py <shared_lib.so> <version.map> [json_out]", file=sys.stderr)
        return 2
    so_path = Path(args[0])
    map_path = Path(args[1])
    errors = verify_elf_binary(so_path, map_path)
    if len(args) >= 3:
        Path(args[2]).write_text(json.dumps({"ok": not errors, "errors": errors}, indent=2))
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print(f"OK: {so_path.name} matches {map_path.name} and satisfies ELF RELRO/NX/no-TEXTREL checks.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
