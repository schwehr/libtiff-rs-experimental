#!/usr/bin/env python3
# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Verify shared library symbol exports, symbol versions, SONAME, NEEDED, and ELF security flags."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

EXPECTED_SONAME_BY_MAP: dict[str, str] = {
    "libtiff.map": "libtiff.so.6",
    "libgeotiff.map": "libgeotiff.so.5",
}

FORBIDDEN_NEEDED_PREFIXES: tuple[str, ...] = (
    "libz",
    "libdeflate",
    "libzstd",
    "liblzma",
    "libjpeg",
    "libturbojpeg",
    "libwebp",
    "libsharpyuv",
    "liblerc",
    "libjbig",
    "libsqlite3",
    "libproj",
)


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


def parse_nm_version_nodes(output: str) -> set[str]:
    """Extract `A` version definition node names from `nm -D --defined-only` output."""
    nodes: set[str] = set()
    for line in output.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[-2] == "A":
            nodes.add(parts[-1])
    return nodes


_VERSION_BLOCK_RE = re.compile(
    r"(?:^|(?<=[\s;]))(?:([A-Za-z0-9_.-]+)\s*)?\{([^}]*)\}\s*([^;]*);"
)


def _iter_version_blocks(map_text: str) -> list[tuple[str, list[str]]]:
    """Parse GNU ld version script blocks into `[(version_name, [global_symbols...])]`."""
    cleaned = re.sub(r"/\*.*?\*/", "", map_text, flags=re.S)
    cleaned = re.sub(r"#.*", "", cleaned)
    blocks: list[tuple[str, list[str]]] = []
    for match in _VERSION_BLOCK_RE.finditer(cleaned):
        ver = match.group(1) or ""
        body = match.group(2)
        in_global = False
        globals_in_block: list[str] = []
        for raw_tok in re.split(r"[\s;]+", body):
            tok = raw_tok.strip()
            if not tok:
                continue
            if tok == "global:":
                in_global = True
            elif tok == "local:":
                in_global = False
            elif in_global and tok != "*":
                globals_in_block.append(tok)
        blocks.append((ver, globals_in_block))
    return blocks


def parse_version_script(map_text: str) -> dict[str, str]:
    """Parse GNU ld version script into `{symbol: version_node}` (`""` for anonymous scripts)."""
    mapping: dict[str, str] = {}
    for ver, syms in _iter_version_blocks(map_text):
        for sym in syms:
            mapping[sym] = ver
    return mapping


def parse_version_nodes(map_text: str) -> tuple[set[str], set[str]]:
    """Return `(all_nodes, empty_weak_nodes)` declared in a GNU ld version script."""
    all_nodes: set[str] = set()
    weak_nodes: set[str] = set()
    for ver, syms in _iter_version_blocks(map_text):
        if not ver:
            continue
        all_nodes.add(ver)
        if not syms:
            weak_nodes.add(ver)
    return all_nodes, weak_nodes


def parse_readelf_version_defs(readelf_v: str) -> dict[str, set[str]]:
    """Parse `.gnu.version_d` entries from `readelf -V` into {node_name: {flags...}}."""
    defs: dict[str, set[str]] = {}
    verdef_re = re.compile(r"Flags:\s*(.*?)\s+Index:\s*\d+\s+Cnt:\s*\d+\s+Name:\s*(\S+)")
    for match in verdef_re.finditer(readelf_v):
        flags_raw, name = match.group(1), match.group(2)
        flags = {
            tok.strip()
            for tok in re.split(r"[\s,|]+", flags_raw)
            if tok.strip() and tok.strip() != "none"
        }
        defs[name] = flags
    return defs


def check_elf_security(
    readelf_d: str,
    readelf_l: str,
    *,
    expected_soname: str | None = None,
) -> list[str]:
    """Verify ELF binary has no TEXTREL, has BIND_NOW/RELRO, NX GNU_STACK, SONAME, and no C codecs."""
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

    if expected_soname is not None:
        sonames = re.findall(r"\(SONAME\)\s+Library soname:\s+\[([^\]]+)\]", readelf_d)
        if not sonames:
            errors.append(f"ELF missing DT_SONAME (expected `{expected_soname}`)")
        elif expected_soname not in sonames:
            errors.append(
                f"ELF DT_SONAME mismatch: expected `{expected_soname}`, found `{', '.join(sonames)}`"
            )

    needed_libs = re.findall(r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]", readelf_d)
    for lib in needed_libs:
        lib_l = lib.lower()
        for prefix in FORBIDDEN_NEEDED_PREFIXES:
            if lib_l == prefix or lib_l.startswith(f"{prefix}.so") or lib_l.startswith(f"{prefix}-"):
                errors.append(f"ELF links forbidden C codec DT_NEEDED library `{lib}`")
                break

    return errors


def compare_exports(
    actual: dict[str, set[str]],
    expected_map: dict[str, str],
) -> list[str]:
    """Verify exact 1:1 parity between actual dynamic exports and expected symbols/versions."""
    errors: list[str] = []
    for sym, expected_ver in sorted(expected_map.items()):
        if sym not in actual:
            desc = f"version `{expected_ver}`" if expected_ver else "unversioned"
            errors.append(f"Missing exported symbol `{sym}` (expected {desc})")
        elif expected_ver:
            if expected_ver not in actual[sym]:
                found = ", ".join(sorted(actual[sym])) or "<unversioned>"
                errors.append(
                    f"Version mismatch for `{sym}`: expected `{expected_ver}`, found `{found}`"
                )
        elif actual[sym]:
            found = ", ".join(sorted(actual[sym]))
            errors.append(
                f"Version mismatch for `{sym}`: expected `<unversioned>`, found `{found}`"
            )
    for extra_sym in sorted(set(actual) - set(expected_map)):
        found = ", ".join(sorted(actual[extra_sym])) or "<unversioned>"
        errors.append(f"Unexpected extra exported symbol `{extra_sym}` ({found})")
    return errors


def check_version_nodes(
    actual_nodes: set[str],
    all_expected_nodes: set[str],
    weak_expected_nodes: set[str],
    ver_defs: dict[str, set[str]],
) -> list[str]:
    """Verify expected ELF version nodes match `A`/`WEAK` declarations and no unexpected nodes exist."""
    errors: list[str] = []
    for node in sorted(all_expected_nodes):
        if node not in actual_nodes:
            errors.append(f"Missing ELF version definition `A` node `{node}`")
    non_base_defs = {name for name, flags in ver_defs.items() if "BASE" not in flags}
    for extra_node in sorted((actual_nodes | non_base_defs) - all_expected_nodes):
        errors.append(f"Unexpected extra ELF version definition node `{extra_node}`")
    for weak_node in sorted(weak_expected_nodes):
        if "WEAK" not in ver_defs.get(weak_node, set()):
            errors.append(
                f"Version node `{weak_node}` missing expected `WEAK` flag in `.gnu.version_d`"
            )
    return errors


def verify_elf_binary(
    so_path: Path,
    map_path: Path,
    expected_soname: str | None = None,
) -> list[str]:
    """Run nm + readelf checks on a built ELF shared library against a version map."""
    nm_out = subprocess.check_output(["nm", "-D", "--defined-only", str(so_path)], text=True)
    dyn_out = subprocess.check_output(["readelf", "-d", str(so_path)], text=True)
    seg_out = subprocess.check_output(["readelf", "-lW", str(so_path)], text=True)
    ver_out = subprocess.check_output(["readelf", "-V", str(so_path)], text=True)

    map_text = map_path.read_text(encoding="utf-8")
    actual = parse_nm_dynamic(nm_out)
    actual_nodes = parse_nm_version_nodes(nm_out)
    expected = parse_version_script(map_text)
    all_nodes, weak_nodes = parse_version_nodes(map_text)
    ver_defs = parse_readelf_version_defs(ver_out)
    soname = EXPECTED_SONAME_BY_MAP.get(map_path.name) if expected_soname is None else expected_soname

    errors = check_elf_security(dyn_out, seg_out, expected_soname=soname)
    errors.extend(compare_exports(actual, expected))
    errors.extend(check_version_nodes(actual_nodes, all_nodes, weak_nodes, ver_defs))
    return errors


def _parse_cli_args(args: list[str]) -> tuple[Path, Path, Path | None, str | None] | None:
    positional: list[str] = []
    json_out: Path | None = None
    soname: str | None = None
    idx = 0
    while idx < len(args):
        arg = args[idx]
        if arg == "--json-out":
            if idx + 1 >= len(args):
                return None
            json_out = Path(args[idx + 1])
            idx += 2
        elif arg.startswith("--json-out="):
            val = arg.split("=", 1)[1]
            if not val:
                return None
            json_out = Path(val)
            idx += 1
        elif arg == "--soname":
            if idx + 1 >= len(args):
                return None
            soname = args[idx + 1]
            idx += 2
        elif arg.startswith("-"):
            return None
        else:
            positional.append(arg)
            idx += 1

    if len(positional) < 2 or len(positional) > 3:
        return None
    if len(positional) == 3:
        if json_out is not None:
            return None
        json_out = Path(positional[2])
    return Path(positional[0]), Path(positional[1]), json_out, soname


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint: check_abi_symbols.py <shared.so> <version.map> [--json-out path | json_out] [--soname name]."""
    args = sys.argv[1:] if argv is None else argv
    parsed = _parse_cli_args(args)
    if parsed is None:
        print(
            "Usage: check_abi_symbols.py <shared_lib.so> <version.map> [--json-out path | json_out] [--soname name]",
            file=sys.stderr,
        )
        return 2
    so_path, map_path, json_out, soname = parsed
    errors = verify_elf_binary(so_path, map_path, expected_soname=soname)
    if json_out is not None:
        json_out.write_text(json.dumps({"ok": not errors, "errors": errors}, indent=2), encoding="utf-8")
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print(f"OK: {so_path.name} matches {map_path.name} and satisfies ELF RELRO/NX/no-TEXTREL checks.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
