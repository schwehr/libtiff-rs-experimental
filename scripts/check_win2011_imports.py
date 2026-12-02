#!/usr/bin/env python3
# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Verify PE32/PE32+ imports contain zero post-NT-6.1 (Windows 2011 / Win7) Win32 APIs."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

# Post-NT-6.1 APIs (introduced in Windows 8 / 8.1 / 10 / 11) forbidden as static imports
# so DLLs and binaries remain loadable on Windows 2011 (NT 6.1 SP1) as well as Windows 11.
FORBIDDEN_POST_WIN2011_APIS = {
    "WaitOnAddress",
    "WakeByAddressSingle",
    "WakeByAddressAll",
    "GetSystemTimePreciseAsFileTime",
    "CreateFile2",
    "CopyFile2",
    "GetCurrentThreadStackLimits",
    "GetOverlappedResultEx",
    "InitializeSynchronizationBarrier",
    "VirtualAlloc2",
    "VirtualAlloc2FromApp",
    "MapViewOfFile3",
    "MapViewOfFileNuma2",
    "GetThreadDescription",
    "SetThreadDescription",
    "PrefetchVirtualMemory",
    "DiscardVirtualMemory",
    "OfferVirtualMemory",
    "ReclaimVirtualMemory",
    "AddDllDirectory",
    "SetDefaultDllDirectories",
    "GetProcessMitigationPolicy",
    "SetProcessMitigationPolicy",
    "ProcessPrng",
}

FORBIDDEN_DLL_PREFIXES = (
    "api-ms-win-core-synch-l1-2-",
    "api-ms-win-core-realtime-l1-1-1",
    "api-ms-win-core-path-l1-1-0",
    "api-ms-win-core-file-l1-2-",
    "api-ms-win-core-processthreads-l1-1-2",
    "bcryptprimitives",
    "ext-ms-win-",
)

MAX_DESCRIPTORS_PER_DIR = 512
MAX_THUNKS_PER_DESCRIPTOR = 8192


def _rva_to_offset(rva: int, sections: list[tuple[int, int, int, int]]) -> int | None:
    for vaddr, vsize, raw_size, raw_ptr in sections:
        span = max(vsize, raw_size)
        if vaddr <= rva < vaddr + span:
            return raw_ptr + (rva - vaddr)
    return None


def _read_cstr(data: bytes, offset: int) -> str:
    if offset < 0 or offset >= len(data):
        return ""
    end = data.find(b"\x00", offset)
    if end == -1:
        end = len(data)
    return data[offset:end].decode("ascii", errors="replace")


def _read_thunks(
    data: bytes,
    thunk_rva: int,
    sections: list[tuple[int, int, int, int]],
    is_64: bool,
) -> list[str]:
    thunk_off = _rva_to_offset(thunk_rva, sections)
    if thunk_off is None:
        return []
    syms: list[str] = []
    step = 8 if is_64 else 4
    ord_flag = (1 << 63) if is_64 else (1 << 31)
    fmt = "<Q" if is_64 else "<I"
    count = 0
    while thunk_off + step <= len(data) and count < MAX_THUNKS_PER_DESCRIPTOR:
        count += 1
        val = struct.unpack_from(fmt, data, thunk_off)[0]
        thunk_off += step
        if val == 0:
            break
        if val & ord_flag:
            syms.append(f"ORDINAL#{val & 0xFFFF}")
        else:
            hint_off = _rva_to_offset(val & 0x7FFFFFFF, sections)
            if hint_off is not None and hint_off + 2 < len(data):
                syms.append(_read_cstr(data, hint_off + 2))
    return syms


def parse_pe_imports(data: bytes) -> dict[str, list[str]]:
    """Extract {dll_name: [imported_symbol_or_ordinal,...]} from raw PE32/PE32+ bytes."""
    if len(data) < 0x40 or data[:2] != b"MZ":
        raise ValueError("Not a valid MZ/PE executable or DLL")
    pe_offset = struct.unpack_from("<I", data, 0x3C)[0]
    if pe_offset + 24 > len(data) or data[pe_offset : pe_offset + 4] != b"PE\x00\x00":
        raise ValueError("Missing PE signature")

    coff_off = pe_offset + 4
    _, num_sections, _, _, _, opt_size, _ = struct.unpack_from("<HHIIIHH", data, coff_off)
    opt_off = coff_off + 20
    if opt_off + opt_size > len(data) or opt_size < 96:
        raise ValueError("Truncated PE optional header")

    magic = struct.unpack_from("<H", data, opt_off)[0]
    if magic == 0x20B:  # PE32+
        is_64 = True
        dd_off = opt_off + 112
    elif magic == 0x10B:  # PE32
        is_64 = False
        dd_off = opt_off + 96
    else:
        raise ValueError(f"Unsupported PE optional magic: 0x{magic:x}")

    if opt_size < (dd_off - opt_off) or dd_off > len(data):
        raise ValueError("Missing PE data directory count")
    num_rva_and_sizes = struct.unpack_from("<I", data, dd_off - 4)[0]

    sec_off = opt_off + opt_size
    sections: list[tuple[int, int, int, int]] = []
    for i in range(num_sections):
        cur = sec_off + i * 40
        if cur + 40 > len(data):
            raise ValueError("Truncated PE section table")
        vsize, vaddr, raw_size, raw_ptr = struct.unpack_from("<IIII", data, cur + 8)
        sections.append((vaddr, vsize, raw_size, raw_ptr))

    if num_rva_and_sizes < 2 or opt_off + opt_size < dd_off + 16:
        return {}

    imports: dict[str, list[str]] = {}
    import_rva, import_size = struct.unpack_from("<II", data, dd_off + 8)
    if import_rva != 0 and import_size != 0:
        desc_off = _rva_to_offset(import_rva, sections)
        if desc_off is None:
            raise ValueError("Import directory RVA outside any section")
        desc_limit = min(MAX_DESCRIPTORS_PER_DIR, max(1, import_size // 20))
        for _ in range(desc_limit):
            if desc_off + 20 > len(data):
                break
            oft, _, _, name_rva, ft = struct.unpack_from("<IIIII", data, desc_off)
            if oft == 0 and name_rva == 0 and ft == 0:
                break
            desc_off += 20
            dll_off = _rva_to_offset(name_rva, sections)
            dll_name = _read_cstr(data, dll_off) if dll_off is not None else "<unknown>"
            thunk_rva = oft if oft != 0 else ft
            syms = _read_thunks(data, thunk_rva, sections, is_64)
            imports.setdefault(dll_name, []).extend(syms)

    # Also inspect DataDirectory[13] (`IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT`) if present.
    if num_rva_and_sizes >= 14 and opt_off + opt_size >= dd_off + 14 * 8:
        delay_rva, delay_size = struct.unpack_from("<II", data, dd_off + 13 * 8)
        if delay_rva != 0 and delay_size >= 32:
            d_off = _rva_to_offset(delay_rva, sections)
            if d_off is not None:
                d_limit = min(MAX_DESCRIPTORS_PER_DIR, delay_size // 32)
                for _ in range(d_limit):
                    if d_off + 32 > len(data):
                        break
                    attrs, dll_rva, _, _, int_rva, _, _, _ = struct.unpack_from(
                        "<IIIIIIII", data, d_off
                    )
                    if attrs == 0 and dll_rva == 0 and int_rva == 0:
                        break
                    d_off += 32
                    if (attrs & 1) != 0:  # RVA-based descriptor
                        dll_off = _rva_to_offset(dll_rva, sections)
                        dll_name = _read_cstr(data, dll_off) if dll_off is not None else "<unknown>"
                        syms = _read_thunks(data, int_rva, sections, is_64)
                        imports.setdefault(dll_name, []).extend(syms)

    return imports


def parse_dumpbin_imports(text: str) -> dict[str, list[str]]:
    """Parse `dumpbin /imports` stdout text into {dll_name: [symbol,...]}."""
    imports: dict[str, list[str]] = {}
    current_dll: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if line.lower().endswith(".dll"):
            current_dll = line.split()[-1]
            imports.setdefault(current_dll, [])
        elif current_dll and line and not line.startswith("Summary") and "Import" not in line:
            parts = line.split()
            if len(parts) >= 2 and all(c in "0123456789abcdefABCDEF" for c in parts[0]):
                imports[current_dll].append(parts[-1])
    return imports


def check_nt61_imports(imports: dict[str, list[str]]) -> list[str]:
    """Return list of NT 6.1 (Windows 2011) compatibility violations."""
    errors: list[str] = []
    for dll, syms in sorted(imports.items()):
        dll_l = dll.lower()
        for prefix in FORBIDDEN_DLL_PREFIXES:
            if dll_l.startswith(prefix):
                errors.append(f"Post-NT-6.1 API-set DLL imported: {dll}")
        for sym in syms:
            if sym in FORBIDDEN_POST_WIN2011_APIS:
                errors.append(f"Post-NT-6.1 Win32 symbol imported: {dll}!{sym}")
    return errors


def inspect_path(target: Path) -> list[str]:
    """Inspect a PE file, dumpbin text file, or directory of PE artifacts."""
    files: list[Path] = []
    if target.is_dir():
        files = sorted(
            p for p in target.iterdir() if p.is_file() and p.suffix.lower() in {".dll", ".exe"}
        )
        if not files:
            return [f"No .dll or .exe PE binaries found in directory `{target}`"]
    else:
        files = [target]

    errors: list[str] = []
    for item in files:
        raw = item.read_bytes()
        if raw[:2] == b"MZ":
            imports = parse_pe_imports(raw)
        else:
            imports = parse_dumpbin_imports(raw.decode("utf-8", errors="replace"))
        for err in check_nt61_imports(imports):
            errors.append(f"{item.name}: {err}")
    return errors


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print("Usage: check_win2011_imports.py <pe_file_or_dir_or_dumpbin_txt>", file=sys.stderr)
        return 2
    target = Path(args[0])
    errors = inspect_path(target)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print(f"OK: {target} satisfies Windows 2011 (NT 6.1) + Windows 11 import hygiene.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
