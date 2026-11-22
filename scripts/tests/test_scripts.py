#!/usr/bin/env python3
# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Phase 0 CI, licensing, ABI, Win2011 import, coverage, and review scripts."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))

import check_abi_symbols
import check_coverage
import check_licenses
import check_win2011_imports
import review_gate


def build_minimal_pe(
    dll_name: bytes,
    symbols: list[bytes],
    *,
    is_64: bool = True,
    num_rva_and_sizes: int = 16,
    delay_dll: bytes | None = None,
    delay_syms: list[bytes] | None = None,
    duplicate_desc: bool = False,
    opt_size_override: int | None = None,
) -> bytes:
    """Construct a minimal valid PE32/PE32+ binary with import and optional delay-import tables."""
    sec_rva = 0x1000
    sec_raw = 0x200
    buf = bytearray(0x800)

    buf[0:2] = b"MZ"
    pe_off = 0x80
    struct.pack_into("<I", buf, 0x3C, pe_off)
    buf[pe_off : pe_off + 4] = b"PE\x00\x00"

    coff_off = pe_off + 4
    opt_size = opt_size_override if opt_size_override is not None else (240 if is_64 else 224)
    machine = 0x8664 if is_64 else 0x014C
    struct.pack_into("<HHIIIHH", buf, coff_off, machine, 1, 0, 0, 0, opt_size, 0x2022)

    opt_off = coff_off + 20
    struct.pack_into("<H", buf, opt_off, 0x20B if is_64 else 0x10B)
    dd_rel = 112 if is_64 else 96
    dd_off = opt_off + dd_rel
    struct.pack_into("<I", buf, dd_off - 4, num_rva_and_sizes)

    if num_rva_and_sizes >= 2 and (dll_name or symbols) and opt_size >= dd_rel + 16:
        struct.pack_into("<II", buf, dd_off + 8, sec_rva, 80 if duplicate_desc else 40)

    if num_rva_and_sizes >= 14 and delay_dll is not None and opt_size >= dd_rel + 14 * 8:
        struct.pack_into("<II", buf, dd_off + 13 * 8, sec_rva + 0x400, 64)

    sec_hdr = opt_off + opt_size
    buf[sec_hdr : sec_hdr + 8] = b".idata\x00\x00"
    struct.pack_into("<IIII", buf, sec_hdr + 8, 0x600, sec_rva, 0x600, sec_raw)

    oft_off = sec_raw + 0x60
    name_off = sec_raw + 0x100
    hints_off = sec_raw + 0x140

    if dll_name:
        struct.pack_into(
            "<IIIII",
            buf,
            sec_raw,
            sec_rva + 0x60,
            0,
            0,
            sec_rva + 0x100,
            sec_rva + 0x60,
        )
        if duplicate_desc:
            struct.pack_into(
                "<IIIII",
                buf,
                sec_raw + 20,
                0,  # test first_thunk fallback path when oft == 0
                0,
                0,
                sec_rva + 0x100,
                sec_rva + 0x60,
            )
        buf[name_off : name_off + len(dll_name) + 1] = dll_name + b"\x00"

    step = 8 if is_64 else 4
    ord_bit = (1 << 63) if is_64 else (1 << 31)
    fmt = "<Q" if is_64 else "<I"
    cur_hint = hints_off
    for idx, sym in enumerate(symbols):
        if sym.startswith(b"ORD:"):
            ord_num = int(sym[4:])
            struct.pack_into(fmt, buf, oft_off + idx * step, ord_bit | ord_num)
        else:
            rva_hint = sec_rva + (cur_hint - sec_raw)
            struct.pack_into(fmt, buf, oft_off + idx * step, rva_hint)
            struct.pack_into("<H", buf, cur_hint, idx)
            buf[cur_hint + 2 : cur_hint + 2 + len(sym) + 1] = sym + b"\x00"
            cur_hint += 2 + len(sym) + 2

    if delay_dll is not None:
        d_off = sec_raw + 0x400
        d_name_off = sec_raw + 0x460
        d_oft_off = sec_raw + 0x4A0
        d_hint_off = sec_raw + 0x4E0
        struct.pack_into(
            "<IIIIIIII",
            buf,
            d_off,
            1,  # RVA-based delay descriptor
            sec_rva + 0x460,
            0,
            0,
            sec_rva + 0x4A0,
            0,
            0,
            0,
        )
        buf[d_name_off : d_name_off + len(delay_dll) + 1] = delay_dll + b"\x00"
        for idx, sym in enumerate(delay_syms or []):
            rva_hint = sec_rva + (d_hint_off - sec_raw)
            struct.pack_into(fmt, buf, d_oft_off + idx * step, rva_hint)
            struct.pack_into("<H", buf, d_hint_off, idx)
            buf[d_hint_off + 2 : d_hint_off + 2 + len(sym) + 1] = sym + b"\x00"
            d_hint_off += 2 + len(sym) + 2

    return bytes(buf)


def make_valid_report(
    task_id: str,
    angle: str,
    model: str,
    sha: str,
    *,
    bugs: list[str] | None = None,
) -> dict:
    """Create a schema-valid report object for unit tests."""
    return {
        "task_id": task_id,
        "angle": angle,
        "reviewer_model": model,
        "git_sha": sha,
        "coverage_summary": {
            "lines_pct": 99.5,
            "regions_pct": 99.4,
            "functions_pct": 100.0,
            "branches_pct": None,
        },
        "bugs_logged": bugs or [],
        "verdict": "PASS",
        "findings": [],
    }


class ScriptTests(unittest.TestCase):
    def test_check_licenses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Cargo.toml").write_text("# SPDX-License-Identifier: Apache-2.0\n", encoding="utf-8")
            (root / "Makefile").write_text("# SPDX-License-Identifier: Apache-2.0\n", encoding="utf-8")
            (root / "foo.map").write_text("/* SPDX-License-Identifier: Apache-2.0 */\n", encoding="utf-8")
            (root / "libtiff.pc.in").write_text("# SPDX-License-Identifier: Apache-2.0\n", encoding="utf-8")
            (root / "notes.txt").write_text("ignored extension\n", encoding="utf-8")
            (root / "README.md").write_text("No header\n", encoding="utf-8")
            (root / "TIFF-NOTES.md").write_text("Exempt\n", encoding="utf-8")
            self.assertEqual(check_licenses.check_spdx_headers(root), ["README.md"])

            # Exercise run_checks failing on missing SPDX
            self.assertEqual(check_licenses.main([str(root)]), 1)

            # Fix header and mock cargo metadata failures + pass
            (root / "README.md").write_text("SPDX-License-Identifier: Apache-2.0\n", encoding="utf-8")
            good_meta = {
                "workspace_members": ["crate-a 0.1.0"],
                "packages": [
                    {"id": "crate-a 0.1.0", "name": "crate-a", "license": "Apache-2.0", "links": None}
                ],
            }
            bad_meta = {
                "workspace_members": ["crate-a 0.1.0"],
                "packages": [
                    {"id": "crate-a 0.1.0", "name": "libc", "license": "GPL-2.0", "links": "c"},
                    {"id": "ext 1.0", "name": "ext", "license": "MIT", "links": None},
                ],
            }
            self.assertEqual(check_licenses.check_cargo_metadata(good_meta), [])
            self.assertEqual(len(check_licenses.check_cargo_metadata(bad_meta)), 4)

            with mock.patch.object(
                subprocess, "run", return_value=subprocess.CompletedProcess([], 1, stdout="", stderr="err")
            ):
                self.assertEqual(check_licenses.run_checks(root), 1)
            with mock.patch.object(
                subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 0, stdout=json.dumps(bad_meta), stderr=""),
            ):
                self.assertEqual(check_licenses.run_checks(root), 1)
            with mock.patch.object(
                subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 0, stdout=json.dumps(good_meta), stderr=""),
            ):
                self.assertEqual(check_licenses.main([str(root)]), 0)

    def test_check_abi_symbols(self) -> None:
        nm_out = (
            "ignored\n"
            "0000000000000000 A LIBTIFF_4.0\n"
            "000010 T TIFFOpen@@LIBTIFF_4.0\n"
            "000020 T TIFFOpenExt@LIBTIFF_4.5\n"
            "000030 T PlainSym\n"
        )
        parsed = check_abi_symbols.parse_nm_dynamic(nm_out)
        self.assertEqual(parsed["TIFFOpen"], {"LIBTIFF_4.0"})
        self.assertEqual(parsed["TIFFOpenExt"], {"LIBTIFF_4.5"})
        self.assertEqual(parsed["PlainSym"], set())

        vmap = "/* comment */\nLIBTIFF_4.0 {\n  global:\n    TIFFOpen;\n    TIFFClose;;\n  local: *;\n};\n"
        expected = check_abi_symbols.parse_version_script(vmap)
        self.assertEqual(expected, {"TIFFOpen": "LIBTIFF_4.0", "TIFFClose": "LIBTIFF_4.0"})
        comp_errs = check_abi_symbols.compare_exports(parsed, expected)
        self.assertEqual(len(comp_errs), 1)
        self.assertIn("TIFFClose", comp_errs[0])
        ver_errs = check_abi_symbols.compare_exports({"TIFFOpen": {"LIBTIFF_4.1"}}, {"TIFFOpen": "LIBTIFF_4.0"})
        self.assertIn("Version mismatch", ver_errs[0])
        unver_errs = check_abi_symbols.compare_exports({"TIFFOpen": set()}, {"TIFFOpen": "LIBTIFF_4.0"})
        self.assertIn("<unversioned>", unver_errs[0])

        self.assertEqual(check_abi_symbols.check_elf_security("BIND_NOW", "GNU_RELRO\nGNU_STACK RW 0x10"), [])
        self.assertEqual(len(check_abi_symbols.check_elf_security("FLAGS TEXTREL", "GNU_STACK RWE 0x10")), 4)
        self.assertEqual(len(check_abi_symbols.check_elf_security("BIND_NOW", "GNU_RELRO\nGNU_STACK RE 0x10")), 1)
        self.assertEqual(len(check_abi_symbols.check_elf_security("BIND_NOW", "GNU_RELRO\nGNU_STACK WE 0x10")), 1)
        self.assertEqual(len(check_abi_symbols.check_elf_security("BIND_NOW", "GNU_RELRO\nGNU_STACK E 0x10")), 1)
        self.assertEqual(len(check_abi_symbols.check_elf_security("BIND_NOW", "GNU_RELRO")), 1)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            so_p = root / "lib.so"
            so_p.write_bytes(b"\x7fELF")
            map_p = root / "v.map"
            map_p.write_text("LIBTIFF_4.0 { global: TIFFOpen; local: *; };\n", encoding="utf-8")
            j_out = root / "out.json"
            self.assertEqual(check_abi_symbols.main(["only_one"]), 2)
            with mock.patch.object(
                subprocess,
                "check_output",
                side_effect=[
                    "0001 T TIFFOpen@@LIBTIFF_4.0\n",
                    "BIND_NOW\n",
                    "GNU_RELRO\nGNU_STACK RW 0x10\n",
                ],
            ):
                self.assertEqual(check_abi_symbols.main([str(so_p), str(map_p), str(j_out)]), 0)
            self.assertTrue(json.loads(j_out.read_text(encoding="utf-8"))["ok"])

            with mock.patch.object(
                subprocess,
                "check_output",
                side_effect=["", "TEXTREL\n", ""],
            ):
                self.assertEqual(check_abi_symbols.main([str(so_p), str(map_p)]), 1)

    def test_check_win2011_imports(self) -> None:
        clean_pe64 = build_minimal_pe(b"KERNEL32.dll", [b"CreateFileW", b"ORD:12"], is_64=True)
        imports64 = check_win2011_imports.parse_pe_imports(clean_pe64)
        self.assertEqual(imports64["KERNEL32.dll"], ["CreateFileW", "ORDINAL#12"])
        self.assertEqual(check_win2011_imports.check_nt61_imports(imports64), [])

        clean_pe32 = build_minimal_pe(
            b"KERNEL32.dll", [b"CreateFileW", b"ORD:7"], is_64=False, duplicate_desc=True
        )
        imports32 = check_win2011_imports.parse_pe_imports(clean_pe32)
        self.assertEqual(imports32["KERNEL32.dll"], ["CreateFileW", "ORDINAL#7", "CreateFileW", "ORDINAL#7"])

        no_dir_pe = build_minimal_pe(b"", [], is_64=True, num_rva_and_sizes=1)
        self.assertEqual(check_win2011_imports.parse_pe_imports(no_dir_pe), {})

        zero_imp_pe = build_minimal_pe(b"", [], is_64=True, num_rva_and_sizes=16)
        self.assertEqual(check_win2011_imports.parse_pe_imports(zero_imp_pe), {})

        delay_pe = build_minimal_pe(
            b"KERNEL32.dll",
            [b"ReadFile"],
            delay_dll=b"bcryptprimitives.dll",
            delay_syms=[b"ProcessPrng"],
        )
        d_errs = check_win2011_imports.check_nt61_imports(check_win2011_imports.parse_pe_imports(delay_pe))
        self.assertEqual(len(d_errs), 2)

        bad_pe = build_minimal_pe(b"api-ms-win-core-synch-l1-2-0.dll", [b"WaitOnAddress"])
        self.assertEqual(len(check_win2011_imports.check_nt61_imports(check_win2011_imports.parse_pe_imports(bad_pe))), 2)

        # Cover helper boundary paths and PE ValueErrors
        self.assertIsNone(check_win2011_imports._rva_to_offset(0x9999, [(0x1000, 0x10, 0x10, 0x200)]))
        self.assertEqual(check_win2011_imports._read_cstr(b"abc", -1), "")
        self.assertEqual(check_win2011_imports._read_cstr(b"abc", 1), "bc")
        self.assertEqual(check_win2011_imports._read_thunks(b"abc", 0x9999, [], True), [])

        with self.assertRaises(ValueError):
            check_win2011_imports.parse_pe_imports(b"XX")
        no_pe_sig = bytearray(0x100)
        no_pe_sig[0:2] = b"MZ"
        struct.pack_into("<I", no_pe_sig, 0x3C, 0x80)
        with self.assertRaises(ValueError):
            check_win2011_imports.parse_pe_imports(bytes(no_pe_sig))

        trunc_opt = bytearray(clean_pe64)
        struct.pack_into("<H", trunc_opt, 0x84 + 16, 40)
        with self.assertRaises(ValueError):
            check_win2011_imports.parse_pe_imports(bytes(trunc_opt))

        bad_magic = bytearray(clean_pe64)
        struct.pack_into("<H", bad_magic, 0x84 + 20, 0x999)
        with self.assertRaises(ValueError):
            check_win2011_imports.parse_pe_imports(bytes(bad_magic))

        missing_dd_cnt = bytearray(clean_pe64)
        struct.pack_into("<H", missing_dd_cnt, 0x84 + 16, 100)
        with self.assertRaises(ValueError):
            check_win2011_imports.parse_pe_imports(bytes(missing_dd_cnt))

        trunc_sec = bytearray(clean_pe64)
        struct.pack_into("<H", trunc_sec, 0x84 + 2, 100)
        with self.assertRaises(ValueError):
            check_win2011_imports.parse_pe_imports(bytes(trunc_sec))

        oob_imp = bytearray(clean_pe64)
        struct.pack_into("<II", oob_imp, 0x84 + 20 + 120, 0xDEAD000, 40)
        with self.assertRaises(ValueError):
            check_win2011_imports.parse_pe_imports(bytes(oob_imp))

        # Truncated descriptor and delay descriptor loops
        short_desc_pe = bytearray(clean_pe64[:0x208])
        struct.pack_into("<II", short_desc_pe, 0x84 + 20 + 120, 0x1000, 40)
        self.assertEqual(check_win2011_imports.parse_pe_imports(bytes(short_desc_pe)), {})

        bad_delay_rva = bytearray(delay_pe)
        struct.pack_into("<II", bad_delay_rva, 0x84 + 20 + 112 + 13 * 8, 0x999999, 64)
        self.assertIn("KERNEL32.dll", check_win2011_imports.parse_pe_imports(bytes(bad_delay_rva)))

        delay_trunc = bytearray(delay_pe[:0x610])
        self.assertIn("KERNEL32.dll", check_win2011_imports.parse_pe_imports(bytes(delay_trunc)))

        delay_zero = bytearray(delay_pe)
        struct.pack_into("<IIIIIIII", delay_zero, 0x200 + 0x400, 0, 0, 0, 0, 0, 0, 0, 0)
        self.assertNotIn("bcryptprimitives.dll", check_win2011_imports.parse_pe_imports(bytes(delay_zero)))

        delay_va_only = bytearray(delay_pe)
        struct.pack_into("<I", delay_va_only, 0x200 + 0x400, 0)
        self.assertNotIn("bcryptprimitives.dll", check_win2011_imports.parse_pe_imports(bytes(delay_va_only)))

        # Delay import with exact size=32 and non-zero entry (loop finishes without terminator), plus opt_size too small for dir 13
        delay_exact = bytearray(delay_pe)
        struct.pack_into("<II", delay_exact, 0x84 + 20 + 112 + 13 * 8, 0x1400, 32)
        self.assertIn("bcryptprimitives.dll", check_win2011_imports.parse_pe_imports(bytes(delay_exact)))

        delay_small_opt = build_minimal_pe(
            b"KERNEL32.dll", [b"ReadFile"], opt_size_override=128
        )
        self.assertNotIn("bcryptprimitives.dll", check_win2011_imports.parse_pe_imports(delay_small_opt))

        # Import descriptor loop exhausting MAX_DESCRIPTORS / descriptor size without zero terminator + unaligned/bad hint RVA
        imp_exact = bytearray(clean_pe64)
        struct.pack_into("<II", imp_exact, 0x84 + 20 + 120, 0x1000, 20)
        self.assertIn("KERNEL32.dll", check_win2011_imports.parse_pe_imports(bytes(imp_exact)))

        bad_hint_pe = bytearray(clean_pe64)
        struct.pack_into("<Q", bad_hint_pe, 0x200 + 0x60, 0x99999)
        self.assertEqual(check_win2011_imports.parse_pe_imports(bytes(bad_hint_pe))["KERNEL32.dll"], ["ORDINAL#12"])

        dumpbin_txt = "  KERNEL32.dll\n    0 Hint CreateFileW\n    1234 WaitOnAddress\n    1234\n    nonhex Line\n"
        d_imp = check_win2011_imports.parse_dumpbin_imports(dumpbin_txt)
        self.assertEqual(len(check_win2011_imports.check_nt61_imports(d_imp)), 1)

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # Empty directory must fail
            self.assertEqual(len(check_win2011_imports.inspect_path(tdir)), 1)

            dump_f = tdir / "imports.txt"
            dump_f.write_text(dumpbin_txt, encoding="utf-8")
            self.assertEqual(len(check_win2011_imports.inspect_path(dump_f)), 1)

            p = tdir / "ok.dll"
            p.write_bytes(clean_pe64)
            self.assertEqual(check_win2011_imports.inspect_path(tdir), [])
            self.assertEqual(check_win2011_imports.main([str(p)]), 0)
            self.assertEqual(check_win2011_imports.main([str(dump_f)]), 1)
            self.assertEqual(check_win2011_imports.main([]), 2)

    def test_check_coverage_thresholds_and_driver(self) -> None:
        good = {
            "lines": {"count": 100, "percent": 99.05},
            "regions": {"count": 200, "percent": 99.5},
            "functions": {"count": 10, "percent": 100.0},
            "branches": {"count": 100, "percent": 99.05},
        }
        self.assertEqual(check_coverage.evaluate_summary(good, "ok"), [])

        boundary = {
            "lines": {"count": 100, "percent": 99.00},
            "regions": {"count": 100, "percent": 98.99},
            "functions": {"count": 0, "percent": 0.0},
            "branches": {"count": 10, "percent": 98.99},
        }
        self.assertEqual(len(check_coverage.evaluate_summary(boundary, "bad")), 4)

        with mock.patch.dict(os.environ, {"LLVM_PROFDATA": "p-custom", "LLVM_COV": "c-custom"}):
            self.assertEqual(check_coverage.resolve_llvm_tools(), ("p-custom", "c-custom"))
        with mock.patch.object(sys, "platform", "win32"):
            self.assertEqual(check_coverage.expected_cdylib_name(), "c_variadic_abi.dll")
        with mock.patch.object(sys, "platform", "darwin"):
            self.assertEqual(check_coverage.expected_cdylib_name(), "libc_variadic_abi.dylib")
        with mock.patch.object(sys, "platform", "linux"):
            self.assertEqual(check_coverage.expected_cdylib_name(), "libc_variadic_abi.so")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cov_dir = root / "target" / "coverage"
            tb = cov_dir / "debug" / "deps" / "unit_test"
            tb.parent.mkdir(parents=True)
            tb.write_text("", encoding="utf-8")
            other_tb = root / "elsewhere" / "bin"
            other_tb.parent.mkdir()
            other_tb.write_text("", encoding="utf-8")
            raw_msgs = "\n".join(
                [
                    "not json",
                    json.dumps({"reason": "compiler-artifact", "profile": {"test": False}}),
                    json.dumps({"reason": "compiler-artifact", "profile": {"test": True}, "executable": None}),
                    json.dumps({"reason": "compiler-artifact", "profile": {"test": True}, "executable": str(other_tb)}),
                    json.dumps({"reason": "compiler-artifact", "profile": {"test": True}, "executable": str(tb)}),
                ]
            )
            self.assertEqual(check_coverage.discover_test_binaries(cov_dir, raw_msgs), [tb])

            export_json = {
                "data": [
                    {
                        "files": [
                            {
                                "filename": str(root / "crates" / "foo" / "src" / "lib.rs"),
                                "summary": {
                                    "lines": {"count": 100, "covered": 100},
                                    "regions": {"count": 100, "notcovered": 0},
                                    "functions": {"count": 5, "covered": 5},
                                    "branches": {"count": 0, "notcovered": 0},
                                },
                            },
                            {
                                "filename": str(root / "crates" / "foo" / "tests" / "t.rs"),
                                "summary": {},
                            },
                            {"filename": "/outside_repo_xyz/ignored.rs", "summary": {}},
                        ]
                    }
                ]
            }
            agg = check_coverage.aggregate_crate_metrics(export_json, root)
            self.assertEqual(agg["crates/foo"]["lines"]["percent"], 100.0)
            self.assertFalse(agg["workspace_total"]["branches_measured"])

            # Mock discover_workspace_crates failure & non-crates package
            with mock.patch.object(
                subprocess, "run", return_value=subprocess.CompletedProcess([], 1, stdout="", stderr="")
            ):
                self.assertEqual(check_coverage.discover_workspace_crates(root), set())
            meta_json = {
                "packages": [
                    {"manifest_path": str(root / "crates" / "foo" / "Cargo.toml")},
                    {"manifest_path": "/unrelated_path/Cargo.toml"},
                ]
            }
            with mock.patch.object(
                subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 0, stdout=json.dumps(meta_json), stderr=""),
            ):
                self.assertEqual(check_coverage.discover_workspace_crates(root), {"crates/foo"})

            # Prepare dirs/files to test full run_coverage happy path & error branches
            profraw_dir = cov_dir / "profraw"
            profraw_dir.mkdir(parents=True, exist_ok=True)
            (profraw_dir / "t.profraw").write_bytes(b"p")
            (root / "include" / "c_tests").mkdir(parents=True)
            (root / "include" / "c_tests" / "Makefile").write_text("all:\n", encoding="utf-8")
            (root / "include" / "c_tests" / "variadic_abi.map").write_text("", encoding="utf-8")
            (root / "scripts").mkdir()
            (root / "scripts" / "versioned_cc.sh").write_text("", encoding="utf-8")
            cdylib = cov_dir / "debug" / "libc_variadic_abi.so"
            cdylib.write_bytes(b"ELF")
            c_bin = cov_dir / "c_tests" / "variadic_abi_test"
            c_bin.parent.mkdir(parents=True)
            c_bin.write_bytes(b"ELF")

            write_profraw = True

            def fake_run_ok(cmd, **_kwargs):
                if cmd[0] == str(tb) and write_profraw:
                    profraw_dir.mkdir(parents=True, exist_ok=True)
                    (profraw_dir / "t.profraw").write_bytes(b"p")
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                if cmd[:2] == ["cargo", "test"]:
                    return subprocess.CompletedProcess(
                        cmd,
                        0,
                        stdout=json.dumps(
                            {
                                "reason": "compiler-artifact",
                                "profile": {"test": True},
                                "executable": str(tb),
                            }
                        ),
                        stderr="",
                    )
                if len(cmd) >= 2 and cmd[1] == "export" and "-summary-only" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(export_json), stderr="")
                if len(cmd) >= 2 and cmd[1] == "export":
                    return subprocess.CompletedProcess(cmd, 0, stdout="TN:\n", stderr="")
                if cmd[:2] == ["cargo", "metadata"]:
                    return subprocess.CompletedProcess(
                        cmd, 0, stdout=json.dumps({"packages": [{"manifest_path": str(root / "crates" / "foo" / "Cargo.toml")}]}), stderr=""
                    )
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with mock.patch.object(sys, "platform", "linux"):
                with mock.patch.object(subprocess, "run", side_effect=fake_run_ok):
                    self.assertEqual(check_coverage.main([str(root)]), 0)

                # Test low-coverage / missing crate failure branch
                low_export = json.loads(json.dumps(export_json))
                low_export["data"][0]["files"][0]["summary"]["lines"] = {"count": 100, "covered": 98}
                low_export["data"][0]["files"][0]["summary"]["branches"] = {"count": 100, "covered": 100}

                def fake_run_low(cmd, **_kwargs):
                    if cmd[:2] == ["cargo", "metadata"]:
                        return subprocess.CompletedProcess(
                            cmd,
                            0,
                            stdout=json.dumps(
                                {
                                    "packages": [
                                        {"manifest_path": str(root / "crates" / "foo" / "Cargo.toml")},
                                        {"manifest_path": str(root / "crates" / "missing" / "Cargo.toml")},
                                    ]
                                }
                            ),
                            stderr="",
                        )
                    if len(cmd) >= 2 and cmd[1] == "export" and "-summary-only" in cmd:
                        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(low_export), stderr="")
                    return fake_run_ok(cmd)

                with mock.patch.object(subprocess, "run", side_effect=fake_run_low):
                    self.assertEqual(check_coverage.run_coverage(root), 1)

                # Empty profraw failure
                write_profraw = False
                with mock.patch.object(subprocess, "run", side_effect=fake_run_ok):
                    self.assertEqual(check_coverage.run_coverage(root), 1)
                write_profraw = True

                # Failing C test run
                def fake_fail_c(cmd, **_kwargs):
                    if cmd[0] == "make":
                        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")
                    return fake_run_ok(cmd)

                with mock.patch.object(subprocess, "run", side_effect=fake_fail_c):
                    self.assertEqual(check_coverage.run_coverage(root), 1)

                # Missing cdylib when Makefile present
                cdylib.unlink()
                with mock.patch.object(subprocess, "run", side_effect=fake_run_ok):
                    self.assertEqual(check_coverage.run_coverage(root), 1)
                cdylib.write_bytes(b"ELF")

                # Failing instrumented test binary
                def fake_fail_tb(cmd, **_kwargs):
                    if cmd[0] == str(tb):
                        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")
                    return fake_run_ok(cmd)

                with mock.patch.object(subprocess, "run", side_effect=fake_fail_tb):
                    self.assertEqual(check_coverage.run_coverage(root), 1)

                # Empty test binaries
                def fake_empty_tb(cmd, **_kwargs):
                    if cmd[:2] == ["cargo", "test"]:
                        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                    return fake_run_ok(cmd)

                with mock.patch.object(subprocess, "run", side_effect=fake_empty_tb):
                    self.assertEqual(check_coverage.run_coverage(root), 1)

                # Failing cargo test build
                def fake_fail_cargo_test(cmd, **_kwargs):
                    if cmd[:2] == ["cargo", "test"]:
                        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="err")
                    return fake_run_ok(cmd)

                with mock.patch.object(subprocess, "run", side_effect=fake_fail_cargo_test):
                    self.assertEqual(check_coverage.run_coverage(root), 1)

                # Failing cargo build cdylib
                with mock.patch.object(
                    subprocess, "run", return_value=subprocess.CompletedProcess([], 1, stdout="", stderr="err")
                ):
                    self.assertEqual(check_coverage.run_coverage(root), 1)

                # Missing c_makefile and missing c_test_bin branch + empty export
                (root / "include" / "c_tests" / "Makefile").unlink()
                with mock.patch.object(
                    subprocess,
                    "run",
                    side_effect=lambda cmd, **_kw: subprocess.CompletedProcess(
                        cmd, 0, stdout=json.dumps({"data": []}), stderr=""
                    )
                    if len(cmd) >= 2 and cmd[1] == "export" and "-summary-only" in cmd
                    else fake_run_ok(cmd),
                ):
                    self.assertEqual(check_coverage.run_coverage(root), 1)

            # Cover non-linux branch in run_coverage and single test binary + non-crates workspace path
            meta_non_crates = {
                "packages": [
                    {"manifest_path": str(root / "tools" / "helper" / "Cargo.toml")},
                    {"manifest_path": "/unrelated_path/Cargo.toml"},
                ]
            }
            with mock.patch.object(
                subprocess,
                "run",
                side_effect=lambda cmd, **_kw: subprocess.CompletedProcess(
                    cmd, 0, stdout=json.dumps(meta_non_crates), stderr=""
                ),
            ):
                self.assertEqual(check_coverage.discover_workspace_crates(root), set())
            with mock.patch.object(sys, "platform", "darwin"):
                with mock.patch.object(subprocess, "run", side_effect=fake_run_ok):
                    self.assertEqual(check_coverage.run_coverage(root), 0)

            # Single-line-long binary list + missing c_test_bin under linux
            (root / "include" / "c_tests" / "Makefile").write_text("all:\n", encoding="utf-8")
            c_bin.unlink()
            with mock.patch.object(sys, "platform", "linux"):
                with mock.patch.object(subprocess, "run", side_effect=fake_run_ok):
                    self.assertEqual(check_coverage.run_coverage(root), 0)

    def test_review_gate(self) -> None:
        with self.assertRaises(ValueError):
            review_gate._reject_nonfinite("NaN")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Missing BUGS.md -> empty set
            self.assertEqual(review_gate.load_bug_ids(root / "BUGS.md"), set())

            (root / "BUGS.md").write_text(
                "```markdown\n### BUG-LIBTIFF-999 — template\n```\n### BUG-LIBTIFF-001 — test\n",
                encoding="utf-8",
            )
            self.assertEqual(review_gate.load_bug_ids(root / "BUGS.md"), {"BUG-LIBTIFF-001"})
            (root / "foo.profraw").write_bytes(b"ignore")

            sha = review_gate.compute_workspace_digest(root)
            self.assertEqual(len(sha), 16)

            # Test clean & dirty git status branches in compute_workspace_digest
            with mock.patch.object(
                subprocess,
                "run",
                side_effect=[
                    subprocess.CompletedProcess([], 0, stdout="abcdef1234567890\n", stderr=""),
                    subprocess.CompletedProcess([], 0, stdout=' M ".agents/x"\n M TASKS.md\n', stderr=""),
                ],
            ):
                self.assertEqual(review_gate.compute_workspace_digest(root), "abcdef1234567890")
            with mock.patch.object(
                subprocess,
                "run",
                side_effect=[
                    subprocess.CompletedProcess([], 0, stdout="abcdef1234567890\n", stderr=""),
                    subprocess.CompletedProcess([], 0, stdout=" M src/lib.rs\n", stderr=""),
                ],
            ):
                dirty_sha = review_gate.compute_workspace_digest(root)
                self.assertNotEqual(dirty_sha, "abcdef1234567890")

            tdir = root / ".agents" / "reviews" / "S0-T01"
            tdir.mkdir(parents=True)
            self.assertIsNone(review_gate.load_measured_coverage_tuples(root))
            (root / ".agents" / "coverage_latest.json").write_text(
                json.dumps(
                    {
                        "other": "ignored",
                        "partial": {"lines": {"percent": 99.5}},
                        "workspace_total": {
                            "lines": {"percent": 99.5},
                            "regions": {"percent": 99.4},
                            "functions": {"percent": 100.0},
                        },
                    }
                ),
                encoding="utf-8",
            )
            models = ["opus-5.5", "neon-4", "fable-5", "hydrogen-4", "carbon-4"]
            for angle, model in zip(review_gate.REQUIRED_ANGLES, models):
                rep = make_valid_report(
                    "S0-T01",
                    angle,
                    model,
                    sha,
                    bugs=["BUG-LIBTIFF-001"] if angle == "conformance" else [],
                )
                if angle == "spec":
                    rep["findings"] = [
                        {
                            "id": "SPEC-P3-01",
                            "severity": "P3",
                            "file": "README.md",
                            "line": 1,
                            "summary": "minor",
                            "evidence": "minor",
                            "remediation": "none",
                        }
                    ]
                (tdir / f"{angle}.json").write_text(json.dumps(rep), encoding="utf-8")

            self.assertEqual(review_gate.main(["--root", str(root), "S0-T01"]), 0)
            self.assertEqual(review_gate.main(["--root", str(root), "--digest"]), 0)
            self.assertEqual(review_gate.main(["--root", str(root)]), 2)
            with mock.patch.object(sys, "argv", ["review_gate.py"]):
                self.assertEqual(review_gate.main(), 2)

            # Updating TASKS.md must not invalidate existing task digests
            (root / "TASKS.md").write_text("- [x] S0-T01\n", encoding="utf-8")
            self.assertEqual(review_gate.main(["--root", str(root), "--historical", "S0-T01"]), 0)
            self.assertEqual(review_gate.main(["--root", str(root), "--all-tasks"]), 0)

            # Exhaustively exercise validate_report & validate_task error branches
            known = {"BUG-LIBTIFF-001"}
            scopes = [(99.5, 99.4, 100.0)]
            self.assertTrue(review_gate.validate_report(["not_obj"], "S0-T01", "spec", sha, known))
            self.assertTrue(review_gate.validate_report({"task_id": "S0-T01"}, "S0-T01", "spec", sha, known))
            extra_rep = make_valid_report("S0-T01", "spec", "carbon-4", sha)
            extra_rep["extra"] = 1
            self.assertTrue(review_gate.validate_report(extra_rep, "S0-T01", "spec", sha, known))

            bad_fields = make_valid_report("S0-T02", "coverage", "m1", "short")
            bad_fields["coverage_summary"] = "bad"
            bad_fields["bugs_logged"] = "not-list"
            bad_fields["findings"] = "not-list"
            bad_fields["verdict"] = "UNKNOWN"
            errs = review_gate.validate_report(bad_fields, "S0-T01", "spec", sha, known)
            self.assertGreaterEqual(len(errs), 8)

            bad_cov = make_valid_report("S0-T01", "spec", "carbon-4", sha)
            bad_cov["coverage_summary"] = {"lines_pct": 100.0, "regions_pct": 99.0, "functions_pct": True, "branches_pct": 99.0}
            self.assertEqual(len(review_gate.validate_report(bad_cov, "S0-T01", "spec", sha, known)), 3)

            bad_cov_keys = make_valid_report("S0-T01", "spec", "carbon-4", sha)
            bad_cov_keys["coverage_summary"] = {"lines_pct": 100.0}
            self.assertTrue(review_gate.validate_report(bad_cov_keys, "S0-T01", "spec", sha, known))

            cov_mismatch = make_valid_report("S0-T01", "spec", "carbon-4", sha)
            cov_mismatch["coverage_summary"]["lines_pct"] = 99.1
            self.assertTrue(
                review_gate.validate_report(cov_mismatch, "S0-T01", "spec", sha, known, scopes)
            )

            bad_bugs_and_findings = make_valid_report("S0-T01", "spec", "carbon-4", sha, bugs=["BAD", "BUG-SPEC-999"])
            bad_bugs_and_findings["verdict"] = "FAIL"
            bad_bugs_and_findings["findings"] = [
                {"id": "bad"},
                {
                    "id": "x",
                    "severity": "CRITICAL",
                    "file": "",
                    "line": -1,
                    "summary": "",
                    "evidence": "e",
                    "remediation": "r",
                },
                {
                    "id": "ABC-001",
                    "severity": "P2",
                    "file": "a.rs",
                    "line": 1,
                    "summary": "s",
                    "evidence": "e",
                    "remediation": "r",
                },
            ]
            self.assertGreaterEqual(
                len(review_gate.validate_report(bad_bugs_and_findings, "S0-T01", "spec", sha, known)),
                7,
            )

            # validate_task errors: bad task id, missing file, NaN JSON, empty sha/model, duplicate model, mismatch sha in historical
            self.assertTrue(review_gate.validate_task(root, "BAD-ID", sha, known))
            bad = json.loads((tdir / "spec.json").read_text(encoding="utf-8"))
            bad["reviewer_model"] = models[0]
            bad["git_sha"] = "different0000"
            (tdir / "spec.json").write_text(json.dumps(bad), encoding="utf-8")
            empty_cov = make_valid_report("S0-T01", "coverage", "   ", "   ")
            (tdir / "coverage.json").write_text(json.dumps(empty_cov), encoding="utf-8")
            (tdir / "performance.json").unlink()
            (tdir / "safety.json").write_text("{NaN", encoding="utf-8")
            self.assertEqual(review_gate.run_gate(root, ["S0-T01"], historical=True), 1)
            self.assertEqual(review_gate.run_gate(root, ["S0-T01"], historical=False), 1)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
