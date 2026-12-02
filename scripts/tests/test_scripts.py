#!/usr/bin/env python3
# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Phase 0 CI, licensing, ABI, Win2011 import, coverage, and review scripts."""

from __future__ import annotations

import json
import os
import shutil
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
            (root / "foo.exports").write_text("/* missing header */\n_TIFFOpen\n", encoding="utf-8")
            (root / "libtiff.pc.in").write_text("# SPDX-License-Identifier: Apache-2.0\n", encoding="utf-8")
            (root / "notes.txt").write_text("ignored extension\n", encoding="utf-8")
            (root / "foo.hxx").write_text("// SPDX-License-Identifier: Apache-2.0\n", encoding="utf-8")
            (root / "README.md").write_text("No header\n", encoding="utf-8")
            (root / "TIFF-NOTES.md").write_text("Exempt\n", encoding="utf-8")
            self.assertEqual(check_licenses.check_spdx_headers(root), ["README.md", "foo.exports"])

            # Exercise run_checks failing on missing SPDX
            self.assertEqual(check_licenses.main([str(root)]), 1)

            # Fix header and mock cargo metadata failures + pass
            (root / "README.md").write_text("SPDX-License-Identifier: Apache-2.0\n", encoding="utf-8")
            (root / "foo.exports").write_text(
                "# Copyright 2026 Google LLC\n# SPDX-License-Identifier: Apache-2.0\n\n_TIFFOpen\n",
                encoding="utf-8",
            )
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

            (root / "fuzz").mkdir()
            (root / "fuzz" / "Cargo.toml").write_text(
                "# SPDX-License-Identifier: Apache-2.0\n", encoding="utf-8"
            )
            fuzz_bad_meta = {
                "workspace_members": ["fuzz 0.1.0"],
                "packages": [
                    {
                        "id": "fuzz 0.1.0",
                        "name": "fuzz",
                        "license": "Apache-2.0",
                        "links": None,
                        "source": None,
                    },
                    {
                        "id": "ext 1.0",
                        "name": "ext",
                        "license": "MIT",
                        "links": None,
                        "source": "registry+https://example.invalid",
                    },
                ],
            }
            with mock.patch.object(
                subprocess, "run", return_value=subprocess.CompletedProcess([], 1, stdout="", stderr="err")
            ):
                self.assertEqual(check_licenses.run_checks(root), 1)
            with mock.patch.object(
                subprocess,
                "run",
                side_effect=[
                    subprocess.CompletedProcess([], 0, stdout=json.dumps(good_meta), stderr=""),
                    subprocess.CompletedProcess([], 1, stdout="", stderr="fuzz err"),
                ],
            ):
                self.assertEqual(check_licenses.run_checks(root), 1)
            with mock.patch.object(
                subprocess,
                "run",
                side_effect=[
                    subprocess.CompletedProcess([], 0, stdout=json.dumps(good_meta), stderr=""),
                    subprocess.CompletedProcess([], 0, stdout=json.dumps(fuzz_bad_meta), stderr=""),
                ],
            ):
                self.assertEqual(check_licenses.run_checks(root), 1)
            with mock.patch.object(
                subprocess,
                "run",
                side_effect=[
                    subprocess.CompletedProcess([], 0, stdout=json.dumps(good_meta), stderr=""),
                    subprocess.CompletedProcess([], 0, stdout=json.dumps(good_meta), stderr=""),
                ],
            ):
                self.assertEqual(check_licenses.run_checks(root), 0)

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
        self.assertEqual(check_abi_symbols.parse_nm_version_nodes(nm_out), {"LIBTIFF_4.0"})

        vmap = (
            "/* comment */\n"
            "LIBTIFF_4.0 {\n  global:\n    TIFFOpen;\n    TIFFClose;;\n  local: *;\n};\n"
            "LIBTIFF_4.3 {\n} LIBTIFF_4.0;\n"
        )
        expected = check_abi_symbols.parse_version_script(vmap)
        self.assertEqual(expected, {"TIFFOpen": "LIBTIFF_4.0", "TIFFClose": "LIBTIFF_4.0"})
        all_nodes, weak_nodes = check_abi_symbols.parse_version_nodes(vmap)
        self.assertEqual(all_nodes, {"LIBTIFF_4.0", "LIBTIFF_4.3"})
        self.assertEqual(weak_nodes, {"LIBTIFF_4.3"})

        comp_errs = check_abi_symbols.compare_exports(parsed, expected)
        self.assertEqual(len(comp_errs), 3)
        self.assertIn("TIFFClose", comp_errs[0])
        self.assertIn("Unexpected extra exported symbol `PlainSym`", comp_errs[1])
        self.assertIn("Unexpected extra exported symbol `TIFFOpenExt`", comp_errs[2])
        ver_errs = check_abi_symbols.compare_exports({"TIFFOpen": {"LIBTIFF_4.1"}}, {"TIFFOpen": "LIBTIFF_4.0"})
        self.assertIn("Version mismatch", ver_errs[0])
        unver_errs = check_abi_symbols.compare_exports({"TIFFOpen": set()}, {"TIFFOpen": "LIBTIFF_4.0"})
        self.assertIn("<unversioned>", unver_errs[0])

        good_dyn = (
            " 0x000000000000000e (SONAME) Library soname: [libtiff.so.6]\n"
            " 0x0000000000000001 (NEEDED) Shared library: [libc.so.6]\n"
            " 0x0000000000000001 (NEEDED) Shared library: [libm.so.6]\n"
            " 0x000000000000001e (FLAGS) BIND_NOW\n"
        )
        self.assertEqual(
            check_abi_symbols.check_elf_security(
                good_dyn, "GNU_RELRO\nGNU_STACK RW 0x10", expected_soname="libtiff.so.6"
            ),
            [],
        )
        self.assertEqual(len(check_abi_symbols.check_elf_security("FLAGS TEXTREL", "GNU_STACK RWE 0x10")), 4)
        self.assertEqual(len(check_abi_symbols.check_elf_security("BIND_NOW", "GNU_RELRO\nGNU_STACK RE 0x10")), 1)
        self.assertEqual(len(check_abi_symbols.check_elf_security("BIND_NOW", "GNU_RELRO\nGNU_STACK WE 0x10")), 1)
        self.assertEqual(len(check_abi_symbols.check_elf_security("BIND_NOW", "GNU_RELRO\nGNU_STACK E 0x10")), 1)
        self.assertEqual(len(check_abi_symbols.check_elf_security("BIND_NOW", "GNU_RELRO")), 1)

        missing_soname_errs = check_abi_symbols.check_elf_security(
            "BIND_NOW", "GNU_RELRO\nGNU_STACK RW 0x10", expected_soname="libtiff.so.6"
        )
        self.assertEqual(len(missing_soname_errs), 1)
        self.assertIn("missing DT_SONAME", missing_soname_errs[0])

        wrong_soname_dyn = (
            " 0x000000000000000e (SONAME) Library soname: [libwrong.so.1]\n"
            " 0x0000000000000001 (NEEDED) Shared library: [libz.so.1]\n"
            " 0x0000000000000001 (NEEDED) Shared library: [libLerc.so.4]\n"
            " 0x0000000000000001 (NEEDED) Shared library: [libjpeg.so.62]\n"
            " 0x000000000000001e (FLAGS) BIND_NOW\n"
        )
        codec_errs = check_abi_symbols.check_elf_security(
            wrong_soname_dyn, "GNU_RELRO\nGNU_STACK RW 0x10", expected_soname="libtiff.so.6"
        )
        self.assertEqual(len(codec_errs), 4)
        self.assertIn("DT_SONAME mismatch", codec_errs[0])
        self.assertIn("libz.so.1", codec_errs[1])

        ver_v = (
            "  0x001c: Rev: 1  Flags: none  Index: 2  Cnt: 1  Name: LIBTIFF_4.0\n"
            "  0x0080: Rev: 1  Flags: WEAK  Index: 5  Cnt: 2  Name: LIBTIFF_4.3\n"
        )
        parsed_defs = check_abi_symbols.parse_readelf_version_defs(ver_v)
        self.assertEqual(parsed_defs["LIBTIFF_4.0"], set())
        self.assertEqual(parsed_defs["LIBTIFF_4.3"], {"WEAK"})
        self.assertEqual(
            check_abi_symbols.check_version_nodes(
                {"LIBTIFF_4.0", "LIBTIFF_4.3"}, {"LIBTIFF_4.0", "LIBTIFF_4.3"}, {"LIBTIFF_4.3"}, parsed_defs
            ),
            [],
        )
        node_errs = check_abi_symbols.check_version_nodes(
            {"LIBTIFF_4.0"}, {"LIBTIFF_4.0", "LIBTIFF_4.3"}, {"LIBTIFF_4.3"}, {"LIBTIFF_4.3": set()}
        )
        self.assertEqual(len(node_errs), 2)
        extra_node_errs = check_abi_symbols.check_version_nodes(
            {"LIBTIFF_4.0", "LIBTIFF_4.9"}, {"LIBTIFF_4.0"}, set(), {"LIBTIFF_4.0": set()}
        )
        self.assertEqual(len(extra_node_errs), 1)
        self.assertIn("LIBTIFF_4.9", extra_node_errs[0])

        # Anonymous ELF version script (`{ global: ... local: *; };`) support
        anon_map = (
            "/* SPDX-License-Identifier: Apache-2.0 */\n"
            "# line comment\n"
            "{\n"
            "global:\n"
            "  GTIFNew;\n"
            "  _gtiff_size;;\n"
            "local:\n"
            "  *;\n"
            "};\n"
        )
        anon_expected = check_abi_symbols.parse_version_script(anon_map)
        self.assertEqual(anon_expected, {"GTIFNew": "", "_gtiff_size": ""})
        self.assertEqual(check_abi_symbols.parse_version_nodes(anon_map), (set(), set()))
        self.assertEqual(
            check_abi_symbols.parse_version_nodes("{ local: *; };"),
            (set(), set()),
        )

        anon_actual = check_abi_symbols.parse_nm_dynamic("0001 T GTIFNew\n0002 R _gtiff_size\n")
        self.assertEqual(check_abi_symbols.compare_exports(anon_actual, anon_expected), [])
        self.assertEqual(
            check_abi_symbols.compare_exports({}, {"GTIFNew": ""}),
            ["Missing exported symbol `GTIFNew` (expected unversioned)"],
        )
        self.assertEqual(
            check_abi_symbols.compare_exports({"GTIFNew": {"LIBGEOTIFF_1.7"}}, {"GTIFNew": ""}),
            ["Version mismatch for `GTIFNew`: expected `<unversioned>`, found `LIBGEOTIFF_1.7`"],
        )
        self.assertEqual(
            check_abi_symbols.compare_exports(
                {"GTIFNew": set(), "ExtraSym": set()}, {"GTIFNew": ""}
            ),
            ["Unexpected extra exported symbol `ExtraSym` (<unversioned>)"],
        )
        self.assertEqual(check_abi_symbols.check_version_nodes(set(), set(), set(), {}), [])
        anon_unexpected_node = check_abi_symbols.check_version_nodes(
            {"LIBGEOTIFF_1.7"},
            set(),
            set(),
            {"libgeotiff.so.5": {"BASE"}, "LIBGEOTIFF_1.7": set()},
        )
        self.assertEqual(len(anon_unexpected_node), 1)
        self.assertIn("LIBGEOTIFF_1.7", anon_unexpected_node[0])

        # Verify real named `libtiff.map` parses cleanly with expected `LIBTIFF_4.*` + weak `LIBTIFF_4.3`
        real_tiff_map = SCRIPTS_DIR.parent / "crates" / "libtiff-cabi" / "libtiff.map"
        if real_tiff_map.is_file():
            tiff_text = real_tiff_map.read_text(encoding="utf-8")
            tiff_syms = check_abi_symbols.parse_version_script(tiff_text)
            tiff_nodes, tiff_weak = check_abi_symbols.parse_version_nodes(tiff_text)
            self.assertEqual(tiff_syms.get("TIFFOpen"), "LIBTIFF_4.0")
            self.assertIn("LIBTIFF_4.0", tiff_nodes)
            self.assertIn("LIBTIFF_4.3", tiff_weak)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            so_p = root / "libtiff.so"
            so_p.write_bytes(b"\x7fELF")
            map_p = root / "libtiff.map"
            map_p.write_text(
                "LIBTIFF_4.0 { global: TIFFOpen; local: *; };\nLIBTIFF_4.3 { } LIBTIFF_4.0;\n",
                encoding="utf-8",
            )
            geo_so_p = root / "libgeotiff.so"
            geo_so_p.write_bytes(b"\x7fELF")
            geo_map_p = root / "libgeotiff.map"
            geo_map_p.write_text(anon_map, encoding="utf-8")
            geo_dyn = (
                " 0x000000000000000e (SONAME) Library soname: [libgeotiff.so.5]\n"
                " 0x0000000000000001 (NEEDED) Shared library: [libc.so.6]\n"
                " 0x000000000000001e (FLAGS) BIND_NOW\n"
            )
            j_out = root / "out.json"
            j_out2 = root / "out2.json"
            for bad_cli in (
                ["only_one"],
                ["a", "b", "c", "d"],
                ["a", "b", "--unknown"],
                ["a", "b", "--json-out"],
                ["a", "b", "--json-out="],
                ["a", "b", "--soname"],
                ["a", "b", "pos.json", "--json-out", "flag.json"],
            ):
                self.assertEqual(check_abi_symbols.main(bad_cli), 2)

            with mock.patch.object(
                subprocess,
                "check_output",
                side_effect=[
                    "0000 A LIBTIFF_4.0\n0000 A LIBTIFF_4.3\n0001 T TIFFOpen@@LIBTIFF_4.0\n",
                    good_dyn,
                    "GNU_RELRO\nGNU_STACK RW 0x10\n",
                    ver_v,
                ],
            ):
                self.assertEqual(
                    check_abi_symbols.main([str(so_p), str(map_p), "--json-out", str(j_out)]), 0
                )
            self.assertTrue(json.loads(j_out.read_text(encoding="utf-8"))["ok"])

            with mock.patch.object(
                subprocess,
                "check_output",
                side_effect=[
                    "0001 T GTIFNew\n0002 R _gtiff_size\n",
                    geo_dyn,
                    "GNU_RELRO\nGNU_STACK RW 0x10\n",
                    "",
                ],
            ):
                self.assertEqual(check_abi_symbols.main([str(geo_so_p), str(geo_map_p)]), 0)

            with mock.patch.object(
                subprocess,
                "check_output",
                side_effect=[
                    "0000 A LIBGEOTIFF_1.7\n0001 T GTIFNew@@LIBGEOTIFF_1.7\n0002 R _gtiff_size@@LIBGEOTIFF_1.7\n",
                    geo_dyn,
                    "GNU_RELRO\nGNU_STACK RW 0x10\n",
                    "  0x001c: Rev: 1  Flags: none  Index: 2  Cnt: 1  Name: LIBGEOTIFF_1.7\n",
                ],
            ):
                self.assertEqual(check_abi_symbols.main([str(geo_so_p), str(geo_map_p)]), 1)

            with mock.patch.object(
                subprocess,
                "check_output",
                side_effect=[
                    "0000 A LIBTIFF_4.0\n0000 A LIBTIFF_4.3\n0001 T TIFFOpen@@LIBTIFF_4.0\n",
                    good_dyn,
                    "GNU_RELRO\nGNU_STACK RW 0x10\n",
                    ver_v,
                ],
            ):
                self.assertEqual(
                    check_abi_symbols.main(
                        [str(so_p), str(map_p), f"--json-out={j_out2}", "--soname", "libtiff.so.6"]
                    ),
                    0,
                )
            self.assertTrue(json.loads(j_out2.read_text(encoding="utf-8"))["ok"])

            with mock.patch.object(
                subprocess,
                "check_output",
                side_effect=[
                    "0000 A LIBTIFF_4.0\n0000 A LIBTIFF_4.3\n0001 T TIFFOpen@@LIBTIFF_4.0\n",
                    good_dyn,
                    "GNU_RELRO\nGNU_STACK RW 0x10\n",
                    ver_v,
                ],
            ):
                self.assertEqual(check_abi_symbols.main([str(so_p), str(map_p), str(j_out)]), 0)

            with mock.patch.object(
                subprocess,
                "check_output",
                side_effect=["", "TEXTREL\n", "", ""],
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

        win8_pe = build_minimal_pe(
            b"api-ms-win-core-file-l1-2-1.dll",
            [
                b"GetCurrentThreadStackLimits",
                b"CopyFile2",
                b"GetOverlappedResultEx",
                b"InitializeSynchronizationBarrier",
            ],
            delay_dll=b"api-ms-win-core-processthreads-l1-1-2.dll",
            delay_syms=[b"GetCurrentThreadStackLimits"],
        )
        win8_errs = check_win2011_imports.check_nt61_imports(check_win2011_imports.parse_pe_imports(win8_pe))
        self.assertEqual(len(win8_errs), 7)
        self.assertTrue(any("GetCurrentThreadStackLimits" in e for e in win8_errs))
        self.assertTrue(any("api-ms-win-core-file-l1-2-1.dll" in e for e in win8_errs))
        self.assertTrue(any("api-ms-win-core-processthreads-l1-1-2.dll" in e for e in win8_errs))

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
            self.assertEqual(check_coverage.extra_cdylib_names(), ["tiff.dll", "geotiff.dll"])
        with mock.patch.object(sys, "platform", "darwin"):
            self.assertEqual(check_coverage.expected_cdylib_name(), "libc_variadic_abi.dylib")
            self.assertEqual(check_coverage.extra_cdylib_names(), ["libtiff.dylib", "libgeotiff.dylib"])
        with mock.patch.object(sys, "platform", "linux"):
            self.assertEqual(check_coverage.expected_cdylib_name(), "libc_variadic_abi.so")
            self.assertEqual(check_coverage.extra_cdylib_names(), ["libtiff.so", "libgeotiff.so"])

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
            (root / "crates" / "libtiff-cabi").mkdir(parents=True)
            (root / "crates" / "libtiff-cabi" / "Cargo.toml").write_text("", encoding="utf-8")
            (root / "scripts").mkdir()
            (root / "scripts" / "versioned_cc.sh").write_text("", encoding="utf-8")
            cdylib = cov_dir / "debug" / "libc_variadic_abi.so"
            cdylib.write_bytes(b"ELF")
            (cov_dir / "debug" / "libtiff.so").write_bytes(b"ELF")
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

                # Failing cargo build cdylib (c-variadic-abi --features c-abi-probes)
                def fake_fail_cdylib(cmd, **_kwargs):
                    if cmd[:2] == ["cargo", "build"] and "--features" in cmd:
                        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="err")
                    return fake_run_ok(cmd)

                with mock.patch.object(subprocess, "run", side_effect=fake_fail_cdylib):
                    self.assertEqual(check_coverage.run_coverage(root), 1)

                # Failing cargo build extra packages (libtiff-cabi)
                with mock.patch.object(
                    subprocess, "run", return_value=subprocess.CompletedProcess([], 1, stdout="", stderr="err")
                ):
                    self.assertEqual(check_coverage.run_coverage(root), 1)

                # Missing profraw_dir initially & empty lcov output
                shutil.rmtree(profraw_dir)
                with mock.patch.object(
                    subprocess,
                    "run",
                    side_effect=lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                    if len(cmd) >= 2 and cmd[1] == "export" and "-format=lcov" in cmd
                    else fake_run_ok(cmd),
                ):
                    self.assertEqual(check_coverage.run_coverage(root), 0)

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

    def test_check_coverage_per_crate_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            cov_dir = root / "target" / "coverage"
            deps = cov_dir / "debug" / "deps"
            deps.mkdir(parents=True)
            (cov_dir / "profraw").mkdir(parents=True)
            (cov_dir / "profraw" / "p.profraw").write_bytes(b"p")
            (root / "crates" / "cli_pkg" / "src").mkdir(parents=True)
            (root / "crates" / "libtiff-cabi" / "src").mkdir(parents=True)
            (root / "tools" / "other").mkdir(parents=True)

            cli_unit = deps / "cli_pkg-1"
            cli_stub = deps / "mytool-1"
            cli_bin = cov_dir / "debug" / "mytool"
            cabi_unit = deps / "tiff-1"
            cabi_integ = deps / "cabi_unit-1"
            cabi_so = cov_dir / "debug" / "libtiff.so"
            other_bin = deps / "other-1"
            outside_bin = root / "outside_target" / "bin-1"
            outside_bin.parent.mkdir(parents=True)
            for p in (cli_unit, cli_stub, cli_bin, cabi_unit, cabi_integ, cabi_so, other_bin, outside_bin):
                p.write_text("", encoding="utf-8")

            msgs = "\n".join(
                [
                    "bad-json",
                    json.dumps({"reason": "build-script-executed"}),
                    json.dumps({"reason": "compiler-artifact", "profile": {"test": True}}),
                    json.dumps(
                        {
                            "reason": "compiler-artifact",
                            "manifest_path": str(root / "crates" / "cli_pkg" / "Cargo.toml"),
                            "profile": {"test": False},
                            "target": {"kind": ["lib"]},
                            "executable": str(outside_bin),
                        }
                    ),
                    json.dumps(
                        {
                            "reason": "compiler-artifact",
                            "manifest_path": str(root / "crates" / "cli_pkg" / "Cargo.toml"),
                            "profile": {"test": False},
                            "target": {"kind": ["lib"]},
                            "executable": str(cli_unit),
                        }
                    ),
                    json.dumps(
                        {
                            "reason": "compiler-artifact",
                            "manifest_path": "/unrelated_abs/Cargo.toml",
                            "profile": {"test": True},
                            "target": {"kind": ["lib"]},
                            "executable": str(other_bin),
                        }
                    ),
                    json.dumps(
                        {
                            "reason": "compiler-artifact",
                            "manifest_path": str(root / "tools" / "other" / "Cargo.toml"),
                            "profile": {"test": True},
                            "target": {"kind": ["lib"]},
                            "executable": str(other_bin),
                        }
                    ),
                    json.dumps(
                        {
                            "reason": "compiler-artifact",
                            "manifest_path": str(root / "crates" / "cli_pkg" / "Cargo.toml"),
                            "profile": {"test": True},
                            "target": {"kind": ["bin"]},
                            "executable": str(cli_stub),
                        }
                    ),
                    json.dumps(
                        {
                            "reason": "compiler-artifact",
                            "manifest_path": str(root / "crates" / "cli_pkg" / "Cargo.toml"),
                            "profile": {"test": False},
                            "target": {"kind": ["bin"]},
                            "executable": str(cli_bin),
                        }
                    ),
                    json.dumps(
                        {
                            "reason": "compiler-artifact",
                            "manifest_path": str(root / "crates" / "cli_pkg" / "Cargo.toml"),
                            "profile": {"test": True},
                            "target": {"kind": ["lib"]},
                            "executable": str(cli_unit),
                        }
                    ),
                    json.dumps(
                        {
                            "reason": "compiler-artifact",
                            "manifest_path": str(root / "crates" / "libtiff-cabi" / "Cargo.toml"),
                            "profile": {"test": True},
                            "target": {"kind": ["lib", "cdylib"]},
                            "executable": str(cabi_unit),
                        }
                    ),
                    json.dumps(
                        {
                            "reason": "compiler-artifact",
                            "manifest_path": str(root / "crates" / "libtiff-cabi" / "Cargo.toml"),
                            "profile": {"test": True},
                            "target": {"kind": ["test"]},
                            "executable": str(cabi_integ),
                        }
                    ),
                    json.dumps(
                        {
                            "reason": "compiler-artifact",
                            "manifest_path": str(root / "crates" / "libtiff-cabi" / "Cargo.toml"),
                            "profile": {"test": True},
                            "target": {"kind": ["test"]},
                            "executable": str(cabi_integ),
                        }
                    ),
                ]
            )
            with mock.patch.object(sys, "platform", "linux"):
                grouped = check_coverage.discover_crate_objects(root, cov_dir, msgs)
                self.assertEqual(grouped["crates/cli_pkg"], [cli_unit, cli_bin])
                self.assertEqual(grouped["crates/libtiff-cabi"], [cabi_integ, cabi_so, cabi_unit])

                # Also exercise missing src_dir branch cleanly
                (root / "crates" / "cli_pkg" / "src").rmdir()

                def fake_run(cmd, **_kw):
                    if cmd[0].startswith(str(cov_dir)):
                        pdir = cov_dir / "profraw"
                        pdir.mkdir(parents=True, exist_ok=True)
                        (pdir / "p.profraw").write_bytes(b"p")
                        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                    if cmd[:2] == ["cargo", "metadata"]:
                        meta = {
                            "packages": [
                                {"manifest_path": str(root / "crates" / "cli_pkg" / "Cargo.toml")},
                                {"manifest_path": str(root / "crates" / "libtiff-cabi" / "Cargo.toml")},
                            ]
                        }
                        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(meta), stderr="")
                    if cmd[:2] == ["cargo", "test"]:
                        return subprocess.CompletedProcess(cmd, 0, stdout=msgs, stderr="")
                    if len(cmd) >= 2 and cmd[1] == "export" and "-summary-only" in cmd:
                        pkg = "cli_pkg" if str(cli_unit) in cmd else "libtiff-cabi"
                        exp = {
                            "data": [
                                {
                                    "files": [
                                        {
                                            "filename": str(root / "crates" / pkg / "src" / "lib.rs"),
                                            "summary": {
                                                "lines": {"count": 100, "covered": 100},
                                                "regions": {"count": 100, "covered": 100},
                                                "functions": {"count": 10, "covered": 10},
                                                "branches": {"count": 0, "covered": 0},
                                            },
                                        }
                                    ]
                                }
                            ]
                        }
                        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(exp), stderr="")
                    if len(cmd) >= 2 and cmd[1] == "export":
                        return subprocess.CompletedProcess(cmd, 0, stdout="TN:\n", stderr="")
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

                with mock.patch.object(subprocess, "run", side_effect=fake_run):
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
