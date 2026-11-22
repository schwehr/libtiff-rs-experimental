<!-- Copyright 2026 Google LLC
     SPDX-License-Identifier: Apache-2.0 -->

# Upstream Implementation & Specification Bug Log (`BUGS.md`)

This log records every defect, memory-safety issue, silent corruption, or behavior discrepancy found in upstream `libtiff` (baseline `4.7.2`), `libgeotiff` (baseline `1.7.4`), or upstream C/C++ codec libraries, as well as every error, contradiction, or ambiguity discovered in TIFF / BigTIFF / Adobe Tech Note / ITU-T / OGC GeoTIFF specifications across tasks `S0-T01` through `S2-T15`.

## Summary Index

| Bug ID | Task | Category | Severity | Target | Summary |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `BUG-LIBTIFF-001` | `S0-T01` | Upstream Implementation | Low | `libtiff 4.7.2` (`tiffio.h`) | `TIFFPRINT_JPEGACTABLES` and `TIFFPRINT_JPEGDCTABLES` collide on bitmask `0x200` |
| `BUG-LIBTIFF-002` | `S1-T04` | Upstream Implementation | Medium | `libtiff 4.7.2` (`tif_jbig.c`) | `COMPRESSION_JBIG` (`34661`) reverses raw BIE stream bits under default `FILLORDER_MSB2LSB` (`1`) |
| `BUG-LIBTIFF-003` | `S1-T05` | Upstream Implementation | Medium | `libtiff 4.7.2` (`tif_jpeg.c`) | `TIFFReadEncodedStrip` under default `JPEGCOLORMODE_RAW` overwrites vertical-subsampled (`v=2`) YCbCr strips at half MCU-row stride |
| `BUG-CODEC-001` | `S1-T07` | Upstream Implementation | High | `libLerc 4.1.0` (`libLerc.so.4`) | `lerc_getBlobInfo` and `lerc_decode` perform data-dependent heap OOB over-reads (`SIGSEGV` deterministically at guard page) on truncated 67/68-byte LERC1 blobs |
| `BUG-CODEC-002` | `S1-T04` | Upstream Implementation | High | `jbigkit 2.1` (`libjbig.so.0` via `libtiff.so.6`) | `TIFFReadEncodedStrip` aborts (`SIGABRT`) on a crafted 27-byte `COMPRESSION_JBIG` strip |
| `BUG-CODEC-003` | `S1-T01` | Upstream Implementation | Low | `libdeflate 1.23` (`libdeflate.so.0`) | `libdeflate_deflate_decompress` accepts illegal fixed-Huffman codes `286`/`287`; gzip decoder skips `FHCRC` validation |
| `BUG-CODEC-004` | `S1-T07` | Upstream Implementation | High | `libLerc 4.1.0` (`libLerc.so.4`) | `lerc_decode` crashes (`SIGSEGV`) on crafted LERC2 bit-stuffed blocks with `numBits = 0` (`BitStuffer2` `0x80` / LUT `0xA0`) |
| `BUG-GEOTIFF-001` | `S0-T06` | Upstream Implementation | Low | `libgeotiff 1.7.4` (`geo_names.c`) | `GTIFTagName` returns `Unknown-<tag>` for `33920` and `34735..34737` tags |

---

## Required Entry Template

```markdown
### BUG-<LIBTIFF|CODEC|GEOTIFF|SPEC>-NNN — <Short Title>
- **Discovered In Task**: `S*-T*` (YYYY-MM-DD)
- **Category & Severity**: Upstream Implementation / Spec Defect (`Critical` | `High` | `Medium` | `Low`)
- **Affected Target**: Exact upstream version, file/symbol, or specification document + section/page/tag
- **Behavior Observed vs Expected**: Byte-level, API-level, or mathematical discrepancy
- **Minimal Reproducer / Regression Test**: Exact workspace test path or artifact
- **`libtiff-rs-experimental` Resolution**: How Rust implementation avoids/fixes or preserves quirk compatibility
- **Upstream Filing Status**: Ready for report / known detail (no fabricated issue numbers)
```

---

## Stage 1 Target Findings (libtiff, Codecs & TIFF Specs)

### BUG-LIBTIFF-001 — `TIFFPRINT_JPEGACTABLES` and `TIFFPRINT_JPEGDCTABLES` collide on identical bitmask `0x200`
- **Discovered In Task**: `S0-T01` (2026-11-20)
- **Category & Severity**: Upstream Implementation (`Low`)
- **Affected Target**: Upstream LibTIFF `4.7.2`, `tiffio.h` lines 120–121 (`#define TIFFPRINT_JPEGACTABLES 0x200` and `#define TIFFPRINT_JPEGDCTABLES 0x200`)
- **Behavior Observed vs Expected**: Both flags share the exact bit value `0x200` instead of distinct powers of two (`0x200` vs `0x400`), making it impossible for C callers of `TIFFPrintDirectory(tif, fp, flags)` to distinguish JPEG AC table printing from JPEG DC table printing via bitflags (though upstream `JPEGPrintDir`/`OJPEGPrintDir` in `4.7.2` discard the `flags` argument).
- **Minimal Reproducer / Regression Test**: `crates/diff-harness/tests/oracle_tests.rs::verify_bug_libtiff_001_print_flags_collision_and_registry`
- **`libtiff-rs-experimental` Resolution**: `libtiff-core` will provide distinct `PrintFlags::JPEG_AC_TABLES` and `PrintFlags::JPEG_DC_TABLES` bits in the idiomatic Rust API, while `libtiff-cabi` will keep `#define TIFFPRINT_JPEGACTABLES 0x200` and `#define TIFFPRINT_JPEGDCTABLES 0x200` in `tiffio.h` for 100% C source/ABI parity (handling bit `0x200` compatibly with upstream).
- **Upstream Filing Status**: Documented in workspace headers & ready for upstream LibTIFF header clarification note (kept compatible in C ABI so existing callers do not break).

### BUG-LIBTIFF-002 — `COMPRESSION_JBIG` (`34661`) reverses raw BIE strip bits under default `FILLORDER_MSB2LSB` (`1`)
- **Discovered In Task**: `S1-T04` (2026-11-20)
- **Category & Severity**: Upstream Implementation (`Medium`)
- **Affected Target**: Upstream LibTIFF `4.7.2`, `libtiff.so.6` (`COMPRESSION_JBIG = 34661`, `tif_jbig.c`)
- **Behavior Observed vs Expected**: When writing/reading raw `COMPRESSION_JBIG` strips under default `TIFFTAG_FILLORDER = 1` (`FILLORDER_MSB2LSB`), `libtiff` calls `TIFFReverseBits` on every byte of the compressed ITU-T T.82 BIE stream (reversing bit order per byte relative to standard MSB-first T.82 BIE bytes), whereas setting `TIFFTAG_FILLORDER = 2` (`FILLORDER_LSB2MSB`) emits/consumes unreversed standard MSB-first BIE bytes. (Note: `libtiff.so.6`'s T.85 subset decoder accepts single-plane `d = 0`/`d = 1` streams without `HITOLO`/`DPON`, decodes plane 0 of `p = 2` streams, and accepts standard `ATMOVE` markers between rows/stripes including `y_at > 0`, while intentionally rejecting `HITOLO`/`DPON`, `ATMOVE` with `ty > 0`, and floating `ATMOVE` markers spliced inside raw `PSCD` bytes prior to stripe termination.)
- **Minimal Reproducer / Regression Test**: `crates/jbig1-rs/tests/tiff_oracle.rs::probe_libtiff_jbig_interoperability`
- **`libtiff-rs-experimental` Resolution**: `jbig1-rs` emits and parses standard MSB-first ITU-T T.82 BIE streams cleanly without bit-order hacks; Stage 1C (`S1-T19`) `libtiff-core`'s TIFF JBIG codec wrapper will apply the `FillOrder`-conditioned byte reversal on raw TIFF strip buffers so existing `libtiff`-written JBIG TIFF files decode identically and newly written TIFF JBIG files interoperate seamlessly with upstream `libtiff`.
- **Upstream Filing Status**: Documented historical upstream `tif_jbig.c` quirk preserved at the TIFF strip framing boundary for file format compatibility.

### BUG-LIBTIFF-003 — `TIFFReadEncodedStrip` under default `JPEGCOLORMODE_RAW` overwrites vertical-subsampled (`v = 2`) YCbCr strips at half MCU-row stride
- **Discovered In Task**: `S1-T05` (2026-11-21)
- **Category & Severity**: Upstream Implementation (`Medium`)
- **Affected Target**: Upstream LibTIFF `4.7.2`, `libtiff.so.6` (`COMPRESSION_JPEG = 7`, `PHOTOMETRIC_YCBCR = 6`, `YCbCrSubSampling` `v = 2` (`1x2`, `2x2`, `4x2`), default `JPEGCOLORMODE_RAW = 0`, `TIFFReadEncodedStrip` / `tif_jpeg.c` `JPEGDecodeRaw`)
- **Behavior Observed vs Expected**: While `TIFFVStripSize(tif, rows)` reports the full MCU-packed strip size (`M = ceil(w / h_samp) * (h_samp * v_samp + 2)` bytes per `v_samp`-row MCU row) and `TIFFWriteEncodedStrip` encodes all `ceil(rows / 2)` MCU rows accurately, `TIFFScanlineSize(tif)` reports the per-scanline average stride `M / 2`, and `TIFFReadEncodedStrip` writes each decoded `M`-byte MCU row `m` into the caller buffer at offset `m * (M / 2)` instead of `m * M` (overwriting the second half `[M/2 .. M]` of the previous MCU row) and zero-fills the trailing `(mcu_rows - 1) * (M / 2)` bytes of the destination buffer while still returning the full strip byte count (e.g., for `20x6` `2x2`, `M = 60`, `TIFFScanlineSize = 30`, MCU row `1` is written at byte `30`, MCU row `2` at byte `60..120`, and trailing bytes `120..180` are zeroed despite prefill `0xAA` and return value `180`; for `45x16` `1x2`, `M = 180`, `TIFFScanlineSize = 90`, and bytes `810..1440` remain zero). Both `libjpeg.so.62` raw decompression (`jpeg_read_raw_data`) and `jpeg-rs::decode_raw_planar` / `decode_raw_mcu` decode the raw TIFF strip cleanly with `(0, 0)` diff.
- **Minimal Reproducer / Regression Test**: `crates/jpeg-rs/tests/differential_oracle.rs::verify_bug_libtiff_003_raw_ycbcr_v2_half_stride` (verifies `jpeg-rs::decode_raw_mcu` decodes all `180` MCU bytes of the `libtiff`-written `20x6` `2x2` strip accurately while confirming `libtiff.so.6` `TIFFReadEncodedStrip` overwrites `[30..60]` with MCU row `1` and zeroes `[120..180]`)
- **`libtiff-rs-experimental` Resolution**: `jpeg-rs` decodes `decode_raw_mcu` and `decode_raw_planar` accurately matching `libjpeg.so.62` `(0, 0)`. Stage 1C (`S1-T19`) `libtiff-core` JPEG-in-TIFF strip decoding should advance raw YCbCr `v_samp > 1` MCU rows by the full MCU-row stride `M` (avoiding upstream `TIFFReadEncodedStrip` half-stride corruption) while preserving exact byte layout expectations.
- **Upstream Filing Status**: Ready for upstream LibTIFF bug report (`tif_jpeg.c` `JPEGDecodeRaw` / `JPEGVSetField` `bytesperline` raw YCbCr `v = 2` strip stride mismatch).

### BUG-CODEC-001 — `libLerc 4.1.0` `lerc_getBlobInfo` and `lerc_decode` perform heap out-of-bounds over-reads (`SIGSEGV` at guard page) on truncated LERC1 Z-tile headers
- **Discovered In Task**: `S1-T07` (2026-11-20)
- **Category & Severity**: Upstream Implementation (`High`)
- **Affected Target**: Upstream Esri `libLerc` `4.1.0`, `libLerc.so.4` (`lerc_getBlobInfo` and `lerc_decode`)
- **Behavior Observed vs Expected**: Passing crafted truncated LERC1 (`"CntZImage "`, version `11`, `2x2`, empty `Cnt` part `ntv_c=0, nth_c=0, numBytesCnt=0`, `Z` part `ntv_z=1, nth_z=1`) blobs — either **67 bytes** (`numBytesZ = 1`, payload `[0x01]`) or **68 bytes** (`numBytesZ = 2`, payload `[0x41, 0x00]`) — causes `lerc_getBlobInfo` and `lerc_decode` in `libLerc.so.4` to read past `blobSize` out of bounds and misparse trailing memory: heap behavior is data-dependent on the over-read bytes (e.g., 64 KiB of trailing `0x00` or `0x11` still triggers `SIGSEGV` via derived pointer/count math, `>= 8` B (`67`-byte blob) or `>= 4` B (`68`-byte blob) of trailing `0xAA` returns `status = 1`, while other trailing patterns return `status = 0` with unvalidated data; placing either blob immediately before an `mmap(..., PROT_NONE)` guard page deterministically raises `SIGSEGV`, signal `11`, across all 4 `(blob, call)` combinations).
- **Minimal Reproducer / Regression Test**: `crates/lerc-rs/tests/differential_oracle.rs::verify_bug_codec_001_guard_page_oob_read` (runs `libLerc.so.4` against an `mmap` guard-page buffer in an isolated child process and asserts safe `Err` in `lerc-rs`)
- **`libtiff-rs-experimental` Resolution**: `lerc-rs` enforces `#![forbid(unsafe_code)]` and checked slice bounds on every `LERC1` `Cnt`/`Z` tile header and bit-stuffer payload, returning `Err(LercError::Truncated(_))` without panics or out-of-bounds memory access.
- **Upstream Filing Status**: Ready for upstream Esri/lerc security/bug report with minimal 67-byte / 68-byte guard-page reproducers.

### BUG-CODEC-002 — `jbigkit 2.1` (`libjbig.so.0` via `libtiff.so.6`) aborts (`SIGABRT`) on a crafted 27-byte JBIG strip
- **Discovered In Task**: `S1-T04` (2026-11-20)
- **Category & Severity**: Upstream Implementation (`High`)
- **Affected Target**: Upstream `jbigkit` `2.1` (`libjbig.so.0` invoked via `libtiff.so.6` `TIFFReadEncodedStrip` on `COMPRESSION_JBIG = 34661`)
- **Behavior Observed vs Expected**: Feeding a crafted 27-byte `COMPRESSION_JBIG` raw strip (`[0, 0, 1, 0, 255, 5, 0, 0, 0, 17, 0, 0, 252, 11, 0, 0, 0, 51, 0, 0, 0, 2, 8, 0, 13, 40, 255]` after bit-order framing) into `libtiff.so.6` `TIFFReadEncodedStrip` causes `libjbig` to invoke `abort()` (`SIGABRT`, signal `6`), terminating the host process instead of returning an error code (`-1`).
- **Minimal Reproducer / Regression Test**: `crates/jbig1-rs/tests/tiff_oracle.rs::verify_bug_codec_002_libjbig_abort_27b` (invokes `libtiff.so.6` in an isolated child process to confirm `SIGABRT`, while asserting `jbig1-rs` safely returns `Err`)
- **`libtiff-rs-experimental` Resolution**: `jbig1-rs` is `#![forbid(unsafe_code)]`, validates BIH dimensions and bounded allocations upfront, never calls `abort()`, and returns structured `Result::Err` errors on malformed JBIG streams.
- **Upstream Filing Status**: Ready for upstream `jbigkit` bug report with minimal 27-byte BIE reproducer.

### BUG-CODEC-003 — `libdeflate 1.23` accepts illegal RFC 1951 fixed-Huffman codes `286`/`287` and ignores gzip `FHCRC` mismatches
- **Discovered In Task**: `S1-T01` (2026-11-20)
- **Category & Severity**: Upstream Implementation (`Low`)
- **Affected Target**: Upstream `libdeflate` `1.23` (`libdeflate.so.0`: `libdeflate_deflate_decompress_ex`, `libdeflate_gzip_decompress_ex`)
- **Behavior Observed vs Expected**: (1) Per RFC 1951 §3.2.6, fixed-Huffman literal/length codes `286` and `287` (`8`-bit codes `11000110` and `11000111`) participate in tree construction and shall not occur in valid DEFLATE data; however, `libdeflate_deflate_decompress_ex` accepts raw stream `[0x4B, 0x1C, 0x03, 0x00]` and decodes symbols `286`/`287` as match length `258`. (2) `libdeflate_gzip_decompress_ex` skips validating the RFC 1952 `FHCRC` (16-bit header CRC) when `FLG.FHCRC` (`0x02`) is set, accepting gzip streams with corrupted header CRCs.
- **Minimal Reproducer / Regression Test**: `crates/deflate-rs/tests/differential_oracle.rs::verify_bug_codec_003_libdeflate_fixed_huffman_286_287_and_fhcrc`
- **`libtiff-rs-experimental` Resolution**: `deflate-rs` enforces RFC 1951 §3.2.6 (rejecting illegal lit/len codes `286`/`287` matching `zlib`) and RFC 1952 `FHCRC` verification across both streaming and `libdeflate`-compatible APIs, with this intentional safety/spec divergence registered in `BUGS.md`.
- **Upstream Filing Status**: Documented `libdeflate` performance-shortcut divergence (non-security).

### BUG-CODEC-004 — `libLerc 4.1.0` crashes (`SIGSEGV`) decoding crafted LERC2 bit-stuffed blocks with `numBits = 0` (`BitStuffer2` `0x80` / LUT `0xA0`)
- **Discovered In Task**: `S1-T07` (2026-11-20)
- **Category & Severity**: Upstream Implementation (`High`)
- **Affected Target**: Upstream Esri `libLerc` `4.1.0`, `libLerc.so.4` (`lerc_decode`)
- **Behavior Observed vs Expected**: Passing a crafted valid-checksum LERC2 blob whose quantized `mode = 1` tile block uses tile block header byte `0x81` (`bits67 = 2` zero-offset tile, mode `1`, `offsetType` byte) followed by a `BitStuffer2` header byte with `numBits = 0` (`0x80` = `len_flag 2, numBits = 0, lut = 0`; conditionally crashing depending on `lut` / `0xA0` and subsequent LUT count bytes rather than on every `numBits = 0` block) causes `lerc_decode` in `libLerc.so.4` to dereference out-of-bounds memory and crash with `SIGSEGV` (`signal 11`) even with trailing padding bytes after the blob.
- **Minimal Reproducer / Regression Test**: `crates/lerc-rs/tests/differential_oracle.rs::verify_bug_codec_004_liblerc_numbits_zero_sigsegv` (invokes `libLerc.so.4` in an isolated child process to confirm `SIGSEGV`, while asserting `lerc-rs` emits constant blocks rather than `numBits = 0` stuffed blocks and safely rejects malformed `numBits == 0` stuffed headers)
- **`libtiff-rs-experimental` Resolution**: `lerc-rs` never emits `numBits = 0` bit-stuffed blocks (writing constant-0 / constant-offset tile headers instead, ensuring full forward compatibility with `libLerc.so.4`) and bounds-checks every `BitStuffer2` header so invalid `numBits == 0` stuffed blocks cleanly return `Err`.
- **Upstream Filing Status**: Ready for upstream Esri/lerc bug report with minimal LERC2 reproducer.

---

## Stage 2 Target Findings (libgeotiff, PROJ/SQLite & GeoTIFF Specs)

### BUG-GEOTIFF-001 — `GTIFTagName` returns `"Unknown-<tag>"` for tag `33920` and GeoKey container TIFF tags (`34735`, `34736`, `34737`)
- **Discovered In Task**: `S0-T06` (2026-11-20)
- **Category & Severity**: Upstream Implementation (`Low`)
- **Affected Target**: Upstream LibGeoTIFF `1.7.4`, `libgeotiff.so` (`GTIFTagName` / `geo_names.c`)
- **Behavior Observed vs Expected**: Calling `GTIFTagName(33920)` (`TIFFTAG_INTERGRAPH_MATRIX`), `GTIFTagName(34735)` (`TIFFTAG_GEOKEYDIRECTORY`), `GTIFTagName(34736)` (`TIFFTAG_GEODOUBLEPARAMS`), or `GTIFTagName(34737)` (`TIFFTAG_GEOASCIIPARAMS`) returns `"Unknown-33920"`, `"Unknown-34735"`, `"Unknown-34736"`, and `"Unknown-34737"`, whereas `GTIFTagName(33550)` returns `"ModelPixelScaleTag"`, `GTIFTagName(33922)` returns `"ModelTiepointTag"`, and `GTIFTagName(34264)` returns `"ModelTransformationTag"`. Upstream `_tagInfo` registers only the three transform tags (`33550`, `33922`, `34264`, aliasing `IntergraphMatrixTag` to `34264`) and omits `33920` as well as the three GeoKey directory/parameter container tags defined in `xtiffio.h`.
- **Minimal Reproducer / Regression Test**: `crates/diff-harness/tests/oracle_tests.rs::test_differential_simd_against_system_libtiff_and_libgeotiff`
- **`libtiff-rs-experimental` Resolution**: Documented in `BUGS.md`; Stage 2 `libgeotiff-core` (`S2-T07`) will preserve exact upstream `GTIFTagName` / `GTIFTagCode` compatibility in the C ABI while clearly documenting this behavior.
- **Upstream Filing Status**: Ready for upstream LibGeoTIFF documentation / compatibility review.
