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
| `BUG-LIBTIFF-004` | `S1-T25` | Upstream Implementation | Low | `libtiff 4.7.2` (`tiffdither`) | Floyd-Steinberg `tiffdither` reads scanline buffers with an off-by-one row initialization skew across alternating black/white rows |
| `BUG-LIBTIFF-005` | `S1-T25` | Upstream Implementation | Low | `libtiff 4.7.2` (`pal2rgb`) | `pal2rgb -p separate` exits with status `1` on valid palette-to-separate-RGB conversion |
| `BUG-LIBTIFF-006` | `S1-T08` | Upstream Implementation | Low | `libtiff 4.7.2` (`tif_open.c`) | Rejects valid big-endian MDI (`0x4550`, `'PE'`) while accepting invalid MDI + BigTIFF (`43`) headers |
| `BUG-LIBTIFF-007` | `S1-T10` | Upstream Implementation | Low | `libtiff 4.7.2` (`tif_dirinfo.c`, `tiff.h`) | `TIFFDataWidth(TIFF_NOTYPE)=1`, typos `ILLUMINANTDATA3=53535`, and omits Exif tag `40965` |
| `BUG-LIBTIFF-008` | `S1-T11` | Upstream Implementation | Medium | `libtiff 4.7.2` (`tif_tile.c`) | `TIFFVTileSize64` / `TIFFTileSize64` omit `TileDepth` multiplier on 3D tiled images |
| `BUG-LIBTIFF-009` | `S1-T14` | Upstream Implementation | Medium | `libtiff 4.7.2` (`tif_lzw.c`, `tif_next.c`, `tif_thunder.c`, `tif_pixarlog.c`) | Fails forward `LZW` scanline seeks, writes 0-byte `NeXT`/`ThunderScan` strips, and rejects `PixarLog` tiles |
| `BUG-LIBTIFF-010` | `S1-T17` | Upstream Implementation | Medium | `libtiff 4.7.2` (`tif_fax3.c`) | `CCITT_RLEW` `Fax3DecodeRLE` drops next-row bytes on even-byte scanlines |
| `BUG-LIBTIFF-011` | `S1-T18` | Upstream Implementation | Medium | `libtiff 4.7.2` (`tif_pixarlog.c`) | `PixarLog` big-endian (`MM`) self-roundtrip byte-swap mismatch between `PixarLogEncode` and `PixarLogDecode` |
| `BUG-LIBTIFF-012` | `S1-T20` | Upstream Implementation | Low | `libtiff 4.7.2` (`tif_getimage.c`) | `putcontig8bitYCbCr44tile` chroma corruption on `width % 4 != 0` and non-inverting `Separate` `MinIsWhite` for `spp >= 2` |
| `BUG-LIBTIFF-013` | `S1-T14` | Upstream Implementation | Medium | `libtiff 4.7.2` (`tif_lerc.c`) | Big-endian (`MM`) `LERC` pre-encode / post-decode swabbing corrupts lossy and NaN-adjacent `f32`/`f64` samples |
| `BUG-LIBTIFF-014` | `S1-T12` | Upstream Implementation | Low | `libtiff 4.7.2` (`tif_read.c`, `tif_dirread.c`) | Big-endian post-decode swab skips 48-bit integers, swaps 16-bit `ComplexInt`, and swaps 32-bit `ComplexIeeeFp` as `u32` |
| `BUG-LIBTIFF-015` | `S1-T18` | Upstream Implementation | Medium | `libtiff 4.7.2` (`tif_pixarlog.c`) | Tiled `PixarLog` fails `TIFFWriteEncodedTile` (`-1`) and uses `ImageWidth` stride in `TIFFReadEncodedTile` |
| `BUG-CODEC-001` | `S1-T07` | Upstream Implementation | High | `libLerc 4.1.0` (`libLerc.so.4`) | `lerc_getBlobInfo` and `lerc_decode` perform data-dependent heap OOB over-reads (`SIGSEGV` deterministically at guard page) on truncated 67/68-byte LERC1 blobs |
| `BUG-CODEC-002` | `S1-T04` | Upstream Implementation | High | `jbigkit 2.1` (`libjbig.so.0` via `libtiff.so.6`) | `TIFFReadEncodedStrip` aborts (`SIGABRT`) on a crafted 27-byte `COMPRESSION_JBIG` strip |
| `BUG-CODEC-003` | `S1-T01` | Upstream Implementation | Low | `libdeflate 1.23` (`libdeflate.so.0`) | `libdeflate_deflate_decompress` accepts illegal fixed-Huffman codes `286`/`287`; gzip decoder skips `FHCRC` validation |
| `BUG-CODEC-004` | `S1-T07` | Upstream Implementation | High | `libLerc 4.1.0` (`libLerc.so.4`) | `lerc_decode` crashes (`SIGSEGV`) on crafted LERC2 bit-stuffed blocks with `numBits = 0` (`BitStuffer2` `0x80` / LUT `0xA0`) |
| `BUG-CODEC-005` | `S1-T07` | Upstream Implementation | High | `libLerc 4.1.0` (`libLerc.so.4`) | `lerc_decode` aborts (`SIGABRT`) in float BitPlane (`fpl`) decoder on crafted LERC2 v6 float blobs |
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
- **`libtiff-rs-experimental` Resolution**: `libtiff-core::tags::print::PrintFlags` (`crates/libtiff-core/src/tags/print.rs`) provides distinct `PrintFlags::JPEG_DC_TABLES` (`0x0200`) and `PrintFlags::JPEG_AC_TABLES` (`0x0400`) bits (with `PrintFlags::JPEG_TABLES = 0x0200`) in the idiomatic Rust API, while `include/tiff/tiffio.h` (lines 59–60) and `libtiff-cabi` (`crates/libtiff-cabi/src/abi_types.rs` lines 63–66) keep `#define TIFFPRINT_JPEGACTABLES 0x200` and `#define TIFFPRINT_JPEGDCTABLES 0x200` for 100% C source/ABI parity (so C callers passing `0x200` print DC/JPEG tables compatibly, while `0x400` prints AC tables).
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

### BUG-CODEC-005 — `libLerc 4.1.0` aborts (`SIGABRT`) in float BitPlane (`fpl`) decoder on crafted LERC2 v6 blobs
- **Discovered In Task**: `S1-T07` (2026-11-21)
- **Category & Severity**: Upstream Implementation (`High`)
- **Affected Target**: Upstream Esri `libLerc` `4.1.0`, `libLerc.so.4` (`lerc_decode`)
- **Behavior Observed vs Expected**: Passing a crafted 306-byte LERC2 v6 `8x8` `Float` blob with a malformed float BitPlane (`fpl`) payload causes upstream `libLerc.so.4` `lerc_decode` to abort the process with `SIGABRT` (signal `6`) due to an internal C++ assertion failure instead of returning a non-zero error code.
- **Minimal Reproducer / Regression Test**: `crates/lerc-rs/tests/differential_oracle.rs::verify_bug_codec_005_liblerc_fpl_sigabrt` (executes `libLerc.so.4` in a forked child process and asserts `SIGABRT`, while `lerc-rs::decode` cleanly returns `Err`)
- **`libtiff-rs-experimental` Resolution**: `lerc-rs` performs full header, bitplane-depth, and payload bounds validation in `#![forbid(unsafe_code)]` Rust before indexing or decoding `fpl` planes and never panics or aborts on malformed LERC2 v6 float blobs.
- **Upstream Filing Status**: Ready for upstream Esri/lerc bug report with minimal 306-byte LERC2 v6 float reproducer.

### BUG-LIBTIFF-004 — `tiffdither` exhibits off-by-one scanline error-diffusion skew on alternating solid rows
- **Discovered In Task**: `S1-T25` (2026-11-24)
- **Category & Severity**: Upstream Implementation (`Low`)
- **Affected Target**: Upstream LibTIFF `4.7.2`, `/usr/bin/tiffdither` (`tools/tiffdither.c`)
- **Behavior Observed vs Expected**: When dithering an `8x4` 8-bit `MinIsBlack` strip of alternating solid `0` / `255` scanlines (`0, 255, 0, 255`), upstream `tiffdither` produces row pattern `[0, 0, 255, 0]` (losing contrast on the first alternating transition between rows 0 and 1 due to off-by-one scanline/error-buffer indexing), whereas standard Floyd-Steinberg diffusion across rows `0..4` yields `[0, 255, 0, 255]`.
- **Minimal Reproducer / Regression Test**: `crates/libtiff-cli/tests/diff_oracle_p2.rs::diff_tiffdither_and_pal2rgb_highlight_upstream_quirks`
- **`libtiff-rs-experimental` Resolution**: `libtiff-cli::tiffdither` initializes `thisline` and `nextline` Floyd-Steinberg buffers consistently for every row, producing accurate bi-level output across alternating rows and gradients.
- **Upstream Filing Status**: Ready for upstream LibTIFF tools report (`tools/tiffdither.c`).

### BUG-LIBTIFF-005 — `pal2rgb -p separate` rejects valid Palette-to-Separate-RGB conversion
- **Discovered In Task**: `S1-T25` (2026-11-24)
- **Category & Severity**: Upstream Implementation (`Low`)
- **Affected Target**: Upstream LibTIFF `4.7.2`, `/usr/bin/pal2rgb` (`tools/pal2rgb.c`)
- **Behavior Observed vs Expected**: Running `/usr/bin/pal2rgb -p separate` on a valid `16x16` 8-bit `Palette` TIFF fails with non-zero exit status `1`, whereas `-p contig` succeeds cleanly and produces valid RGB pixel planes.
- **Minimal Reproducer / Regression Test**: `crates/libtiff-cli/tests/diff_oracle_p2.rs::diff_tiffdither_and_pal2rgb_highlight_upstream_quirks`
- **`libtiff-rs-experimental` Resolution**: `libtiff-cli::pal2rgb` supports both `-p contig` and `-p separate`, emitting valid multi-plane separate R/G/B strips/tiles verified by `/usr/bin/tiffinfo -D` and byte-exact pixel comparison against contig output.
- **Upstream Filing Status**: Ready for upstream LibTIFF tools report (`tools/pal2rgb.c`).

### BUG-LIBTIFF-006 — Upstream LibTIFF `4.7.2` rejects valid Big-Endian MDI (`0x4550`) and accepts invalid MDI + BigTIFF (`43`) headers
- **Discovered In Task**: `S1-T08` (2026-11-24)
- **Category & Severity**: Upstream Implementation (`Low`)
- **Affected Target**: Upstream LibTIFF `4.7.2`, `libtiff.so.6` (`tif_open.c`)
- **Behavior Observed vs Expected**: Although `<tiff.h>` defines `MDI_BIGENDIAN = 0x4550` (`'PE'`), `TIFFOpen` rejects `"PE\x00\x2a..."` with `"bad magic number 17744 (0x4550)"`, while accepting `"EP\x2b\x00\x08\x00..."` (`MDI_LITTLEENDIAN` paired with BigTIFF version `43`, reporting `TIFFIsBigTIFF == 1`) even though Microsoft Document Imaging is defined strictly for 32-bit version `42`.
- **Minimal Reproducer / Regression Test**: `crates/libtiff-core/tests/io_differential.rs::differential_open_error_and_upstream_mdi_divergence`
- **`libtiff-rs-experimental` Resolution**: `libtiff-core::header` supports both little-endian (`EP`) and big-endian (`PE`) MDI version `42` headers and rejects MDI magic paired with BigTIFF version `43`.
- **Upstream Filing Status**: Documented for upstream LibTIFF tracking.

### BUG-LIBTIFF-007 — Upstream LibTIFF `4.7.2` returns `TIFFDataWidth(TIFF_NOTYPE)=1`, typos `ILLUMINANTDATA3=53535`, and omits Exif tag `40965`
- **Discovered In Task**: `S1-T10` (2026-11-24)
- **Category & Severity**: Upstream Implementation (`Low`)
- **Affected Target**: Upstream LibTIFF `4.7.2`, `libtiff.so.6` (`tif_dirinfo.c`, `<tiff.h>`)
- **Behavior Observed vs Expected**: (1) `TIFFDataWidth(TIFF_NOTYPE = 0)` returns `1` instead of `0`; (2) `<tiff.h>` defines `TIFFTAG_ILLUMINANTDATA3 = 53535` (a typo for DNG 1.6 tag `52535` = `0xCD37`); (3) `exifFieldInfo` omits `TIFFTAG_INTEROPERABILITYIFD (40965)`, causing `TIFFFindField(tif, 40965, TIFF_ANY)` on an EXIF directory to return `NULL`.
- **Minimal Reproducer / Regression Test**: `crates/libtiff-core/tests/tags_differential.rs::diff_data_width_all_18_types` and `crates/libtiff-core/tests/tags_differential.rs::diff_complete_catalog_main_exif_gps_and_codecs`
- **`libtiff-rs-experimental` Resolution**: `libtiff-core::common::TiffDataType::byte_width` returns `0` for `NoType`; `tags::catalog` (`crates/libtiff-core/src/tags/catalog.rs`) registers DNG 1.6 tag `52535` (`IlluminantData3`) accurately, while `include/tiff/tiff.h` (lines 514–515) preserves `#define TIFFTAG_ILLUMINANTDATA3 53535` for upstream LibTIFF `4.7.2` C header macro compatibility; and `FieldRegistry` registers `40965` (`INTEROPERABILITYIFD`) in both `Main` and `Exif` domains.
- **Upstream Filing Status**: Documented for upstream LibTIFF tracking.

### BUG-LIBTIFF-008 — Upstream LibTIFF `4.7.2` `TIFFVTileSize64` / `TIFFTileSize64` omits `TileDepth` on 3D tiled images
- **Discovered In Task**: `S1-T11` (2026-11-24)
- **Category & Severity**: Upstream Implementation (`Medium`)
- **Affected Target**: Upstream LibTIFF `4.7.2`, `libtiff.so.6` (`tif_tile.c`)
- **Behavior Observed vs Expected**: On a 3D tiled image (`ImageDepth > 1`, `TileDepth = 2`), `TIFFNumberOfTiles` counts all `dx * dy * dz` tiles, yet `TIFFVTileSize64` / `TIFFTileSize64` omit multiplying by `td_tiledepth` (returning a 2D slice size instead of full 3D tile byte size), truncating Z-slices `> 0` in `TIFFWriteEncodedTile`.
- **Minimal Reproducer / Regression Test**: `crates/libtiff-core/tests/strile_differential.rs::diff_2d_3d_tiles_and_overflow_clamping`
- **`libtiff-rs-experimental` Resolution**: `libtiff-core::strile` computes full 3D tile sizes in `vtile_size64` / `tile_size64` (while exposing 2D slice helpers `vtile_slice_size64` / `tile_slice_size64` and accepting legacy 1-Z-slice payloads when reading C-written tiles).
- **Upstream Filing Status**: Documented for upstream LibTIFF tracking.

### BUG-LIBTIFF-009 — Upstream LibTIFF `4.7.2` fails forward `LZW` scanline seeks, writes 0-byte `NeXT`/`ThunderScan` strips, and rejects `PixarLog` tiles
- **Discovered In Task**: `S1-T14` (2026-11-24)
- **Category & Severity**: Upstream Implementation (`Medium`)
- **Affected Target**: Upstream LibTIFF `4.7.2`, `libtiff.so.6` (`tif_lzw.c`, `tif_next.c`, `tif_thunder.c`, `tif_pixarlog.c`)
- **Behavior Observed vs Expected**: (1) Random-access `TIFFReadScanline` seeking forward across scanlines under `LZW` intermittently returns `-1`; (2) `TIFFWriteEncodedStrip` under `NeXT`/`ThunderScan` returns `cc` while leaving `0`-byte strips; (3) `TIFFWriteEncodedTile` fails on tiled `PixarLog` due to image-width stride assumptions.
- **Minimal Reproducer / Regression Test**: `crates/libtiff-core/tests/raster_differential.rs::parity_predictors_depths_separate_fillorder_and_random_seeks` and `crates/libtiff-core/tests/raster_differential.rs::parity_ccitt_next_thunder_pixarlog_sgilog_and_stripchop_multidir`
- **`libtiff-rs-experimental` Resolution**: `libtiff-core` supports accurate random-access scanline seeks, rejects encoding with decode-only (read-only) `NeXT`/`ThunderScan` codecs cleanly, and supports tiled `PixarLog` with tile-width strides.
- **Upstream Filing Status**: Documented for upstream LibTIFF tracking.

### BUG-LIBTIFF-010 — Upstream LibTIFF `4.7.2` `CCITT_RLEW` `Fax3DecodeRLE` drops next-row bytes on even-byte scanlines
- **Discovered In Task**: `S1-T17` (2026-11-24)
- **Category & Severity**: Upstream Implementation (`Medium`)
- **Affected Target**: Upstream LibTIFF `4.7.2`, `libtiff.so.6` (`tif_fax3.c` `Fax3DecodeRLE`)
- **Behavior Observed vs Expected**: Decoding `COMPRESSION_CCITTRLEW (32771)` strips with even-byte aligned scanlines (`8x2`, `16x2`, `64x3`) misaligns on pointer parity when prefetching next-row words, silently corrupting subsequent scanlines.
- **Minimal Reproducer / Regression Test**: `crates/libtiff-core/tests/codecs_fax_hdr_differential.rs::diff_ccitt_g3_g4_rle_rlew_permutations`
- **`libtiff-rs-experimental` Resolution**: `libtiff-core::codecs::ccitt` aligns `CCITT RLEW` deterministically per logical scanline bit/byte offset on word boundaries without pointer-parity bugs.
- **Upstream Filing Status**: Documented for upstream LibTIFF tracking.

### BUG-LIBTIFF-011 — Upstream LibTIFF `4.7.2` `PixarLog` big-endian self-roundtrip byte-swap mismatch
- **Discovered In Task**: `S1-T18` (2026-11-24)
- **Category & Severity**: Upstream Implementation (`Medium`)
- **Affected Target**: Upstream LibTIFF `4.7.2`, `libtiff.so.6` (`libtiff/tif_pixarlog.c`: `PixarLogEncode`, `PixarLogDecode`)
- **Behavior Observed vs Expected**: On big-endian (`MM`) TIFFs on little-endian hosts, `PixarLogEncode` emits host-order (little-endian) 16-bit delta codes into the zlib stream before deflation, whereas `PixarLogDecode` checks `TIFF_SWAB` and byte-swaps the inflated 16-bit code buffer unconditionally, causing big-endian `libtiff` self-roundtrips to fail with pixel corruption (e.g., `[10, 20, 30, 40, ...]` decodes as `[0, 255, 37, 37, ...]`, errors up to `255`).
- **Minimal Reproducer / Regression Test**: `crates/libtiff-core/tests/codecs_fax_hdr_differential.rs::diff_pixarlog_big_endian_mm_parity_and_upstream_mismatch`
- **`libtiff-rs-experimental` Resolution**: `libtiff-core::codecs::pixarlog` (`PixarLogCodec` + `PixarLogTiffCodec`) consistently encodes and decodes 16-bit log codes inside the zlib stream in container byte order (`file_byte_order`: big-endian on `MM`, little-endian on `II`), so big-endian `MM` self-roundtrips succeed cleanly and `Rust MM -> C` files decode accurately via C `PixarLogDecode`'s `TIFF_SWAB` swabbing.
- **Upstream Filing Status**: Documented for upstream LibTIFF tracking.

### BUG-LIBTIFF-012 — Upstream LibTIFF `4.7.2` `putcontig8bitYCbCr44tile` chroma corruption on `width % 4 != 0` and non-inverting `Separate` `MinIsWhite` (`spp >= 2`)
- **Discovered In Task**: `S1-T20` (2026-11-24)
- **Category & Severity**: Upstream Implementation (`Low`)
- **Affected Target**: Upstream LibTIFF `4.7.2`, `libtiff.so.6` (`libtiff/tif_getimage.c`: `putcontig8bitYCbCr44tile`, `putRGBseparate8bittile`, `putRGBAAseparate8bittile`, `putRGBseparate16bittile`)
- **Behavior Observed vs Expected**: (1) `putcontig8bitYCbCr44tile` produces incorrect chroma at column `w - (w % 4)` when `width % 4 != 0` and a strip holds `>= 2` MCU rows (e.g., `17x9` `YCbCr 4x4`, `RowsPerStrip = 8`); (2) for `PlanarConfig = Separate` with `Photometric = 0` (`MinIsWhite`), `libtiff` `4.7.2` inverts single-plane grayscale (`spp == 1`, routed via `putgreytile` / `BWmap`), but `putRGBseparate8bittile` / `putRGBAAseparate8bittile` / `putRGBseparate16bittile` fail to invert `MinIsWhite` samples when `spp >= 2` (e.g., `MinIsWhite` + `ExtraSamples` alpha outputs raw sample `200` instead of `255 - 200 = 55`).
- **Minimal Reproducer / Regression Test**: `crates/libtiff-core/tests/rgba_tiff_integration.rs::diff_bug_libtiff_012_ycbcr44_edge_and_separate_miniswhite`
- **`libtiff-rs-experimental` Resolution**: `libtiff-core::color` upsamples edge `4x4` `YCbCr` macroblocks cleanly matching `TIFFYCbCrtoRGB`, and `libtiff-core::rgba` (`RowConverter`) consistently inverts `Photometric::MinIsWhite` across both `Contig` and `Separate` (`spp == 1` and `spp >= 2`) layouts.
- **Upstream Filing Status**: Documented for upstream LibTIFF tracking.

### BUG-LIBTIFF-013 — Upstream LibTIFF `4.7.2` `tif_lerc.c` big-endian (`MM`) swabbing corrupts lossy and NaN-adjacent `LERC` floats
- **Discovered In Task**: `S1-T14` / `S1-T19` (2026-11-24)
- **Category & Severity**: Upstream Implementation (`Medium`)
- **Affected Target**: Upstream LibTIFF `4.7.2`, `libtiff.so.6` (`libtiff/tif_lerc.c`: `TIFFInitLERC`, `LERCEncode`, `LERCDecode` under `TIFF_SWAB`)
- **Behavior Observed vs Expected**: LERC2 encodes typed sample values directly into a self-describing little-endian bitstream rather than raw container-endian TIFF words. On big-endian (`MM`) TIFFs on little-endian hosts, upstream `tif_lerc.c` leaves `TIFF_SWAB` / `tif_postdecode` active so `TIFFWriteEncodedStrip` and `TIFFReadEncodedStrip` byte-swap host-order samples before `lerc_encode` and after `lerc_decode`: (1) under lossy `LERC_MAXZERROR = 0.01`, `f32` inputs `[1.5, 1.25, 2.5, 3.75]` swap to tiny subnormals before LERC quantization and collapse to `[2.5, 2.5, 2.5, 2.5]` on readback; (2) under lossless `LERC_MAXZERROR = 0.0`, finite `f32` `0x3F80_FF7F` (`1.0077971`) swaps to quiet `NaN` (`0x7FFF_803F`), which LERC canonicalizes/masks and reads back as `0x0000_C07F` instead of `0x3F80_FF7F`.
- **Minimal Reproducer / Regression Test**: `crates/libtiff-core/tests/wave_r1_r2_regressions.rs::bug_libtiff_013_be_lerc_lossy_and_nan_adjacent_f32`
- **`libtiff-rs-experimental` Resolution**: `LercCodec` overrides `RasterCodec::handles_predictor_and_swab_internally() -> true` (`crates/libtiff-core/src/codecs/lerc.rs`) and encodes/decodes host-native typed samples directly without container byte-swapping on `MM` files, preserving exact lossless `f32`/`f64` bit patterns and accurate lossy `LERC_MAXZERROR` quantization.
- **Upstream Filing Status**: Documented for upstream LibTIFF tracking (`tif_lerc.c` `TIFF_SWAB` handling).

### BUG-LIBTIFF-014 — Upstream LibTIFF `4.7.2` `tif_read.c` / `tif_dirread.c` big-endian post-decode swab quirks on `Complex*` and 48-bit samples
- **Discovered In Task**: `S1-T12` / `S1-T14` (2026-11-24)
- **Category & Severity**: Upstream Implementation (`Low`)
- **Affected Target**: Upstream LibTIFF `4.7.2`, `libtiff.so.6` (`libtiff/tif_read.c`, `libtiff/tif_dirread.c`, `libtiff/tif_swab.c`: `_TIFFSwab16BitData`, `_TIFFSwab32BitData`, `_TIFFNoPostDecode`)
- **Behavior Observed vs Expected**: On big-endian (`MM`) TIFFs read on little-endian hosts, upstream `TIFFReadEncodedStrip` / `TIFFReadEncodedTile` dispatches `tif_postdecode` with three divergences from TIFF 6.0 Section 19 / Adobe Tech Note 3: (1) for `bps = 16, SampleFormat = SAMPLEFORMAT_COMPLEXINT (5)` (2 x `i8` real/imag pair), upstream invokes `_TIFFSwab16BitData`, swapping the real and imaginary bytes (`[0x05, 0x2A]` -> `[0x2A, 0x05]`); (2) for `bps = 32, SampleFormat = SAMPLEFORMAT_COMPLEXIEEEFP (6)` (2 x `fp16`), upstream invokes `_TIFFSwab32BitData` instead of `_TIFFSwab16BitData`, reversing the two `fp16` halves as well as byte-swapping (`[0x05, 0x2A, 0x4F, 0x74]` -> `[0x74, 0x4F, 0x2A, 0x05]`); (3) for `bps = 40 | 48 | 56` across all sample formats (`Uint`, `Int`, `ComplexInt`, `ComplexIeeeFp` 2 x `fp24`), upstream assigns `_TIFFNoPostDecode` and performs no byte-swapping.
- **Minimal Reproducer / Regression Test**: `crates/libtiff-core/tests/wave_r1_r2_regressions.rs::bug_libtiff_014_c_post_decode_swab_compat_and_standalone_swab`
- **`libtiff-rs-experimental` Resolution**: `TiffFile` uses `samples::c_post_decode_swab_elem_bytes(bps, sample_format)` (`crates/libtiff-core/src/samples.rs`) to match C `libtiff` `4.7.2` `tif_postdecode` strip/tile swabbing across all six `SampleFormat`s for `bps` in `1..=128` (including `8`-byte `_TIFFSwab64BitData` swapping across all six `SampleFormat`s at `bps = 128`, and no-op for unsupported widths), while standalone `samples::swab_sample_bytes` provides clean component-wise byte-swapping per TIFF 6.0 / Tech Note 3.
- **Upstream Filing Status**: Documented upstream `tif_read.c` / `tif_dirread.c` post-decode swab dispatch behavior.

### BUG-LIBTIFF-015 — Upstream LibTIFF `4.7.2` `tif_pixarlog.c` rejects `TIFFWriteEncodedTile` and uses `ImageWidth` stride on tiled `TIFFReadEncodedTile`
- **Discovered In Task**: `S1-T14` / `S1-T18` (2026-11-24)
- **Category & Severity**: Upstream Implementation (`Medium`)
- **Affected Target**: Upstream LibTIFF `4.7.2`, `libtiff.so.6` (`libtiff/tif_pixarlog.c`: `PixarLogSetupEncode`, `PixarLogEncode`, `PixarLogSetupDecode`, `PixarLogDecode`)
- **Behavior Observed vs Expected**: On tiled `COMPRESSION_PIXARLOG (32909)` images: (1) `TIFFWriteEncodedTile` fails and returns `-1` across standard tiled configurations (e.g., `16x16` and `20x16` with `TileWidth = 16, TileLength = 16`); (2) when tiled `PixarLog` data is written via `TIFFWriteRawTile` on an image where `ImageWidth != TileWidth` (e.g., `20x16`, `TileWidth = 16, TileLength = 16, SamplesPerPixel = 3`), `PixarLogSetupDecode` / `PixarLogDecode` derives row stride from `td_imagewidth` (`20`) rather than `td_tilewidth` (`16`), so horizontal delta accumulation in `TIFFReadEncodedTile` bleeds across tile row boundaries (e.g., row 1 decodes code `500 + 500 = 1000` -> `94` instead of resetting at the `16`-pixel tile width -> `13`).
- **Minimal Reproducer / Regression Test**: `crates/libtiff-core/tests/codecs_fax_hdr_differential.rs::diff_pixarlog_formats_and_full_lut_vs_libtiff` and `crates/libtiff-core/tests/wave_r1_r2_regressions.rs::pixarlog_tiled_stride_when_image_width_differs_from_tile_width`
- **`libtiff-rs-experimental` Resolution**: `PixarLogTiffCodec::build_options` (`crates/libtiff-core/src/codec_bridge.rs`) uses `params.effective_row_width()` (`tile_width` when tiled, `image_width` when striped) so both `write_encoded_tile` and `read_encoded_tile` encode and accumulate horizontal deltas with exact tile-width strides even when `ImageWidth != TileWidth`.
- **Upstream Filing Status**: Documented for upstream LibTIFF tracking (`tif_pixarlog.c` tile-width stride handling).

---

## Stage 2 Target Findings (libgeotiff, PROJ/SQLite & GeoTIFF Specs)

### BUG-GEOTIFF-001 — `GTIFTagName` returns `"Unknown-<tag>"` for tag `33920` and GeoKey container TIFF tags (`34735`, `34736`, `34737`)
- **Discovered In Task**: `S0-T06` (2026-11-20)
- **Category & Severity**: Upstream Implementation (`Low`)
- **Affected Target**: Upstream LibGeoTIFF `1.7.4`, `libgeotiff.so` (`GTIFTagName` / `geo_names.c`)
- **Behavior Observed vs Expected**: Calling `GTIFTagName(33920)` (`TIFFTAG_INTERGRAPH_MATRIX`), `GTIFTagName(34735)` (`TIFFTAG_GEOKEYDIRECTORY`), `GTIFTagName(34736)` (`TIFFTAG_GEODOUBLEPARAMS`), or `GTIFTagName(34737)` (`TIFFTAG_GEOASCIIPARAMS`) returns `"Unknown-33920"`, `"Unknown-34735"`, `"Unknown-34736"`, and `"Unknown-34737"`, whereas `GTIFTagName(33550)` returns `"ModelPixelScaleTag"`, `GTIFTagName(33922)` returns `"ModelTiepointTag"`, and `GTIFTagName(34264)` returns `"ModelTransformationTag"`. Upstream `_tagInfo` registers only the three transform tags (`33550`, `33922`, `34264`, aliasing `IntergraphMatrixTag` to `34264`) and omits `33920` as well as the three GeoKey directory/parameter container tags defined in `xtiffio.h`.
- **Minimal Reproducer / Regression Test**: `crates/diff-harness/tests/oracle_tests.rs::test_differential_simd_against_system_libtiff_and_libgeotiff`
- **`libtiff-rs-experimental` Resolution**: Documented in `BUGS.md`; Stage 2 `libgeotiff-core` (`S2-T07`) preserves exact upstream `GTIFTagName` / `GTIFTagCode` compatibility in the C ABI while clearly documenting this behavior.
- **Upstream Filing Status**: Ready for upstream LibGeoTIFF documentation / compatibility review.
