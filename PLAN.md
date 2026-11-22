<!-- Copyright 2026 Google LLC
     SPDX-License-Identifier: Apache-2.0 -->

# Technical Architecture & Execution Plan: `libtiff-rs-experimental`

- **Project Name**: `libtiff-rs-experimental`
- **License**: Apache License, Version 2.0 (`Apache-2.0`) across the entire tree
- **Rust Toolchain**: Stable Rust 2024 Edition (`rustc >= 1.95.0`; zero nightly requirement on Tier-1 targets)
- **Related Documents**: [PRD.md](file:///usr/local/google/home/schwehr/libtiff-rs/PRD.md), [TASKS.md](file:///usr/local/google/home/schwehr/libtiff-rs/TASKS.md), [TIFF-NOTES.md](file:///usr/local/google/home/schwehr/libtiff-rs/TIFF-NOTES.md)

---

## 1. Cargo Workspace Architecture & Dependency DAG

Every crate in the repository sits under a single Cargo workspace (`libtiff-rs-experimental`), enforces `license = "Apache-2.0"`, and forbids C/C++ `-sys` crates via `deny.toml`.

```mermaid
flowchart TD
    subgraph Stage0["Foundation & ABI Utilities"]
        c_var["crates/c-variadic-abi (global_asm varargs + printf)"]
        simd["crates/tiff-simd (x86_64 AVX2 + aarch64 NEON)"]
    end

    subgraph Codecs["Stage 1 Pure-Rust Codec Crates (forbid unsafe_code)"]
        deflate["crates/deflate-rs (zlib + libdeflate)"]
        zstd["crates/zstd-rs (RFC 8878 Zstd)"]
        lzma2["crates/lzma2-rs (XZ + LZMA2)"]
        jbig1["crates/jbig1-rs (Clean-room ITU-T T.82)"]
        jpeg["crates/jpeg-rs (8/12-bit + Lossless + OJPEG)"]
        webp["crates/webp-rs (VP8 + VP8L + SharpYUV)"]
        lerc["crates/lerc-rs (LERC v1 + v2.0-v4.0)"]
    end

    subgraph Stage1["Stage 1: LibTIFF 4.7.2 Drop-In Replacement"]
        tiff_core["crates/libtiff-core (Pure-Rust TIFF/BigTIFF Engine)"]
        tiff_cabi["crates/libtiff-cabi (cdylib/staticlib: libtiff.so.6)"]
        tiff_cli["crates/libtiff-cli (19 CLI Tools)"]
    end

    subgraph GeoDeps["Stage 2 Pure-Rust Geospatial Dependencies (forbid unsafe_code)"]
        sqlite["crates/sqlite3-readonly-rs (SQLite v3 B-tree Reader)"]
        proj["crates/proj-lite-rs (EPSG + Cartographic Projections)"]
    end

    subgraph Stage2["Stage 2: LibGeoTIFF 1.7.4 Drop-In Replacement"]
        geo_core["crates/libgeotiff-core (GeoKeys + XTIFF + SimpleTags)"]
        geo_cabi["crates/libgeotiff-cabi (cdylib/staticlib: libgeotiff.so.5)"]
        geo_cli["crates/libgeotiff-cli (listgeo, applygeo, geotifcp)"]
    end

    subgraph QA["Verification & Differential Testing"]
        diff["crates/diff-harness (dlopen C oracle)"]
        fuzz["fuzz/ (libFuzzer targets)"]
    end

    lerc --> deflate
    lerc --> zstd
    tiff_core --> simd
    tiff_core --> deflate
    tiff_core --> zstd
    tiff_core --> lzma2
    tiff_core --> jbig1
    tiff_core --> jpeg
    tiff_core --> webp
    tiff_core --> lerc

    tiff_cabi --> tiff_core
    tiff_cabi --> c_var
    tiff_cli --> tiff_core

    proj --> sqlite
    geo_core --> tiff_core
    geo_core --> proj
    geo_cabi --> geo_core
    geo_cabi --> tiff_cabi
    geo_cabi --> c_var
    geo_cli --> geo_core
    geo_cli --> tiff_core

    diff --> tiff_cabi
    diff --> geo_cabi
    fuzz --> tiff_core
    fuzz --> geo_core
```

### 1.1 Repository Layout

```text
libtiff-rs/
├── Cargo.toml                         # Workspace root, shared Apache-2.0 metadata & lints
├── LICENSE                            # Apache License 2.0 full text
├── NOTICE                             # Attribution & clean-room provenance notice
├── deny.toml                          # cargo-deny: Apache-2.0/MIT only, zero C *-sys crates
├── rustfmt.toml
├── PRD.md / PLAN.md / TASKS.md / TIFF-NOTES.md / BUGS.md
├── include/
│   ├── tiff/                          # Drop-in headers: tiff.h, tiffio.h, tiffconf.h, tiffvers.h
│   ├── geotiff/                       # Drop-in headers: geotiff.h, geotiffio.h, xtiffio.h,
│   │                                  # geo_normalize.h, geo_simpletags.h, geo_tiffp.h,
│   │                                  # geo_keyp.h, geokeys.h, geovalues.h, geonames.h,
│   │                                  # cpl_serv.h, geo_config.h, *.inc
│   └── c_tests/                       # Standalone C11/C++20 ABI & header compilation tests
├── crates/
│   ├── c-variadic-abi/                # Stable global_asm! varargs trampolines + printf formatter
│   ├── tiff-simd/                     # Portable SIMD + AVX2/NEON runtime-detected kernels
│   ├── deflate-rs/                    # Pure-Rust zlib + libdeflate replacement
│   ├── jpeg-rs/                       # Pure-Rust 8/12-bit + lossless + JPEGTables + OJPEG codec
│   ├── jbig1-rs/                      # Strict clean-room pure-Rust ITU-T T.82 (JBIG1) codec
│   ├── lerc-rs/                       # Pure-Rust Esri LERC v1 & v2.0-v4.0 codec
│   ├── lzma2-rs/                      # Pure-Rust XZ / LZMA2 codec
│   ├── zstd-rs/                       # Pure-Rust RFC 8878 Zstandard codec
│   ├── webp-rs/                       # Pure-Rust WebP (VP8 + VP8L + SharpYUV + ALPH) codec
│   ├── libtiff-core/                  # Safe Rust TIFF/BigTIFF/MDI engine & all 21 codecs
│   ├── libtiff-cabi/                  # C ABI shared/static library + linker scripts + pkg-config
│   ├── libtiff-cli/                   # 19 Stage 1 CLI binaries
│   ├── sqlite3-readonly-rs/           # Pure-Rust read-only SQLite v3 B-tree database engine
│   ├── proj-lite-rs/                  # Pure-Rust EPSG registry + cartographic projection engine
│   ├── libgeotiff-core/               # Safe Rust GeoTIFF 1.0/1.1, XTIFF & normalization engine
│   ├── libgeotiff-cabi/               # C ABI shared/static library + linker scripts + pkg-config
│   ├── libgeotiff-cli/                # listgeo, applygeo, geotifcp
│   └── diff-harness/                  # dlopen differential testing vs system libtiff/libgeotiff
├── fuzz/                              # cargo-fuzz targets for containers, IFDs, all codecs, GeoKeys
├── scripts/
│   ├── check_coverage.py              # Enforces >99.0% line, region & branch coverage across workspace
│   ├── check_win2011_imports.py       # Verifies NT 6.1 (Windows 2011) kernel32 import hygiene
│   ├── check_abi_symbols.py           # Compares nm/readelf/dumpbin exports against baseline maps
│   └── review_gate.py                 # Multi-LLM 5-angle automated task review orchestrator
└── .agents/
    └── reviews/                       # JSON audit reports from the 5 distinct-model review agents
```

### 1.2 `unsafe` Containment Policy

Workspace `[workspace.lints.rust]` configures `unsafe_code = "warn"` by default, while every pure-Rust computational crate (`deflate-rs`, `jpeg-rs`, `jbig1-rs`, `lerc-rs`, `lzma2-rs`, `zstd-rs`, `webp-rs`, `libtiff-core`, `libtiff-cli`, `sqlite3-readonly-rs`, `proj-lite-rs`, `libgeotiff-core`, `libgeotiff-cli`) declares `#![forbid(unsafe_code)]` at crate root.

Only four boundary crates may contain `unsafe`, each with dedicated Miri/ASan/UBSan test suites:
1. `crates/c-variadic-abi`: ABI register-save `global_asm!` trampolines and `va_list` cursor decoding.
2. `crates/tiff-simd`: CPUID-guarded `x86_64` AVX2/SSE4.1 and `aarch64` NEON vector kernels (predictor byte-unshuffling, endian swabbing, YCbCr->RGB, bit-reversal), paired with bit-exact scalar fallbacks.
3. `crates/libtiff-cabi`: `extern "C"` FFI marshaling + `std::panic::catch_unwind` boundaries.
4. `crates/libgeotiff-cabi`: `extern "C"` FFI marshaling + `std::panic::catch_unwind` boundaries.

---

## 2. Stage 1 Technical Design: `libtiff` 4.7.2 & Pure-Rust Codecs

### 2.1 Resolving the Stable-Rust C Variadic Function Problem (`crates/c-variadic-abi`)

Verified against host toolchain `rustc 1.95.0`: `#![feature(c_variadic)]` (`VaList`, `extern "C" fn(..., ...)`) remains **unstable on stable Rust**, whereas:
- Calling a variadic `extern "C" fn` pointer (`TIFFErrorHandler`, `TIFFVSetField`) is **100% stable**, and
- `core::arch::global_asm!` is **100% stable**.

Therefore, we avoid C compiler shims completely (keeping zero `.c` files in the library build) by implementing `c-variadic-abi` using pure-Rust `global_asm!` entry trampolines that spill argument registers into a platform-canonical `va_list` buffer on the stack and tail-call/call our safe Rust `TIFFVSetField` / `TIFFVGetField` / `TIFFVGetFieldDefaulted` / `vformat_printf` dispatchers:

| Target ABI | Register Spill Layout | `va_list` Struct Emulated |
| :--- | :--- | :--- |
| **x86_64 SysV** (Debian, Fedora, Alpine, macOS x86_64) | Save `rsi, rdx, rcx, r8, r9` (48B reg_save_area) + `xmm0..xmm7` when `%al != 0`; construct `VaListTag { gp_offset, fp_offset, overflow_arg_area, reg_save_area }` | Exact SysV `va_list[1]` struct (`24` bytes) |
| **x86_64 Win64** (Windows 11, Windows 2011 NT 6.1, MinGW) | Store `rcx, rdx, r8, r9` into caller 32-byte home shadow space; `va_list = &arg1` (`*mut u8`) | Flat 8-byte aligned stack cursor |
| **aarch64 AAPCS64** (Linux GNU/Musl ARM64) | Save `x0..x7` + `q0..q7`; construct `__va_list { __stack, __gr_top, __vr_top, __gr_offs, __vr_offs }` | Exact AAPCS64 `__va_list` (`32` bytes) |
| **aarch64 Apple Darwin** (macOS Apple Silicon) | Callee passes all variadic args strictly on stack (`sp` 8-byte slots); forward `sp` pointer directly | Flat stack cursor (`*mut u8`, promoted slots) |
| **aarch64 Win64** (Windows 11 ARM64) | Store `x0..x7` into contiguous home/register save slot; advance pointer in 8-byte units | Flat stack cursor |

**Critical Varargs Promotion Rules Enforced in `TIFFVSetField` / `TIFFVGetField` / `GTIFKeySet`**:
- In C variadic `TIFFSetField`: `uint8_t`, `uint16_t`, `int8_t`, `int16_t` promote to `c_int` (`uint16_vap`), `float` promotes to `c_double` (`f64`), and pointer/count pairs respect `TIFFFieldPassCount` and `TIFFFieldSetGetCountSize` (`0`, `2` (`uint16_t`), or `4` (`uint32_t`)).
- In `TIFFGetField`: arguments are ALWAYS typed pointers (`*mut u16`, `*mut u32`, `*mut f32`, `*mut f64`, `*mut *const c_char`, `*mut *mut c_void`, etc.), matching upstream `tif_dir.c` semantics so existing C callers passing `&u16_var` or `&float_var` never suffer type confusion.
- `TIFFError*` / `TIFFWarning*` implement a clean pure-Rust C99 `vsnprintf` formatter (`%d`, `%u`, `%ld`, `%lld`, `%zu`, `%tx`, `%x`, `%X`, `%o`, `%f`, `%g`, `%e`, `%s`, `%p`, `%%`, width/precision flags) so error handler hooks receive exact formatted buffers on all OS targets without calling non-portable C `vsnprintf` wrappers.

### 2.2 Core Engine (`crates/libtiff-core`)

1. **Stream Abstraction (`TiffIo`)**:
   - `ReadSeekWrite` trait with `read_at(&self, offset: u64, buf: &mut [u8])`, `write_all(&mut self, offset: u64, buf: &[u8])`, `size(&self)`, `flush()`, plus optional zero-copy `mapped_slice(offset, len) -> Option<&[u8]>` for `mmap`-backed files.
   - Fault-injection test adapter (`FaultyIo`) simulates partial reads, EOF, `EINTR`, `ENOSPC`, and read-only failures to cover 100% of error paths.
2. **Header & Endianness Engine**:
   - Unified `HeaderKind { Classic32, BigTiff64, Mdi }` and `ByteOrder { Little, Big }`.
   - Checked `u64`/`usize` arithmetic helpers mirroring `_TIFFMultiply64` / `_TIFFAddSSize` / `_TIFFComputeRowSize64` with explicit overflow errors.
3. **IFD Directory & Tag Store**:
   - `FieldRegistry` initialized with all baseline, extension, EXIF, GPS, TIFF/EP, TIFF/FX, Adobe PageMaker/Photoshop, DNG 1.0–1.7, GDAL, and GeoTIFF fields, plus per-`TiffFile` merged custom fields (`TIFFMergeFieldInfo`) and anonymous tag auto-registration (`TIFFFieldIsAnonymous`).
   - `IfdDirectory` stores decoded `TagValue` enums in deterministic tag order, tracks dirty state for `TIFFCheckpointDirectory` / `TIFFRewriteDirectory`, and maintains a `HashSet<u64>` visited-offset guard against cyclic IFD/SubIFD pointers.
   - `DeferredStrileWriter`: separates directory metadata flush from strip/tile payload writes so Cloud Optimized GeoTIFFs (COGs) can cluster all IFDs + ghost headers before image strile offsets (`TIFFDeferStrileArrayWriting` / `TIFFForceStrileArrayWriting`).
4. **Raster Pipeline & Predictors**:
   - Bit-packing/unpacking engine supporting `BitsPerSample` 1..64, `FillOrder::Msb2Lsb` & `Lsb2Msb`, arbitrary `SampleFormat` (`Uint`, `Int`, `IeeeFp` including IEEE `f16` & 24-bit `fp24` + `f32`/`f64`, `ComplexInt`, `ComplexIeeeFp`), and planar interleaved/separate layouts.
   - `Predictor::Horizontal` (8/16/32/64-bit modular integer delta across samples per pixel) and `Predictor::FloatingPoint` (Adobe Tech Note 3 byte-plane transposition + horizontal byte delta, accelerated in `tiff-simd`).
5. **Resource Guardrails (`OpenOptions`)**:
   - Enforces `max_single_mem_alloc`, `max_cumulated_mem_alloc` (checked budget tracker across directory arrays, codec scratch, and RGBA rasters), and `max_compression_ratio` (anti-compression-bomb guard).

### 2.3 Pure-Rust In-Tree Codec Crate Designs

1. **`crates/deflate-rs`** (Replaces `zlib` + `libdeflate`):
   - Streaming stateful `DeflateEncoder`/`DeflateDecoder` supporting RFC 1950 (zlib), RFC 1951 (raw deflate), and RFC 1952 (gzip/CRC32/Adler32), matching zlib levels 0–9 and strategies (`Default`, `Filtered`, `HuffmanOnly`, `Rle`, `Fixed`).
   - Whole-buffer fast block engine matching `libdeflate` levels 1–12 with 64-bit bitbuffer unrolling, multi-table Huffman decode LUTs (11-bit primary + secondary subtables), and optimal dynamic block splitting (`TIFFTAG_DEFLATE_SUBCODEC`).
2. **`crates/jpeg-rs`** (Replaces `libjpeg-turbo` 8-bit & 12-bit):
   - Parameterized sample precision `8` and `12` bits for Baseline (`SOF0`), Extended Sequential (`SOF1`), Progressive (`SOF2`), and 2..16-bit Lossless (`SOF3`, predictors 1–7); integer Loeffler/AAN scaled DCT/IDCT with `tiff-simd` acceleration; 12-bit 16-bit-category Huffman codecs; subsampled `YCbCr` (`4:4:4`, `4:2:2`, `4:2:0`, `4:1:1`) raw MCU row I/O; CMYK/YCCK color transforms; abbreviated stream support (`TIFFTAG_JPEGTABLES` tables-only vs data-only scans).
   - `OjpegReconstructor` inside `libtiff-core` parses legacy `OJPEG` tag 512–521 tables/offsets, strips/synthesizes missing JFIF `SOI`/`DQT`/`DHT`/`SOF0`/`SOS`/`EOI` markers, handles `JPEGIFOFFSET` + `StripOffsets` overlap, and feeds `jpeg-rs` cleanly without memory corruption.
3. **`crates/jbig1-rs`** (Replaces `jbigkit` — **Strict Clean-Room ITU-T T.82**):
   - Implemented **100% from ITU-T Recommendation T.82 (03/1993) / ISO/IEC 11544**, zero contact with GPL `jbigkit` source.
   - BIE (`BIH` 20-byte header + `BID` / `SDE` marker parser/writer: `STUFF`, `ABORT`, `NEWLEN`, `ATMOVE`, `COMMENT`, `ESC`), adaptive 10-pixel (`CX` 1024-state) & 11/12-pixel 3-line/2-line template context builders, exact ITU-T T.82 Table 24 **QM-coder** (`LPS`/`MPS` `LSZ`/`NLPS`/`NMPS`/`SWITCH` probability estimation state machine + byte stuffing `0xFF 0x00`), Typical Prediction (`TPBON`), Deterministic Prediction (`DPON`), multi-layer differential resolution scaling, and TIFF T.85 single-stripe mode (`TIFFTAG_JBIGOPTIONS`).
4. **`crates/lerc-rs`** (Replaces `libLerc`):
   - Parses and emits LERC1 (`CntZImage`) and LERC2 (`Lerc2` versions 2, 3, 4, 5, 6), supporting `i8, u8, i16, u16, i32, u32, f32, f64`, multi-band (`nDepth`), multi-dim (`nDim`), bit-stuffed integer quantization (`BitStuffer2`), Huffman-coded residuals, constant/all-invalid/all-valid block fast paths, and chaining post-compression (`DEFLATE` via `deflate-rs`, `ZSTD` via `zstd-rs`) controlled by `TIFFTAG_LERC_PARAMETERS`.
5. **`crates/lzma2-rs`** (Replaces `liblzma`):
   - Full XZ container (`0xFD '7' 'z' 'X' 'Z' 0x00`, stream flags, block headers, index, stream footer) with CRC32/CRC64 + LZMA2 chunk parser/writer (`RESET_DIC`, `RESET_STATE`, `NEW_PROP`, uncompressed/LZMA1 chunks) + literal/match/rep range coder and presets `0..=9` (`TIFFTAG_LZMAPRESET`).
6. **`crates/zstd-rs`** (Replaces `libzstd`):
   - Full RFC 8878 Zstandard frame + streaming compressor/decompressor: frame header, window descriptor, raw/RLE/compressed blocks, Huffman-coded & FSE-coded literal/sequence tables, predefined & custom FSE distribution tables, 3-offset repcode cache, XXH64 content checksum, levels `-5..=22` (`TIFFTAG_ZSTD_LEVEL`).
7. **`crates/webp-rs`** (Replaces `libwebp` + `libsharpyuv`):
   - RIFF `WEBP` container (`VP8 `, `VP8L`, `VP8X`, `ALPH`, `ICCP`, `EXIF`, `XMP ` chunks).
   - Lossy `VP8` encoder/decoder: 16x16/4x4 intra prediction (`DC`, `V`, `H`, `TM`, 10 4x4 modes), 4x4 DCT/WHT + quantization + boolean range coder (`VP8BitReader`/`VP8BitWriter`) + normal/simple loop filter + iterative perceptual `SharpYUV` RGB-to-YCbCr 4:2:0 converter.
   - Lossless `VP8L` encoder/decoder: spatial transform, cross-color transform, subtract-green transform, color indexing (palette), LZ77 backward-ref + distance mapping, color cache, canonical prefix codes, `ALPH` lossless alpha plane, and strict `TIFFTAG_WEBP_LOSSLESS_EXACT` mode preserving RGB bytes where `A == 0`.
8. **Built-in `libtiff-core` Codecs**:
   - `None (1)`, `PackBits (32773)`, `NeXT (32766)`, `ThunderScan (32809)`, `LZW (5)` (with old-style/incorrect early-change TIFF quirk detection), `CCITT RLE (2) / RLEW (32771) / Group 3 T.4 1D & 2D (3) / Group 4 T.6 (4)` (exact ITU-T T.4/T.6 white/black/2D prefix state tables, EOL sync, `FAXMODE_*`, `BADFAXLINES`, `CLEANFAXDATA`, `CONSECUTIVEBADFAXLINES`, `TIFFTAG_FAXFILLFUNC`), `PixarLog (32909)` (11-bit log LUTs + delta + `deflate-rs`), and `SGILog (34676) / SGILog24 (34677)` (CIE `(u', v', L)` log-luminance encoding/decoding + RLE + dithered/un-dithered encode).

### 2.4 C ABI Layer (`crates/libtiff-cabi`)

- **Struct Binary Parity**: All structs exposed in `<tiff.h>` and `<tiffio.h>` (`TIFFHeaderCommon`, `TIFFHeaderClassic`, `TIFFHeaderBig`, `TIFFDisplay`, `TIFFYCbCrToRGB`, `TIFFCIELabToRGB`, `TIFFRGBAImage`, `TIFFCodec`, `TIFFTagMethods`, `TIFFFieldInfo`, `TIFFRational_t`) declared `#[repr(C)]` and layout-verified via compile-time `const_assert!` offset/size tests against a C host compiler probe.
- **`TIFFYCbCrToRGBInit` Single-Buffer Contract**: Preserves the exact pointer partitioning documented in `tiffio.h` lines 157–168 so callers allocating one contiguous buffer and calling `TIFFYCbCrToRGBInit` + `_TIFFfree(ycbcr)` work identically with zero leaks or misaligned pointers.
- **Allocator Pairing**: `_TIFFmalloc`, `_TIFFcalloc`, `_TIFFrealloc`, `_TIFFfree` route directly to `libc::malloc`/`calloc`/`realloc`/`free` so ownership transfers across the C/Rust boundary are always allocator-matched on Linux glibc, Alpine musl, Windows UCRT/MSVCRT, and macOS `libSystem`.
- **Linker Exports**:
  - ELF (`Debian`, `Fedora`, `Alpine`): `--version-script=crates/libtiff-cabi/libtiff.map` assigning every exported symbol to its exact `LIBTIFF_4.0`..`LIBTIFF_4.7.2` version node, `SONAME = libtiff.so.6`.
  - Windows (`Windows 11` & `Windows 2011`): `tiff.def` exporting all symbols + `TIFFOpenW` / `TIFFOpenWExt`.
  - macOS: `-install_name @rpath/libtiff.6.dylib` + exported symbol list.

---

## 3. Stage 2 Technical Design: `libgeotiff` 1.7.4 & Pure-Rust SQLite3/PROJ

### 3.1 Pure-Rust Read-Only SQLite v3 Engine (`crates/sqlite3-readonly-rs`)

Instead of linking `libsqlite3`, Stage 2 includes a dedicated `#![forbid(unsafe_code)]` read-only SQLite v3 binary file parser implementing the SQLite Database File Format specification:
- **Pager & Header**: Validates `"SQLite format 3\0"`, reads page size (`512..=65536`), encoding (`UTF-8` / `UTF-16`), schema cookie, and page cache LRU.
- **B-Tree & Payload Decoder**: Traverses interior table (`0x05`), leaf table (`0x0D`), interior index (`0x02`), and leaf index (`0x0A`) pages; decodes 64-bit varints, SQLite serial types `0..=12+` (including big-endian 8/16/24/32/48/64-bit signed ints, IEEE f64, blobs, text), and multi-page overflow payload chains.
- **Query Executor**: Parses `sqlite_schema` root pages and executes indexed/equality/range lookups required by `proj-lite-rs` against system `proj.db` (`geodetic_crs`, `projected_crs`, `vertical_crs`, `geodetic_datum`, `ellipsoid`, `prime_meridian`, `unit_of_measure`, `conversion`, `helmert_transformation`, `grid_transformation`, `alias_name`, `deprecation`).

### 3.2 Pure-Rust Cartographic Projection & CRS Engine (`crates/proj-lite-rs`)

Replaces `libproj` cleanly under Apache-2.0:
1. **Two-Tier EPSG / CRS Resolution**:
   - **Tier A (Zero-External-File Built-in Registry)**: Compact compiled binary registry baked at build time from Apache-2.0 / MIT-licensed public-domain EPSG numeric parameters (matching standard `geokeys` & `geo_ctrans.inc` / IOGP public ellipsoid/datum/unit/UTM/StatePlane tables) so `libgeotiff` works out-of-the-box in minimal/scratch containers even without `/usr/share/proj/proj.db`.
   - **Tier B (Runtime `proj.db` Override via `sqlite3-readonly-rs`)**: Searches `PROJ_DATA` / `PROJ_LIB` / OS standard paths (`/usr/share/proj/proj.db`, `/opt/homebrew/share/proj/proj.db`, etc.) to resolve full modern EPSG codes, aliases, vertical CRSs, and Helmert `TOWGS84` shifts dynamically at runtime.
2. **All 21 `proj_*` C-API Behavioral Equivalents Used by `libgeotiff`**:
   - `ProjContext` (`proj_context_create/destroy`, custom search paths), `ProjObj` (`proj_create_from_database`, `proj_create_crs_to_crs`, `proj_destroy`), CRS/ellipsoid/datum/PM/UOM/CS/CoordOp introspection, and `proj_trans` coordinate transforms.
3. **Cartographic Forward/Inverse Projection Suite (IOGP Guidance Note 7-2)**:
   - Transverse Mercator (Karney/Engsager-Poder series to sub-millimeter precision + UTM zones 1..60 N/S), Transverse Mercator South Orientated, Mercator (1SP/2SP), Oblique Mercator / Hotine A & B, Laborde, Lambert Conformal Conic (1SP/2SP/Belgium), Lambert Azimuthal Equal Area, Albers Equal Area, Stereographic (Polar A/B/C & Oblique), Equirectangular, Cassini-Soldner, Polyconic, Azimuthal Equidistant, Orthographic, Gnomonic, Cylindrical Equal Area, Sinusoidal, Robinson, Mollweide, Miller, New Zealand Map Grid, Van der Grinten, Eckert IV/VI, plus 3-param and 7-param (Position Vector & Coordinate Frame) Helmert datum transformations.
4. **PROJ.4 String Parser & Generator**: Full bidirectional support for `GTIFGetProj4Defn`, `GTIFSetFromProj4`, `GTIFProj4ToLatLong`, and `GTIFProj4FromLatLong`.

### 3.3 `libgeotiff-core` & `libgeotiff-cabi`

- **Host-Agnostic TIFF Access**: Supports both direct safe `libtiff-core` handles AND arbitrary external C `TIFFMethod` callbacks (`get`, `set`, `type`) via `GTIFNewWithMethods*`, plus `SimpleTags` (`ST_Create`, `ST_SetKey`, `ST_GetKey`, `ST_Destroy`, `ST_TagType`).
- **GeoKey Directory Codec**: Implements sorted ascending `KeyEntry` array layout, inline `SHORT` vs `GeoKeyDirectory` offset rules, `GeoDoubleParamsTag (34736)`, and `|`-separated `GeoAsciiParamsTag (34737)` packing, supporting GeoTIFF `1.0` (`1.1.0`) and OGC `1.1` (`1.1.1`) header triplets (`GTIFSetVersionNumbers`, `GTIFDirectoryInfo`).
- **XTIFF Tag Extender Chaining**: `XTIFFInitialize()` wraps any previously registered `TIFFSetTagExtender` hook cleanly, registering tags `33550`, `33920`, `33922`, `34264`, `34735`, `34736`, `34737` (and optional `34263`), and supports `TIFFPRINT_GEOKEYDIRECTORY` / `TIFFPRINT_GEOKEYPARAMS`.
- **ABI Struct & Helper Parity**: Exact `#[repr(C)]` `GTIFDefn` (including `TOWGS84Count`/`TOWGS84[7]` guarded consistently with `geo_normalize.h`), `ST_TIFF`, `ST_KEY`, `TIFFMethod`, and exported `gtCPL*` / `gtCSL*` / `GTIFStrtod` / `gtSetCSVFilenameHook` symbols matching `libgeotiff.so.5`.

---

## 4. Target OS Build Matrix, Linker Config & Pitfall Mitigation

| Target OS | Triples | Build & Linker Configuration | Key Pitfalls & Mitigations |
| :--- | :--- | :--- | :--- |
| **Debian Linux** (12/13+) | `x86_64-unknown-linux-gnu`<br>`aarch64-unknown-linux-gnu` | `cdylib` (`libtiff.so.6`, `libgeotiff.so.5`) + `staticlib`; `-Wl,--version-script=...,-soname,...` | Verify symbol versions `LIBTIFF_4.0`..`LIBTIFF_4.7.2` via `nm -D`; run `LD_PRELOAD` test against Debian `tiffinfo`, `listgeo`, `gdalinfo`. |
| **Alpine Linux** (3.20+) | `x86_64-unknown-linux-musl`<br>`aarch64-unknown-linux-musl` | Dynamic `.so`: `RUSTFLAGS="-C target-feature=-crt-static"`; Static `.a`: default `crt-static` | **Pitfall**: Rust musl defaults to `crt-static=true`, which embeds a second `libc` inside `.so` and crashes on cross-boundary `_TIFFfree`/`FILE*`. Mandating `-crt-static` for `.so` ensures single shared musl `libc`. |
| **Fedora Linux** (40/41+) | `x86_64-unknown-linux-gnu`<br>`aarch64-unknown-linux-gnu` | `-C relocation-model=pic -Wl,-z,relro,-z,now,--version-script=...` | **Pitfall**: SELinux `enforcing` rejects `.so` files with `TEXTREL` or executable stacks. All `global_asm!` blocks must use pure PIC addressing and `.section .note.GNU-stack,"",@progbits`. |
| **Windows 11 + Windows 2011 (NT 6.1)** | `x86_64-pc-windows-msvc`<br>`aarch64-pc-windows-msvc`<br>`x86_64-pc-windows-gnu`<br>(NT 6.1 check: `x86_64-win7-windows-msvc`) | Dynamic CRT (`/MD`, `-C target-feature=-crt-static`), `.def` export files (`tiff.def`, `geotiff.def`), `TIFFOpenW` / `TIFFOpenWExt` | **Pitfall 1**: Static CRT (`/MT`) breaks `FILE*` in `TIFFPrintDirectory`/`GTIFPrintDefn` across DLLs -> enforce dynamic CRT.<br>**Pitfall 2**: Windows 2011 (SBS 2011 / WHS 2011, NT 6.1) lacks Win8+/Win10+ `kernel32` APIs -> CI `check_win2011_imports.py` verifies `dumpbin /imports` uses only NT 6.1-era imports. |
| **Recent macOS** (14/15+) | `aarch64-apple-darwin`<br>`x86_64-apple-darwin`<br>(Universal2 via `lipo`) | `-C link-arg=-Wl,-install_name,@rpath/libtiff.6.dylib` / `@rpath/libgeotiff.5.dylib` | **Pitfall**: Apple ARM64 places ALL variadic arguments on the stack (not in `x0..x7` like Linux AAPCS64). Dedicated Darwin ARM64 `global_asm!` trampoline + C `va_list` integration test prevents silent ABI corruption. |

---

## 5. >99.0% Test Coverage & Verification Engineering Plan

Achieving and sustaining **>99.0% line, region, and branch coverage** across every crate is treated as a first-class architectural constraint:

1. **Measurement Pipeline (`scripts/check_coverage.py`)**:
   - Compiles and executes both Rust workspace unit/integration tests AND standalone C ABI test binaries (`include/c_tests/*.c`) under `-C instrument-coverage` (`cargo llvm-cov --branch --all-features --workspace --no-report` + C `clang -fprofile-instr-generate -fcoverage-mapping`), merging `.profraw` traces via `llvm-profdata` and exporting JSON + LCOV via `llvm-cov`.
   - Enforces **>= 99.01%** lines, **>= 99.01%** regions, and **>= 99.01%** branches per crate AND workspace-wide.
2. **Design Rules for High Coverage**:
   - **Fault-Injected I/O & Allocators**: Every codec/IFD/SQLite reader error branch (`UnexpectedEof`, `InvalidTag`, `AllocationLimitExceeded`, `IoError`, `CorruptStream`) has deterministic unit tests using custom fault-injecting streams (`FaultyIo`) and `max_single_mem_alloc` limits.
   - **Minimal Derived Dead Code**: Avoid bloated `#[derive(Debug, PartialEq)]` on internal private structs when unused; exclude only unreachable `debug_assert!`-style panics or target-specific dead branches cleanly via targeted tests rather than ignoring files.
   - **FFI Panic Boundary Testing**: Dedicated C-ABI tests install custom failing client callbacks that trigger controlled panics in test mode (behind `#[cfg(test)]`) to prove every `catch_unwind` path is exercised and returns safe error codes (`NULL`, `0`, `-1`).
   - **Differential Oracle (`crates/diff-harness`)**: Uses `dlopen` to load system C `libtiff.so.6` and `libgeotiff.so.5` alongside `libtiff-cabi` and `libgeotiff-cabi` in the same process, fuzz-comparing pixel outputs, tag serialization, BigTIFF structures, `GTIFDefn`, and `GTIFImageToPCS` across thousands of generated and real-world corpus files.
   - **Mutation & Fuzz Testing**: `cargo-mutants` checks test assertion strength on critical modules (`libtiff-core` IFD/strile sizing, `jbig1-rs` QM-coder, `lerc-rs`, `proj-lite-rs` projections); `cargo-fuzz` runs libFuzzer harnesses on untrusted inputs under ASan + UBSan.

---

## 6. Multi-Agent, Multi-LLM Review Architecture & Gate Protocol

No task in [TASKS.md](file:///usr/local/google/home/schwehr/libtiff-rs/TASKS.md) may be marked `DONE` until it passes automated CI checks AND receives **5/5 `PASS` verdicts** from five independent review agents pinned to **five different LLM models**:

```mermaid
flowchart LR
    Exec["Task Implementer Agent"] --> CI["Automated Gate: clippy + cargo-deny + >99.0% llvm-cov + 5-OS CI + diff-harness"]
    CI -->|"All green"| Swarm["Parallel 5-Model Review Swarm"]
    Swarm --> R1["1. Conformance (opus-5.5-high)"]
    Swarm --> R2["2. Safety (gemini-4-neon-xhigh)"]
    Swarm --> R3["3. Performance (fable-5.2-xhigh)"]
    Swarm --> R4["4. Coverage >99% (hydrogen-l-tf-xhigh)"]
    Swarm --> R5["5. Spec & License (gemini-4-carbon-high)"]
    R1 --> Agg["Review Aggregator (scripts/review_gate.py)"]
    R2 --> Agg
    R3 --> Agg
    R4 --> Agg
    R5 --> Agg
    Agg -->|"Any P0/P1/P2 or <99% cov"| Fix["Fix & Re-Verify Loop"]
    Fix --> CI
    Agg -->|"5/5 PASS (0 P0-P2)"| Done["Task Accepted"]
```

### 6.1 Review Agent Roster & Distinct Model Assignments

| Review Angle | Swarm Role Name | Assigned Distinct Model (Verified Available) | Core Audit Checklist |
| :--- | :--- | :--- | :--- |
| **1. Conformance** | `conformance-reviewer` | **Claude Opus 5.5 (`opus-5.5-high`)** | Exact C header compatibility, `#[repr(C)]` struct field offsets, ELF symbol versions (`LIBTIFF_4.0..4.7.2`), `va_list` promotion rules, CLI flag/exit-code parity, error/warning message behavior, differential parity vs C `libtiff`/`libgeotiff`, and verifying any upstream C bugs/divergences found are logged in `BUGS.md`. |
| **2. Safety** | `safety-reviewer` | **Gemini 4 Neon (`gemini-4-neon-xhigh`)** | `#![forbid(unsafe_code)]` enforcement on pure-Rust crates; every `unsafe` block in ABI/SIMD has valid `// SAFETY:` proof; zero UB under Miri/ASan/UBSan; `catch_unwind` at all FFI boundaries; integer overflow, allocation cap, and compression-bomb protections. |
| **3. Performance** | `performance-reviewer` | **Claude Fable 5.2 (`fable-5.2-xhigh`)** | Hot-loop zero-allocation discipline, zero-copy `mmap` fast paths, SIMD dispatch correctness & throughput (`AVX2`/`NEON`), benchmark comparison vs C `libtiff` / `libgeotiff` (flagging >10% regressions or $O(N^2)$ behavior). |
| **4. Test Coverage** | `coverage-reviewer` | **Gemini 4 Hydrogen (`hydrogen-l-tf-xhigh`)** | Verifies raw `llvm-cov` report shows **>99.0%** line, region, AND branch coverage on the modified crate(s) and workspace; flags weak/tautological assertions, uncovered error paths, missing C-ABI integration tests, and surviving `cargo-mutants`. |
| **5. Spec & License** | `spec-reviewer` | **Gemini 4 Carbon (`gemini-4-carbon-high`)** | Audits bit/byte fidelity against TIFF 6.0, Tech Notes 1–3, BigTIFF, ITU-T T.4/T.6/T.81/T.82, RFC 1950/1951/8878, LERC, WebP, XZ, OGC GeoTIFF 1.0/1.1, SQLite v3, IOGP 7-2; verifies 100% Apache-2.0 headers, strict `jbig1-rs` GPL clean-room compliance, and logging of all spec errors/contradictions in `BUGS.md`. |

*(Optional CI provider diversification: `scripts/review_gate.py` supports configuring external API model endpoints alongside native Jetski `swarm` models so teams running outside Jetski can bind distinct Anthropic, Google, and OpenAI reasoning models to the same 5-role JSON schema.)*

### 6.2 Structured Review Artifact Schema & Consensus Rule

Each review agent writes `.agents/reviews/<TASK-ID>/<angle>.json` matching:

```json
{
  "task_id": "S1-T08",
  "angle": "conformance|safety|performance|coverage|spec",
  "reviewer_model": "opus-5.5-high",
  "git_sha": "...",
  "coverage_summary": { "lines_pct": 99.42, "regions_pct": 99.31, "functions_pct": 100.0, "branches_pct": 99.18 },
  "bugs_logged": ["BUG-LIBTIFF-001", "BUG-SPEC-002"],
  "verdict": "PASS|FAIL",
  "findings": [
    {
      "id": "CONF-001",
      "severity": "P0|P1|P2|P3",
      "file": "crates/libtiff-cabi/src/dir.rs",
      "line": 142,
      "summary": "...",
      "evidence": "...",
      "remediation": "..."
    }
  ]
}
```

- **Severity Rules**: `P0` (UB / crash / ABI corruption / GPL contamination / panic across FFI), `P1` (spec mismatch / wrong output / coverage `<= 99.0%` / missing OS support / security DoS), and `P2` (performance regression >10% / uncovered edge case / missing error path) **MUST block task completion** (`verdict = "FAIL"`). Only `P3` minor nits may be logged for follow-up without blocking.
- **Zero Single-Model Echo Chamber**: The implementer model and all 5 reviewers MUST NOT share the same model family/variant; when executing in Jetski, the coordinator spawns the 5 reviewers in parallel using `swarm` (`action: "add"`, specifying each reviewer's distinct `model` and `brief`) and verifies all 5 JSON artifacts via `scripts/review_gate.py`.
