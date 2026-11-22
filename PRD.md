<!-- Copyright 2026 Google LLC
     SPDX-License-Identifier: Apache-2.0 -->

# Product Requirements Document (PRD): `libtiff-rs-experimental`

- **Project Name**: `libtiff-rs-experimental`
- **Repository Root**: `libtiff-rs/` (workspace package namespace `libtiff-rs-experimental`)
- **License**: Apache License, Version 2.0 (`Apache-2.0`) across the entire repository tree
- **Target Baselines**:
  - **Stage 1**: Drop-in pure-Rust replacement for **LibTIFF 4.7.2** (`libtiff.so.6` / `tiff.dll` / `libtiff.6.dylib`)
  - **Stage 2**: Drop-in pure-Rust replacement for **LibGeoTIFF 1.7.4** (`libgeotiff.so.5` / `geotiff.dll` / `libgeotiff.5.dylib`)
- **Related Documents**: [TIFF-NOTES.md](file:///usr/local/google/home/schwehr/libtiff-rs/TIFF-NOTES.md), [PLAN.md](file:///usr/local/google/home/schwehr/libtiff-rs/PLAN.md), [TASKS.md](file:///usr/local/google/home/schwehr/libtiff-rs/TASKS.md), `BUGS.md` (maintained continuously across all tasks)

---

## 1. Executive Summary & Problem Statement

C `libtiff` (originally authored 1988) and its downstream geospatial companion `libgeotiff` underpin virtually every imaging, GIS, archival, medical, prepress, and earth-observation stack (GDAL, QGIS, ImageMagick, Pillow, OpenCV, VTK, PDFium, Ghostscript, JHOVE). Despite decades of hardening, the C/C++ dependency graph exhibits structural risks:

1. **Memory-Safety Vulnerabilities**: Integer overflows in strip/tile byte-size arithmetic, out-of-bounds IFD/tag reads, heap buffer overflows in `TIFFRGBAImage` upsampling and codec state machines (OJPEG, LZW, CCITT, JBIG, PixarLog, SGILog), and stack/heap corruption in legacy C compressor libraries (`libjpeg`, `zlib`, `jbigkit`, `libwebp`, `liblzma`).
2. **Complex C/C++ Transitive Dependency Graph**: Linking `libtiff` + `libgeotiff` on modern Linux/Windows/macOS drags in 10+ native C/C++ libraries (`zlib`, `libdeflate`, `libjpeg-turbo`, `jbigkit`, `libLerc`, `liblzma`, `libzstd`, `libwebp`, `libsharpyuv`, `libproj`, `libsqlite3`, `libcurl`), causing ABI mismatches, licensing friction (e.g., GPL-2+ `jbigkit`), and cross-compilation pain.
3. **Ecosystem Lock-in to the C ABI**: Downstream binaries and Python/C++/Java bindings link against `libtiff.so.6` / `libgeotiff.so.5` and include `<tiffio.h>` / `<geotiffio.h>` / `<xtiffio.h>`.

`libtiff-rs-experimental` solves all three simultaneously by delivering a **100% pure-Rust, memory-safe, Apache-2.0 rewrite** of both `libtiff` (Stage 1) and `libgeotiff` (Stage 2)—along with **in-tree pure-Rust rewrites of every C/C++-only dependency**—while exposing a **100% drop-in C ABI and C header interface** across Linux, Windows, and macOS.

---

## 2. Non-Negotiable Mandates & Success Metrics

| Mandate | Requirement | Verification Gate |
| :--- | :--- | :--- |
| **Test Coverage** | **>99.0% line, region, and branch coverage** across every workspace crate and across the combined Rust + C ABI integration suite | Automated `cargo llvm-cov` + C test `.profraw` merge; CI fails any PR/task dropping below `99.00%` |
| **Drop-In C Compatibility** | 100% source and binary drop-in compatibility for **LibTIFF 4.7.2** (Stage 1) and **LibGeoTIFF 1.7.4** (Stage 2) | Identical header APIs, ELF symbol versions (`LIBTIFF_4.0`..`LIBTIFF_4.7.2`), `LD_PRELOAD`/`DYLD_INSERT_LIBRARIES` parity with `gdalinfo`, `tiffinfo`, `listgeo`, ImageMagick, Pillow |
| **Zero C/C++ Dependencies** | Zero `cc`, `cmake`, `bindgen` runtime links, or `*-sys` C crates anywhere in the dependency graph | Every C-only dependency rewritten in pure Rust inside `crates/*`; audited via `cargo tree` and `cargo deny` |
| **Entire Tree Apache-2.0** | 100% of files, crates, generated tables, headers, and tools under `Apache-2.0` | `cargo deny check licenses`, REUSE/SPDX header verification, strict **clean-room Chinese wall** for `jbig1-rs` (never inspect GPL-2+ `jbigkit` code) |
| **Platform Matrix** | Full build, C-ABI linkage, and test pass on **Debian Linux**, **Alpine Linux**, **Fedora Linux**, **Windows 2011** (Windows 11 + NT 6.1 Win7/SBS2011 ABI baseline), and **recent macOS** | Automated multi-OS matrix + `dumpbin`/`nm`/`ldd`/`otool` ABI & import-table checks |
| **Multi-LLM Review Gate** | Every task reviewed by **5 separate review agents using 5 different LLM models** covering Conformance, Safety, Performance, Test Coverage, and Spec Correctness | Structured JSON verdicts stored per task; zero `P0`/`P1`/`P2` issues remaining |

---

## 3. Target Platforms & OS Compatibility Requirements

### 3.1 Supported Operating Systems & Toolchains

1. **Debian Linux** (Debian 12 Bookworm / Debian 13 Trixie+, `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`)
   - Dynamic `libtiff.so.6` (`SONAME libtiff.so.6`) and `libgeotiff.so.5` (`SONAME libgeotiff.so.5`) with GNU symbol version map (`LIBTIFF_4.0`..`LIBTIFF_4.7.2`), plus static `libtiff.a` / `libgeotiff.a` and `pkg-config` (`libtiff-4.pc`, `libgeotiff.pc`).
   - Must pass drop-in replacement tests (`LD_PRELOAD` and re-link) with Debian `libtiff-tools`, `geotiff-bin`, `gdal-bin`, and `python3-pyproj`/`python3-gdal`.
2. **Alpine Linux** (Alpine 3.20+, `x86_64-unknown-linux-musl`, `aarch64-unknown-linux-musl`)
   - Dynamic `.so` targets MUST build with dynamic musl CRT (`-C target-feature=-crt-static`) so `_TIFFmalloc`/`_TIFFfree` and `FILE*` operations share the caller's musl `libc` allocator and stdio locks without dual-heap corruption.
   - Static `.a` targets must also build cleanly for single-binary musl containers.
3. **Fedora Linux** (Fedora 40/41+, `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`)
   - Must compile strictly position-independent (`PIC`) with zero text relocations (`readelf -d` contains no `TEXTREL`), enforcing `-Wl,-z,relro,-z,now` and non-executable stack (`PT_GNU_STACK` `RW` only) so SELinux `enforcing` mode permits loading without `execmod`.
4. **Windows ("Windows 2011" Dual-Target Resolution)**
   - **Primary Tier-1 Target — Windows 11**: `x86_64-pc-windows-msvc`, `aarch64-pc-windows-msvc`, and `x86_64-pc-windows-gnu` (MinGW-w64 UCRT). Produces `tiff.dll` + `tiff.lib`, `geotiff.dll` + `geotiff.lib`, static variants, and full `TIFFOpenW` / `TIFFOpenWExt` UTF-16 path APIs plus Win32 `HANDLE` (`USE_WIN32_FILEIO`) and POSIX `fd` modes.
   - **Legacy Compatibility Target — Windows 2011 (Windows Small Business Server 2011 / Windows Home Server 2011, NT 6.1 SP1)**: Because "Windows 2011" can also refer to Microsoft's 2011 server/SBS releases based on NT 6.1 (Windows 7 / Server 2008 R2 kernel ABI), workspace crates MUST NOT directly call post-NT-6.1 Win32 APIs (no mandatory `kernel32.dll` imports introduced in Win8/Win10+ such as `GetSystemTimePreciseAsFileTime` or `WaitOnAddress` in core paths; any optional runtime optimization must use `GetProcAddress` fallback). Verified via Tier-3 `x86_64-win7-windows-msvc` / `dumpbin /imports` audit.
   - Dynamic CRT (`/MD`, `-C target-feature=-crt-static`) is mandatory for DLLs so `TIFFPrintDirectory(tif, FILE*, ...)` and `GTIFPrintDefn(..., FILE*)` safely operate on caller `FILE*` pointers and `_TIFFmalloc`/`_TIFFfree` pair with C callers.
5. **Recent macOS** (macOS 14 Sonoma / macOS 15 Sequoia+, `aarch64-apple-darwin` & `x86_64-apple-darwin`)
   - Produces `libtiff.6.dylib`, `libgeotiff.5.dylib`, and Universal2 (`lipo`) fat binaries with `-install_name @rpath/libtiff.6.dylib` and `@rpath/libgeotiff.5.dylib`, passing `DYLD_INSERT_LIBRARIES` drop-in verification and respecting Apple ARM64's stack-only variadic ABI rules.

---

## 4. Pure-Rust In-Tree Dependency Crates (Zero C Libraries, All Apache-2.0)

External crates from crates.io are permitted ONLY if they are pure Rust, `Apache-2.0` / `MIT`, and already mature; however, per project mandate, **every dependency that is normally C/C++-only or lacks a pure-Rust Apache-2.0 drop-in covering all LibTIFF/LibGeoTIFF requirements is rewritten in pure Rust as a separate crate inside `crates/`**:

| Upstream C/C++ Library | In-Tree Pure-Rust Crate | Stage | Purpose & Special Requirements |
| :--- | :--- | :--- | :--- |
| `zlib` + `libdeflate` | `crates/deflate-rs` | Stage 1 | RFC 1950/1951/1952 streaming zlib (`Compression = 8, 32946`) + whole-buffer fast deflate levels 1–12 (`TIFFTAG_DEFLATE_SUBCODEC`: `DEFLATE_SUBCODEC_ZLIB` / `DEFLATE_SUBCODEC_LIBDEFLATE`), `PixarLog` (`32909`), `LERC+Deflate`. |
| `libjpeg-turbo` (8 & 12-bit) | `crates/jpeg-rs` | Stage 1 | ITU-T T.81 / ISO 10918-1: 8-bit & 12-bit Baseline (`SOF0`), Extended (`SOF1`), Progressive (`SOF2`), 2–16 bit Lossless (`SOF3`), abbreviated streams (`TIFFTAG_JPEGTABLES`), raw downsampled YCbCr MCU row encode/decode, CMYK/YCCK, restart markers, and `OJPEG` (`Compression = 6`) tag-512..521 stream repair. |
| `jbigkit` (**GPL-2+ upstream**) | `crates/jbig1-rs` | Stage 1 | **STRICT CLEAN-ROOM IMPLEMENTATION** from ITU-T T.82 (03/1993) / ISO/IEC 11544 specification. Handles TIFF `Compression = 34661` (`ISO JBIG`), `TIFFTAG_JBIGOPTIONS` (`34750`), and T.85 (`Compression = 9`) bi-level encoding/decoding. **Zero inspection of `jbigkit` source code.** |
| `libLerc` (C++) | `crates/lerc-rs` | Stage 1 | Esri LERC v1 (`CntZ`) and v2.0–v4.0 (`BitStuffer`, Huffman, `i8/u8/i16/u16/i32/u32/f32/f64`, multi-band, NaN/validity masks), plus `TIFFTAG_LERC_PARAMETERS` (`50674`) & `TIFFTAG_LERC_ADD_COMPRESSION` (`NONE`/`DEFLATE`/`ZSTD`). |
| `liblzma` / XZ Utils | `crates/lzma2-rs` | Stage 1 | XZ container + LZMA2 encoder/decoder (presets 0–9, `TIFFTAG_LZMAPRESET`, CRC32/CRC64, dictionary sizes, `Compression = 34925`). |
| `libzstd` | `crates/zstd-rs` | Stage 1 | RFC 8878 Zstandard frame & streaming encoder/decoder (levels -5..22, `TIFFTAG_ZSTD_LEVEL`, FSE/Huffman, XXH64 checksums, `Compression = 50000`, `LERC+ZSTD`). |
| `libwebp` + `libsharpyuv` | `crates/webp-rs` | Stage 1 | RIFF WebP container + VP8 lossy (macroblock intra/DCT/boolean arithmetic coding + iterative SharpYUV RGB->YCbCr 4:2:0) + VP8L lossless (LZ77/color-cache/prefix coding + `TIFFTAG_WEBP_LOSSLESS_EXACT` preserving RGB where `A == 0`) + `ALPH` chunk (`Compression = 50001`). |
| `libsqlite3` | `crates/sqlite3-readonly-rs` | Stage 2 | Read-only pure-Rust SQLite v3 binary database file format reader (100-byte header, B-tree interior/leaf table & index pages, varints, serial types, overflow chains, `sqlite_schema` query engine) to read system `proj.db` files with zero C code. |
| `libproj` (C++) | `crates/proj-lite-rs` | Stage 2 | Embedded Apache-2.0 compatible EPSG/GeoTIFF registry + optional runtime `proj.db` loading via `sqlite3-readonly-rs` (`PROJ_DATA`/`PROJ_LIB`); implements all 21 `proj_*` lookup/CRS/operation functions used by `libgeotiff`, `PROJ.4` string generation/parsing, Helmert 3/7-param `TOWGS84` shifts, and all GeoTIFF `CT_*` forward/inverse projections. |

---

## 5. Stage 1 Detailed Requirements: `libtiff` 4.7.2 Pure-Rust Rewrite

### 5.1 Safe Idiomatic Rust API (`libtiff-core`) + C Drop-In (`libtiff-cabi`)

`libtiff-core` provides a `#![forbid(unsafe_code)]`, thread-safe (per `TiffFile` handle), ergonomic Rust library. `libtiff-cabi` wraps `libtiff-core` into `libtiff.so.6` / `tiff.dll` / `libtiff.6.dylib` and `libtiff.a`, matching C headers `<tiff.h>`, `<tiffio.h>`, `<tiffconf.h>`, and `<tiffvers.h>`.

### 5.2 Container Formats & Binary I/O

1. **Classic TIFF (`TIFF_VERSION_CLASSIC = 42`)**: Little-endian (`II`, `0x4949`) and Big-endian (`MM`, `0x4D4D`), 32-bit offsets, 12-byte IFD entries (4-byte inline threshold).
2. **BigTIFF (`TIFF_VERSION_BIG = 43`)**: `II`/`MM`, `tiff_offsetsize = 8`, `tiff_unused = 0`, 64-bit offsets/counts, 20-byte IFD entries (8-byte inline threshold). Automatic transparent support via `"8"` open mode flag and reading existing BigTIFF files (`TIFFIsBigTIFF`).
3. **Microsoft Document Imaging (`MDI`)**: `MDI_LITTLEENDIAN (0x5045)` and `MDI_BIGENDIAN (0x4550)` recognition and open support.
4. **Open Modes & Options (`TIFFOpen`, `TIFFOpenExt`, `TIFFFdOpen`, `TIFFFdOpenExt`, `TIFFClientOpen`, `TIFFClientOpenExt`, `TIFFOpenW`, `TIFFOpenWExt`)**:
   - All mode characters: `r`, `r+`, `w`, `w+`, `a`, `8` (BigTIFF), `4` (Classic forced), `b` (Big-endian), `l` (Little-endian), `H`/`L`/`B` (fillorder), `c`/`C` (strip chopping control), `m`/`M` (mmap control), `h` (read header only), `D` (deferred strile writing), `O` (open options).
   - `TIFFOpenOptions`: `MaxSingleMemAlloc`, `MaxCumulatedMemAlloc`, `WarnAboutUnknownTags`, `ErrorHandlerExtR`, `WarningHandlerExtR` (per-handle re-entrant error/warning handlers).
   - Custom client I/O procs (`TIFFReadWriteProc`, `TIFFSeekProc`, `TIFFCloseProc`, `TIFFSizeProc`, `TIFFMapFileProc`, `TIFFUnmapFileProc`) and client info slots (`TIFFGetClientInfo` / `TIFFSetClientInfo`).

### 5.3 IFD Graph, Tag Engine & Metadata Subsystem

1. **All 18 `TIFFDataType` variants**: `NOTYPE (0)`, `BYTE (1)`, `ASCII (2)`, `SHORT (3)`, `LONG (4)`, `RATIONAL (5)`, `SBYTE (6)`, `UNDEFINED (7)`, `SSHORT (8)`, `SLONG (9)`, `SRATIONAL (10)`, `FLOAT (11)`, `DOUBLE (12)`, `IFD (13)`, `LONG8 (16)`, `SLONG8 (17)`, `IFD8 (18)`. Exact endianness swabbing and `TIFFDataWidth` parity.
2. **Full Tag Registry**:
   - All baseline, extended, TIFF/EP, TIFF/FX, Adobe PageMaker 6.0 Tech Note 1–4 (`SubIFDs 330`, `ClipPath 343-345`, `Indexed 346`, `ICCLab/ITULab`), Tech Note 2 (`JPEGTables 347`), Photoshop (`34377`, `37724`), XMP (`700`), ICC (`34675`), IPTC (`33723`), EXIF (`34665`), GPS (`34853`), Interop (`40965`), DNG 1.0–1.7 tags (`50706..52546`), GDAL (`42112`, `42113`, `50844`), GeoTIFF tags (`33550`, `33920`, `33922`, `34264`, `34735`, `34736`, `34737`), DGIWG (`50908`, `50909`).
   - Unknown tags preserved as anonymous `TIFFField` descriptors (`TIFFFieldIsAnonymous`), inspectable via `TIFFGetTagListCount` / `TIFFGetTagListEntry`.
3. **IFD Lifecycle & Manipulation**:
   - Cycle detection on IFD chains and SubIFD trees (bounded visited-offset set).
   - `TIFFSetDirectory`, `TIFFSetSubDirectory`, `TIFFCreateDirectory`, `TIFFCreateCustomDirectory`, `TIFFCreateEXIFDirectory`, `TIFFCreateGPSDirectory`, `TIFFReadDirectory`, `TIFFReadCustomDirectory`, `TIFFReadEXIFDirectory`, `TIFFReadGPSDirectory`, `TIFFWriteDirectory`, `TIFFWriteCustomDirectory`, `TIFFCheckpointDirectory`, `TIFFRewriteDirectory`, `TIFFUnlinkDirectory`, `TIFFNumberOfDirectories`, `TIFFCurrentDirectory`, `TIFFCurrentDirOffset`, `TIFFLastDirectory`.
   - `TIFFDeferStrileArrayWriting` & `TIFFForceStrileArrayWriting` + `TIFFGetStrileOffset*` / `TIFFGetStrileByteCount*` (critical for Cloud Optimized GeoTIFF / COG metadata-first ghost headers!).
   - Dynamic tag extension APIs: `TIFFSetTagExtender`, `TIFFMergeFieldInfo`, `TIFFFindField`, `TIFFFieldWithTag`, `TIFFFieldWithName`, `TIFFField*` accessors, `TIFFAccessTagMethods`.

### 5.4 Raster Geometry, Sample Formats & Predictors

- **Organizations**: Strips (`RowsPerStrip`, `StripOffsets`, `StripByteCounts`, `TIFFSetupStrips`, strip chopping of uncompressed single-strip files) and 2D/3D Tiles (`TileWidth`, `TileLength`, `TileDepth`, `ImageDepth`, `TileOffsets`, `TileByteCounts`).
- **Planar Configuration**: `PLANARCONFIG_CONTIG (1)` and `PLANARCONFIG_SEPARATE (2)` across scanline, strip, and tile I/O.
- **Bit Depths & Sample Formats**: Arbitrary `BitsPerSample` 1..64 (including non-byte-aligned 1, 2, 4, 6, 10, 12, 14, 24-bit packed streams), `FillOrder` (`MSB2LSB` / `LSB2MSB`), `SampleFormat`: `UINT (1)`, `INT (2)`, `IEEEFP (3)` including **16-bit half-float**, **24-bit fp24** (Tech Note 3), **32-bit f32**, **64-bit f64**, `VOID (4)`, `COMPLEXINT (5)`, `COMPLEXIEEEFP (6)`.
- **Predictors (`TIFFTAG_PREDICTOR = 317`)**:
  - `PREDICTOR_NONE (1)`
  - `PREDICTOR_HORIZONTAL (2)`: 8/16/32/64-bit sample differencing with byte-order awareness.
  - `PREDICTOR_FLOATINGPOINT (3)`: Adobe Photoshop TIFF Tech Note 3 byte-shuffling + horizontal byte differencing for 16/24/32/64-bit IEEE float rasters.

### 5.5 All 21 Builtin Compression Schemes + Extensible Plugin Codec API

All 21 builtin codecs observed in `libtiff` 4.7.2 MUST be implemented, configured by default (`TIFFIsCODECConfigured == 1`), and queryable via `TIFFFindCODEC` / `TIFFGetConfiguredCODECs`, plus runtime extensibility via `TIFFRegisterCODEC` / `TIFFUnRegisterCODEC`:

| Scheme ID | Name | Read | Write | Pure-Rust Implementation / Crate | Key Pseudo-Tags & Specifics |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `1` | `None` (Dump) | Yes | Yes | `libtiff-core` | Native endian swabbing (`TIFFSwab*`), bit reversal |
| `2` | `CCITT RLE` | Yes | Yes | `libtiff-core` | T.4 1D Modified Huffman, byte-aligned rows |
| `3` | `CCITT Group 3` (`T4`) | Yes | Yes | `libtiff-core` | 1D & 2D (`GROUP3OPT_2DENCODING`), `GROUP3OPT_FILLBITS`, `GROUP3OPT_UNCOMPRESSED`, `TIFFTAG_FAXMODE`, `TIFFTAG_BADFAXLINES`, `CLEANFAXDATA`, `TIFFTAG_FAXFILLFUNC` |
| `4` | `CCITT Group 4` (`T6`) | Yes | Yes | `libtiff-core` | T.6 2D MMR encoding/decoding, `GROUP4OPT_UNCOMPRESSED`, RTC handling |
| `5` | `LZW` | Yes | Yes | `libtiff-core` | Variable 9..12-bit codes, MSB-first packing, clear/EOI codes, early-change compatibility quirks for legacy writers |
| `6` | `Old-style JPEG` (`OJPEG`) | Yes | No* | `libtiff-core` + `jpeg-rs` | Decode-only (matches upstream `libtiff`), reconstructs fragmented streams from `JPEGIFOFFSET`, `JPEGIFBYTECOUNT`, `JPEGQTABLES`, `JPEGDCTABLES`, `JPEGACTABLES`, `JPEGRESTARTINTERVAL` |
| `7` | `JPEG` (Tech Note 2) | Yes | Yes | `jpeg-rs` | 8-bit & 12-bit lossy DCT + lossless, `TIFFTAG_JPEGQUALITY`, `TIFFTAG_JPEGCOLORMODE` (`RAW`/`RGB`), `TIFFTAG_JPEGTABLESMODE`, `TIFFTAG_JPEGTABLES` |
| `8` | `AdobeDeflate` | Yes | Yes | `deflate-rs` | RFC 1950 zlib wrapper, `TIFFTAG_ZIPQUALITY`, `TIFFTAG_DEFLATE_SUBCODEC` (`ZLIB`/`LIBDEFLATE`) |
| `32766` | `NeXT` | Yes | No* | `libtiff-core` | 2-bit grayscale RLE decode-only (matches upstream `libtiff`) |
| `32771` | `CCITT RLE/W` | Yes | Yes | `libtiff-core` | Word-aligned CCITT 1D RLE |
| `32773` | `PackBits` | Yes | Yes | `libtiff-core` | Byte-oriented Macintosh RLE (`-127..127` literal/repeat headers) |
| `32809` | `ThunderScan` | Yes | No* | `libtiff-core` | 4-bit ThunderScan RLE decode-only (matches upstream `libtiff`) |
| `32909` | `PixarLog` | Yes | Yes | `libtiff-core` + `deflate-rs` | 11-bit log-luminance LUT + horizontal delta + zlib deflate, `TIFFTAG_PIXARLOGDATAFMT` (`8BIT`, `8BITABGR`, `11BITLOG`, `12BITPICIO`, `16BIT`, `FLOAT`), `TIFFTAG_PIXARLOGQUALITY` |
| `32946` | `Deflate` (legacy) | Yes | Yes | `deflate-rs` | Shares `AdobeDeflate` engine |
| `34661` | `ISO JBIG` | Yes | Yes | `jbig1-rs` | Clean-room ITU-T T.82 bi-level codec + `TIFFTAG_JBIGOPTIONS` (`34750`) |
| `34676` | `SGILog` | Yes | Yes | `libtiff-core` | 32-bit LogLuv (`u', v', L`) & 16-bit LogL RLE, `TIFFTAG_SGILOGDATAFMT` (`FLOAT`, `16BIT`, `RAW`, `8BIT`), `TIFFTAG_SGILOGENCODE` (`NODITHER`/`RANDITHER`), public `LogL*`/`uv_*`/`XYZtoRGB24` APIs |
| `34677` | `SGILog24` | Yes | Yes | `libtiff-core` | 24-bit packed LogLuv (`10+14` bit) |
| `34887` | `LERC` | Yes | Yes | `lerc-rs` | `TIFFTAG_LERC_VERSION`, `TIFFTAG_LERC_ADD_COMPRESSION` (`NONE`/`DEFLATE`/`ZSTD`), `TIFFTAG_LERC_MAXZERROR`, `TIFFTAG_LERC_PARAMETERS` (`50674`) |
| `34925` | `LZMA` | Yes | Yes | `lzma2-rs` | XZ/LZMA2 streams, `TIFFTAG_LZMAPRESET` (0..9) |
| `50000` | `ZSTD` | Yes | Yes | `zstd-rs` | `TIFFTAG_ZSTD_LEVEL` (-5..22) |
| `50001` | `WEBP` | Yes | Yes | `webp-rs` | `TIFFTAG_WEBP_LEVEL`, `TIFFTAG_WEBP_LOSSLESS`, `TIFFTAG_WEBP_LOSSLESS_EXACT` |

*Note: Schemes `6`, `32766`, and `32809` reject encoding with standard `libtiff` error diagnostics, matching upstream `libtiff` 4.7.2 exactly. Custom user codecs (e.g., JPEG XL `50002` / `52546`) remain pluggable via `TIFFRegisterCODEC`.*

### 5.6 Colorimetry, `TIFFRGBAImage`, and C ABI Functions

- **Colorimetry**: `TIFFCIELabToRGBInit`, `TIFFCIELabToXYZ`, `TIFFXYZToRGB`, `TIFFYCbCrToRGBInit` (respecting the exact user-allocated single-buffer pointer layout documented in `tiffio.h` lines 157–177), `TIFFYCbCrtoRGB`, plus `LogL16*`, `LogL10*`, `LogLuv24*`, `LogLuv32*`, `uv_encode`/`uv_decode`, `XYZtoRGB24`.
- **`TIFFRGBAImage`**: `TIFFRGBAImageOK`, `TIFFRGBAImageBegin`, `TIFFRGBAImageGet`, `TIFFRGBAImageEnd`, `TIFFReadRGBAImage`, `TIFFReadRGBAImageOriented`, `TIFFReadRGBAStrip`, `TIFFReadRGBAStripExt`, `TIFFReadRGBATile`, `TIFFReadRGBATileExt`. Supports all photometric spaces (`MinIsWhite`, `MinIsBlack`, `RGB`, `Palette`, `Mask`, `CMYK/Separated`, `YCbCr`, `CIELab`, `ICCLab`, `ITULab`, `LogL`, `LogLuv`), all 8 orientations (`1..8`), `UaToAa`, `Bitdepth16To8`, and custom `put.contig` / `put.separate` callbacks.
- **All ~196 Exported C Symbols**: Exact parity with `libtiff.so.6` (`LIBTIFF_4.0`..`LIBTIFF_4.7.2`), including variadic functions (`TIFFOpen`, `TIFFGetField`, `TIFFSetField`, `TIFFGetFieldDefaulted`, `TIFFError*`, `TIFFWarning*`), `va_list` variants (`TIFFVGetField`, `TIFFVSetField`, `TIFFVGetFieldDefaulted`), and `_TIFF*` memory/overflow utilities (`_TIFFmalloc`, `_TIFFcalloc`, `_TIFFrealloc`, `_TIFFfree`, `_TIFFMultiply32`, `_TIFFMultiply64`, `_TIFFAdd64`, `_TIFFMultiplySSize`, `_TIFFAddSSize`, `_TIFFCastUInt64ToSSize`, `_TIFFCastUInt64ToUInt32`, `_TIFFComputeRowOffset`, `_TIFFComputeBitOffset`, `_TIFFComputeRowSize64`, `_TIFFClampDoubleToUInt32`, `_TIFFCheckMalloc`, `_TIFFCheckRealloc`, `_TIFFRewriteField`, `_TIFFGetExifFields`, `_TIFFGetGpsFields`).
- **Stage 1 CLI Tools (`libtiff-cli`)**: Drop-in CLI binaries covering all 19 tools shipped in `libtiff-tools`: `tiffinfo`, `tiffdump`, `tiffcp`, `tiffcrop`, `tiffcmp`, `tiffsplit`, `tiffset`, `tiff2rgba`, `tiff2bw`, `tiffdither`, `tiffmedian`, `tiff2ps`, `tiff2pdf`, `fax2tiff`, `fax2ps`, `pal2rgb`, `ppm2tiff`, `raw2tiff`, `rgb2ycbcr`/`thumbnail` (where included in upstream `tools/`).

---

## 6. Stage 2 Detailed Requirements: `libgeotiff` 1.7.4 Pure-Rust Rewrite

Stage 2 builds on top of Stage 1 (`libtiff-core` / `libtiff-cabi`) and our pure-Rust `sqlite3-readonly-rs` and `proj-lite-rs` crates to provide a 100% pure-Rust replacement for **LibGeoTIFF 1.7.4**.

### 6.1 Standards & Specifications

- **GeoTIFF Revision 1.0** (Ritter & Ruth, 1995)
- **OGC GeoTIFF Standard Version 1.1 (`19-008r4`)** (2D & 3D Geographic/Projected CRS, Vertical CRS, `ProjectedCRSGeoKey` vs `GeodeticCRSGeoKey`, `GeogEllipsoidGeoKey`, `VerticalCSTypeGeoKey`)
- **Cloud Optimized GeoTIFF (COG / OGC `21-026`)** metadata layout support when combined with Stage 1 deferred strile writing.

### 6.2 `xtiffio.h` & GeoTIFF Tag Integration

- Registers TIFF tags `33550` (`ModelPixelScaleTag`), `33920` (`IntergraphMatrixTag`), `33922` (`ModelTiepointTag`), `34264` (`ModelTransformationTag`), `34735` (`GeoKeyDirectoryTag`), `34736` (`GeoDoubleParamsTag`), and `34737` (`GeoAsciiParamsTag`), plus optional `34263` (`JPL_CARTO_IFD`) and `TIFFPRINT_GEOKEYDIRECTORY` / `TIFFPRINT_GEOKEYPARAMS` directory printing flags.
- Preserves chaining with any user-registered `TIFFSetTagExtender` callback (`XTIFFInitialize`, `XTIFFOpen`, `XTIFFOpenExt`, `XTIFFFdOpen`, `XTIFFFdOpenExt`, `XTIFFClientOpen`, `XTIFFClientOpenExt`, `XTIFFClose`).

### 6.3 Core `GTIF*`, `ST_*`, & Normalization Subsystem

1. **Lifecycle & Methods**: `GTIFNew`, `GTIFNewEx`, `GTIFNewSimpleTags`, `GTIFNewWithMethods`, `GTIFNewWithMethodsEx`, `GTIFFree`, `GTIFGetUserData`, `GTIFWriteKeys`, `GTIFDirectoryInfo`, `GTIFSetVersionNumbers` (`1.1.0` vs `1.1.1`), `_GTIFSetDefaultTIFF`, `_GTIFcalloc`/`_GTIFrealloc`/`_GTIFFree`/`_GTIFmemcpy`.
2. **GeoKey Read/Write**: `GTIFKeyInfo`, `GTIFKeyGet`, `GTIFKeyGetASCII`, `GTIFKeyGetSHORT`, `GTIFKeyGetDOUBLE`, `GTIFKeySet` (variadic C ABI). Supports sorting keys ascending per spec, packing SHORT inline vs deferred in `GeoKeyDirectoryTag`, packing DOUBLE in `GeoDoubleParamsTag`, and `|`-delimited NUL-terminated packing in `GeoAsciiParamsTag`.
3. **Symbolic Dictionaries & Text Import/Export**:
   - Complete GeoTIFF 1.0 & 1.1 key/value/type/tag tables (`GTIFKeyName`, `GTIFKeyNameEx`, `GTIFValueName`, `GTIFValueNameEx`, `GTIFTypeName`, `GTIFTagName`, `GTIFKeyCode`, `GTIFValueCode`, `GTIFTypeCode`, `GTIFTagCode`).
   - `GTIFPrint` & `GTIFImport` matching upstream `listgeo`/`geotifcp` text round-trip format.
4. **SimpleTags In-Memory Mechanism**: `GTIFSetSimpleTagsMethods`, `ST_Create`, `ST_Destroy`, `ST_SetKey`, `ST_GetKey`, `ST_TagType`.
5. **Coordinate Transformations (`GTIFImageToPCS` / `GTIFPCSToImage`)**:
   - Priority order per GeoTIFF spec: `ModelTransformationTag` (4x4 affine matrix including rotation/shear) -> `ModelTiepointTag` + `ModelPixelScaleTag` -> multi-tiepoint affine least-squares/polynomial fit or GCP triangulation parity.
   - Strict handling of `GTRasterTypeGeoKey` (`PixelIsArea = 1` vs `PixelIsPoint = 2`).
6. **EPSG Normalization & `proj-lite-rs` Integration (`geo_normalize.h`)**:
   - Exact `#[repr(C)]` `GTIFDefn` struct (`Model`, `PCS`, `GCS`, `UOMLength`, `UOMLengthInMeters`, `UOMAngle`, `UOMAngleInDegrees`, `Datum`, `PM`, `PMLongToGreenwich`, `Ellipsoid`, `SemiMajor`, `SemiMinor`, `TOWGS84Count`, `TOWGS84[7]`, `ProjCode`, `Projection`, `CTProjection`, `nParms`, `ProjParm[10]`, `ProjParmId[10]`, `MapSys`, `Zone`, `DefnSet`).
   - `GTIFGetDefn`, `GTIFAllocDefn`, `GTIFFreeDefn`, `GTIFPrintDefn`, `GTIFPrintDefnEx`.
   - EPSG database queries: `GTIFGetPCSInfo*`, `GTIFGetProjTRFInfo*`, `GTIFGetGCSInfo*`, `GTIFGetDatumInfo*`, `GTIFGetEllipsoidInfo*`, `GTIFGetPMInfo*`, `GTIFGetUOMLengthInfo*`, `GTIFGetUOMAngleInfo*`, `GTIFFreeMemory`.
   - Angle & MapSys helpers: `GTIFAngleStringToDD`, `GTIFAngleToDD`, `GTIFDecToDMS`, `GTIFMapSysToPCS`, `GTIFMapSysToProj`, `GTIFPCSToMapSys`, `GTIFProjToMapSys`, `GTIFAttachPROJContext`, `GTIFGetPROJContext`.
   - PROJ.4 bridge: `GTIFGetProj4Defn`, `GTIFSetFromProj4`, `GTIFProj4ToLatLong`, `GTIFProj4FromLatLong`, `GTIFDeaccessCSV` (no-op compatibility).
   - `cpl_serv.h` compatibility exports (`gtCPL*`, `gtCSL*`, `GTIFStrtod`, `gtSetCSVFilenameHook`).
7. **Stage 2 CLI Tools (`libgeotiff-cli`)**: `listgeo`, `applygeo`, and `geotifcp` (supporting GeoTIFF metadata preservation/injection alongside Stage 1 compression flags).

---

## 7. Security, Performance, Licensing & Quality Constraints

1. **Memory Safety & Panic Isolation**:
   - All pure-Rust core/codec/PROJ/SQLite crates enforce `#![forbid(unsafe_code)]`.
   - `unsafe` is strictly quarantined to `c-variadic-abi`, `tiff-simd`, `libtiff-cabi`, and `libgeotiff-cabi`, with mandatory `// SAFETY:` comments, Miri verification on pure-Rust unsafe subsets, and `std::panic::catch_unwind` at every C FFI entrypoint so Rust panics NEVER unwind into C callers.
   - Zero unvalidated allocations: `TIFFOpenOptions` single/cumulated allocation limits and `TIFFGetMaxCompressionRatio` guard every codec decompression buffer, IFD array read, and RGBA buffer allocation against zip-bomb / OOM CVEs.
2. **Performance Targets**:
   - Uncompressed / Deflate / Zstd / JPEG / PackBits / LZW strip & tile throughput within **90%–125% of C `libtiff` 4.7.2** on x86_64 AVX2 and ARM64 NEON.
   - Zero unnecessary copies on `mmap`-backed reads and zero heap allocations per scanline inside steady-state loops.
3. **Clean-Room & Licensing Compliance**:
   - Every file begins with an SPDX `Apache-2.0` header (`Copyright 2026 Google LLC` / contributors).
   - **`jbig1-rs` Chinese Wall**: Authored strictly from ITU-T T.82 (03/1993) and ISO/IEC 11544 public standard specifications and test vectors. Reading or copying code from `jbigkit` (GPL-2+) is strictly forbidden.
   - **EPSG Data Licensing**: If any runtime `proj.db` (which carries EPSG Terms of Use in upstream PROJ) is read optionally from system `PROJ_DATA`, `sqlite3-readonly-rs` reads it as user-installed external data at runtime without bundling non-Apache data into the repository; compiled-in fallback tables inside `proj-lite-rs` are derived solely from public-domain / Apache-2.0 / MIT-compatible geometric parameters (`geokeys`, ellipsoids, standard map projection formulas, and libgeotiff MIT `geo_ctrans.inc` equivalents rewritten cleanly under Apache-2.0).
4. **Release Acceptance Criteria**:
   - Stage 1 complete when `S0-T01..S0-T06` and `S1-T01..S1-T27` pass all CI gates, achieve >99.0% line/region/branch coverage, pass all 5 OS platform builds/tests, pass fuzzing (zero crashes in 24h continuous corpus run), maintain an audited `BUGS.md` catalog of all upstream `libtiff`/codec and TIFF/codec spec bugs found during implementation/testing, and obtain **5/5 PASS** across all 5 distinct-model review agents.
   - Stage 2 complete when `S2-T01..S2-T15` meet the exact same criteria plus full GDAL `GTiff`/`COG` integration parity, OGC GeoTIFF 1.1 validation, and Stage 2 `BUGS.md` entries covering `libgeotiff`/GeoTIFF spec defects.
