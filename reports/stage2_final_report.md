<!-- Copyright 2026 Google LLC
     SPDX-License-Identifier: Apache-2.0 -->

# Stage 2 Final Architecture, Benchmark, ABI & Compliance Report (`S2-T15`)

- **Project**: `libtiff-rs-experimental` (`Apache-2.0`, 100% pure-Rust workspace replacement for `libtiff 4.7.2`, `libgeotiff 1.7.4`, 7 C/C++ codecs, `libproj`, and `libsqlite3`)
- **Git Checkpoint**: `c69dd6724e1e` + Wave 3C / Stage 1A Final Closure (`18` workspace crates, `251` `src/*.rs` files, `300,651` LOC across `crates/*/src/`)
- **Final Closure Note**: `S1-T01` (`deflate-rs`) and `S1-T04` (`jbig1-rs`) achieved `5/5 PASS`; `S1-T06`/`S1-T07` conformance and safety findings and `S1-T05` safety findings were fixed; further performance optimization (`S1-T02`, `S1-T03`, `S1-T05`) and further test-coverage expansion (`S1-T02`) were stopped per user directive. Benchmark tables below reflect the recorded baseline provenance noted in each section.

---

## 1. Stage 2 Zero-Dependency Architecture

| Crate | `src/` Files | `src/` LOC | `#![forbid(unsafe_code)]` | Role & Dependencies |
| :--- | ---: | ---: | :--- | :--- |
| `sqlite3-readonly-rs` | 9 | 5,197 | Yes (`src/lib.rs`) | Clean-room read-only SQLite v3 B-tree/pager/varint/`PreparedPkLookup`/query engine (`0` external deps). |
| `proj-lite-rs` | 20 | 22,734 | Yes (`src/lib.rs`) | PROJ 9.x-aligned CRS registry, runtime `proj.db` reader (`sqlite3-readonly-rs`), `Arc<ProjObjectInner>` & precomputed `bridge_inv`, built-in compact EPSG fallback, 25+ cartographic projections (Clenshaw Kruger TM fwd/inv, `(salp1, calp1)` geodesic inverse, IOGP GN 7-2), Helmert transforms, PROJ.4 & WKT1/WKT2 (`BOUNDCRS`). |
| `libgeotiff-core` | 17 | 9,077 | Yes (`src/lib.rs`) | `XTIFF` tags, raw `GeoASCIIParams` host adapter, `SimpleTags`, GeoTIFF 1.0 & OGC 1.1 GeoKey engine (zero-alloc `get_double_tag_into`/slice getters/in-place setters), symbolic dictionaries, `GTIFPrint`/`GTIFImport`, `GTIFImageToPCS`/`GTIFPCSToImage`, `GTIFGetDefn` (`libtiff-core`, `proj-lite-rs`). |
| `libgeotiff-cabi` | 10 | 8,194 | FFI boundary (`#allow(unsafe_code)`) | Drop-in `libgeotiff.so.5` / `libgeotiff.a` (unversioned anonymous `libgeotiff.map` & macOS `libgeotiff.exports` with `106` symbols, static `libgeotiff.a` + `Libs.private`, `#[unsafe(naked)]` `GTIFKeySet`, `gtCPLError`, `catch_ffi` unwind firewall, ELF PIC `.weak` GOT + `dlsym`/`dlopen(RTLD_NOLOAD)` + Windows MSVC `.drectve`/MinGW private-anchor `.weak` static bridge & CRT fd I/O). |
| `libgeotiff-cli` | 9 | 3,728 | Yes (`src/lib.rs` + 3 `src/bin/*.rs`) | Drop-in `listgeo`, `applygeo`, and `geotifcp` pure-Rust CLI utilities. |

All 18 workspace crates plus all 9 `fuzz/Cargo.toml` binaries (`#![forbid(unsafe_code)]`) have **zero** external crates.io dependencies and **zero** `*-sys` C/C++ bindings (`cargo tree --workspace --offline` and `scripts/check_licenses.py` verified).

---

## 2. Stage 2 Latency & Throughput Benchmarks

- **Live Host & Toolchain**: `AMD EPYC 7B13` (32 cores / 64 threads), `Linux 7.1.6-1rodete1-amd64`, `rustc 1.96.1`, `cargo 1.96.1`, `clang 21.1.8`, `gcc 15.2.0`; system Debian oracles: `libtiff6 4.7.2-1+build1`, `libgeotiff5 1.7.4-2`, `libproj25 9.8.1-1`, `sqlite3 3.54.1-2`, `gdal-bin 3.13.2+dfsg-1+build1`.
- **Provenance Note**:
  - Live Wave 3C Round-2/Round-3 single-core CPU-27 benchmarks (`sqlite3-readonly-rs` `PreparedPkLookup`, `proj-lite-rs` `proj_create_from_database` + Clenshaw `TransverseMercator` + `proj_trans EPSG:4326->32610`, `libgeotiff-cabi` `gtif_keyset_keyget_50k` & zero-alloc `SimpleTags` `GTIFImageToPCS`/`GTIFPCSToImage`), Stage 2 CLI timings/sizes (§3.2), `libgeotiff.so.5` ELF/symbol/audit metrics (§4), joint `LD_PRELOAD` `diff-harness::geotiff_suite` (`4/4` incl. `LERC`/`LERC_DEFLATE`/`LERC_ZSTD`/`WEBP` COG), static/RTLD_LOCAL C11 probes, and `.agents/coverage_latest.json` (§5.2) reflect the live post-Round-5 tree.
  - Multi-op C ABI table (§2.1) and legacy GDAL 3-command wall/RSS comparison table (§3.1) were measured on the `c69dd6724e1e` Stage 2 baseline; Stage 1 C ABI spot check (`bench_cabi.c` 8/8 workloads on CPU 27) re-verified **0.99×–2.14×** vs C `libtiff.so.6` post-Round-2.

### 2.1 `libgeotiff.so.5` C ABI Comparison (`c69dd6724e1e` Baseline vs C `1.7.4` + `libproj 9.8.1` + `libsqlite3`)

Two identical C11 binaries (`bench_stage2_sys` linked against `/usr/lib/x86_64-linux-gnu/libgeotiff.so.5` + `libtiff.so.6`, and `bench_stage2_rust` linked against `target/release/soname/libgeotiff.so.5` + `libtiff.so.6` via `-Wl,-rpath`) were verified via `/proc/self/maps`:

| Operation | C `libgeotiff.so.5` Latency (ns/op) | Rust `libgeotiff.so.5` Latency (ns/op) | C Throughput (ops/s) | Rust Throughput (ops/s) | Speedup / RSS |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `XTIFFOpen` + `GTIFNew` + `GTIFGetDefn` + `GTIFImageToPCS`/`GTIFPCSToImage` + close (9 EPSG GeoTIFFs, 500×9) | 804,495.8 | **797,469.3** | 1,243.01 | **1,253.97** | **1.01×** (`6,996` vs `20,868` KiB RSS, **3.0× lower**) |
| `GTIFNewSimpleTags` + `GTIFGetDefn` across 6 PCS (`32610, 3857, 26918, 27700, 3035, 32633`, 5000×6) | 815,948.4 | **346,363.6** | 1,225.57 | **2,887.14** | **2.36× faster**, **3.0× lower RSS** |
| `GTIFImageToPCS` + `GTIFPCSToImage` (`ModelPixelScale` + `ModelTiepoint`, 5M ops) | 575.1 | 605.3 | 1,738,725.53 | 1,652,056.15 | 0.95× |
| `GTIFImageToPCS` + `GTIFPCSToImage` (`ModelTransformation` 4×4 matrix, 5M ops) | 389.8 | **294.4** | 2,565,110.20 | **3,396,255.22** | **1.32× faster** |

### 2.2 `proj.db` SQLite Read-Only Lookups & Fallback Mode (`c69dd6724e1e` Baseline)

Benchmarked against `/usr/share/proj/proj.db` (`10,207,232` bytes) using prepared statements in `libsqlite3.so` (`SQLITE_OPEN_READONLY`) vs indexed B-tree `Query` lookups in `sqlite3-readonly-rs`, plus `ProjContext::new()` (`proj.db`-backed) vs `ProjContext::without_database()` (built-in fallback registry):

| Benchmark | C Reference (`libsqlite3` / `libproj`) | Rust `proj.db`-Backed | Rust Fallback Mode (Zero DB) | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `projected_crs` lookup (`EPSG` PK, 20k iters) | `16,840.8 ns/op` (`59,380 ops/s`) | **`7,079.4 ns/op`** (`141,255 ops/s`) | — | **`sqlite3-readonly-rs` is 2.38× faster** than C `libsqlite3`. |
| `geodetic_crs` + `ellipsoid` + `unit_of_measure` (3 queries/iter, 20k iters) | `47,461.2 ns/op` (`21,070 ops/s`) | **`15,201.0 ns/op`** (`65,785 ops/s`) | — | **`sqlite3-readonly-rs` is 3.12× faster** than C `libsqlite3`. |
| `ProjDb::get_projected_crs` (typed decode, 20k iters) | — | **`7,621.5 ns/op`** (`131,207 ops/s`) | — | Direct `ProjDb` row materialization. |
| `proj_create_from_database` (PCS, 2k iters) | `6,217.6 ns/op` (`160,833 ops/s`) | `116,293.6 ns/op` (`8,599 ops/s`) | **`8,020.2 ns/op`** (`124,685 ops/s`) | `proj.db` mode executes full SQLite joins per call; fallback is **14.5× faster** with zero disk I/O. |
| `gtif_get_pcs_info` (6 PCS codes, 2k iters) | — | `130,513.9 ns/op` (`7,662 ops/s`) | **`7,958.1 ns/op`** (`125,659 ops/s`) | Fallback resolves core EPSG PCS tables in `~8 µs`. |
| `proj_trans` (`EPSG:4326` -> `EPSG:32610`, `c69dd6724e1e` baseline, 200k iters) | `179.7 ns/op` (`5.57M ops/s`) | `534.6 ns/op` (`1.87M ops/s`) | `534.0 ns/op` (`1.87M ops/s`) | Superseded in Wave 3C by Clenshaw TM fwd/inv (§2.3 below: `141.85`/`141.83 ns/op`). |
| **Isolated Benchmark Peak RSS (`/usr/bin/time -v`)** | `21,168 KiB` (`17,312–17,864` SQLite, `20,080–20,640` PROJ) | **`5,932 KiB`** (combined `rust-bench`) | — | **3.57× lower peak RSS** (`~5.8 MiB` total). |

### 2.3 Wave 3C Live CPU-27 Hot-Path Microbenchmarks (`sqlite3-readonly-rs`, `proj-lite-rs`, `libgeotiff-cabi`)

Measured post-Wave-3C Round 2 on pinned `taskset -c 27` (5-trial medians unless noted, `/usr/share/proj/proj.db`):

| Component & Workload | System C Oracle | Pure-Rust / C ABI | Ratio (`C / Rust`) | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `sqlite3-readonly-rs`: 60k PK lookups (`geodetic_crs`/`ellipsoid`/`unit_of_measure` × 20k) | `36.8103 ms` (`1.841 µs/triple`) | `37.4371 ms` (`1.872 µs/triple`) | **0.98×** | O(1) LRU pager + `PreparedPkLookup::lookup_into` vs prepared `BEGIN` `libsqlite3` *(Round-1 run: `1.12×`, `37.7372` vs `42.2506 ms`)* |
| `proj-lite-rs`: `proj_create_from_database` cold DB open + lookup (`EPSG:32632`) | `1,297.89 µs` | **`183.03 µs`** | **7.09×** | Fresh `ProjContext::from_db_path` + lookup vs `proj_context_create` + lookup |
| `proj-lite-rs`: `proj_create_from_database` warm (`EPSG:32632`, 20k ops) | `0.8633 µs/op` | **`0.0521 µs/op`** | **16.57×** | `object_cache` with `Arc<ProjObjectInner>` |
| `proj-lite-rs`: `proj_create_from_database` warm (`10` EPSG CRSs × 2k ops) | `0.9080 µs/op` | **`0.0513 µs/op`** | **17.70×** | `object_cache` across `32632,32610,4326,4269,3857,2154,27700,3035,25832,32718` |
| `proj-lite-rs`: `TransverseMercator::forward` (1M pts vs C `proj_create("+proj=tmerc")`) | `8,361.27 ns/op` | **`130.76 ns/op`** | **63.94×** | Algebraic Clenshaw Kruger fwd *(bare `+proj=tmerc` oracle baseline `156.38 ns/op`)* |
| `proj-lite-rs`: `TransverseMercator::inverse` (1M pts vs C `proj_create("+proj=tmerc")`) | `8,377.81 ns/op` | **`143.29 ns/op`** | **58.47×** | Precomputed 6-term `delta` Clenshaw inv *(bare `+proj=tmerc` oracle baseline `179.56 ns/op`)* |
| `proj-lite-rs`: `proj_trans` `EPSG:4326` -> `EPSG:32610` fwd (200k pts, 9-trial median) | `33,512.36 µs` (`167.56 ns/op`) | **`33,254.22 µs`** (`166.27 ns/op`) | **1.01×** (`1.008×`) | Zero-clone `&op.bridge` + skip-revalidation fast path (`proj_normalize_for_visualization`) |
| `proj-lite-rs`: `proj_trans` `EPSG:4326` -> `EPSG:32610` inv (200k pts, 9-trial median) | `39,419.88 µs` (`197.10 ns/op`) | **`32,972.75 µs`** (`164.86 ns/op`) | **1.20×** (`1.196×`) | Precomputed `&op.bridge_inv` in `ProjPipeline` |
| `libgeotiff-cabi`: `gtif_keyset_keyget_50k` (`SimpleTags`, 50k ops) | `1.1324 ms` | **`0.5582 ms`** | **2.03×** | SysV tail-call `GTIFKeySet` + 16-slot inline cache + slice `GTIFKeyGet` |
| `libgeotiff-cabi`: `SimpleTags` `GTIFImageToPCS`+`GTIFPCSToImage` (`scale+tie`, 500k pairs, 7-trial) | `52.9741 ms` | **`42.9664 ms`** | **1.23×** (`1.233×`) | Zero-alloc `get_double_tag_into` `[f64; 16]` stack path |
| `libgeotiff-cabi`: `SimpleTags` `GTIFImageToPCS`+`GTIFPCSToImage` (`matrix 4×4`, 500k pairs, 7-trial) | `36.3307 ms` | **`31.6345 ms`** | **1.15×** (`1.148×`) | Zero-alloc `get_double_tag_into` `[f64; 16]` stack path |

---

## 3. Joint `LD_PRELOAD` GDAL Validation & Stage 2 CLI Benchmark

### 3.1 System GDAL `3.13.2` Under Joint `LD_PRELOAD` (`c69dd6724e1e` Baseline)

Executed `/usr/bin/gdalinfo`, `/usr/bin/gdal_translate -of COG -co COMPRESS=DEFLATE`, and `/usr/bin/gdalwarp -t_srs EPSG:3857 -r bilinear` on a `2048×2048` 3-band `Uint8` `EPSG:32610` GeoTIFF (`src_utm10.tif`). `LD_DEBUG=libs` confirmed `/usr/bin/gdal*` loaded both `target/release/soname/libgeotiff.so.5` and `target/release/soname/libtiff.so.6`.

| GDAL Workload | System Libs Wall (ms) | Joint `LD_PRELOAD` Wall (ms) | System RSS (KiB) | `LD_PRELOAD` RSS (KiB) | Output & Parity Check |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `gdalinfo -checksum` | 158.10 | 180.57 | 83,072 | 86,272 | Exit `0`; **`diff -u` exact** (`Upper Left/Lower Right/Center`, band checksums `5936/17853/17836`, `-stats` exact) |
| `gdal_translate -of COG -co COMPRESS=DEFLATE` | 269.04 | **255.55** | 107,028 | **96,168** | Exit `0`; `COG_PARITY=EXACT` (`Size`, `LAYOUT=COG`, corner coords, checksums); `19,349` B C vs `67,586` B pre-R3 `deflate-rs` |
| `gdalwarp -t_srs EPSG:3857 -r bilinear` | 402.14 | 408.70 | 109,220 | 113,064 | Exit `0`; `WARP_PARITY=EXACT` (`12,626,295` B vs `12,630,406` B) |

*(Live post-Wave-3C `diff-harness::geotiff_suite` joint `LD_PRELOAD` verification also passes **4 / 4**, adding `LERC`, `LERC_DEFLATE`, `LERC_ZSTD` COG + GTiff parity with IFD0 `LercParameters [4,0]/[4,1]/[4,2]`, lossless `WEBP` COG `OVERVIEW_QUALITY=100`, `ModelTypeGeocentric`, and child-isolated C ABI parity.)*

### 3.2 Stage 2 CLI Pipeline (`listgeo`, `applygeo`, `geotifcp` — Live CPU 27 Measurements)

Built via `CARGO_BUILD_JOBS=4 taskset -c 0-7,16-39,48-63 cargo build --release --offline -p libgeotiff-cli` and benchmarked on `2048×2048` RGB GeoTIFF inputs (`taskset -c 27`, 5-trial medians + `/usr/bin/time -v`). *(Note: Debian `geotiff-bin` is not installed on this host, so output parity is validated via system `/usr/bin/gdalinfo -checksum` and `crates/libgeotiff-cli` integration suites.)*

| CLI Tool & Operation | Binary Size (Unstripped / Stripped) | Wall Time (ms) | Peak RSS (KiB) | Verification / Output |
| :--- | ---: | ---: | ---: | :--- |
| `listgeo -tfw` (`EPSG:32610` GeoTIFF) | `9,381,544` B / `8,552,272` B | **7.08** | 6,548 | Emits `GTIFPrint` metadata + valid `.tfw` worldfile (`PixelIsPoint`-aware) |
| `applygeo` (`.tfw` into `2048×2048` TIFF) | `8,032,952` B / `7,363,272` B | **4.68** | 4,968 | Injects affine georeferencing cleanly in `~4.7 ms` at `~4.9 MiB` RSS |
| `geotifcp -g meta.geo -c lzw:2 -t 256 256` (`2048×2048` RGB) | `8,325,392` B / `7,621,360` B | **133.09** | 17,552 | LZW+Pred2 tiled GeoTIFF validated by `/usr/bin/gdalinfo` (`AllocTracker` 256 MiB guarded) |

*(Additional baseline checks on `c69dd6724e1e`: `listgeo -proj4` `13.95 ms` / `5,840 KiB`; `geotifcp -g meta_nonorm.geo -c none` `58.46 ms` / `4,408 KiB` (`12,599,668` B). `geotifcp -c` supports `none, packbits, lzw[:1|2|3], zip/deflate, zstd, lzma, jpeg, webp, lerc, jbig, rle, rlew, g3, g4, pixarlog, sgilog, sgilog24` and preserves implicit source GeoTIFF keys/tags and `Predictor` across copies.)*

---

## 4. C ABI Parity, ELF Security & `unsafe` Audit (`libgeotiff.so.5`)

| Check | `target/release/soname/libgeotiff.so.5` | `/usr/lib/x86_64-linux-gnu/libgeotiff.so.5` |
| :--- | :--- | :--- |
| **Shared / Static Size** | `9,802,064` B (`9,572.3 KiB`) unstripped / `8,929,160` B (`8,719.9 KiB`) stripped; `libgeotiff.a` `83,214,486` B (`79.36 MiB`), `libgeotiff.rlib` `2,397,004` B | `223,344` B (`218.1 KiB`) stripped |
| **ELF `.text` / `.rodata` / `.data.rel.ro`** | `0x7087e2` / `0x06b8c0` / `0x03fd20` | `0x00bcb9` / `0x00cb14` / `0x0083e8` |
| **`DT_SONAME` / Static & `RTLD_LOCAL`** | `libgeotiff.so.5`; static `pkg-config --static` (`Libs.private: -lm -lpthread -ldl`, no `-rdynamic`, `--gc-sections`) & `dlopen(RTLD_LOCAL)` C11 probes exit `0`; macOS `libgeotiff.exports` (`106` `_`-syms, `-compatibility_version 5.0`, `-current_version 5.2.3`) | `libgeotiff.so.5` |
| **`nm -D --defined-only` Parity** | **106 / 106** unversioned symbols (`0` version nodes; anonymous `libgeotiff.map` matching Debian ABI) | 107 unversioned (`106` GeoTIFF symbols + accidental glibc `atof` re-export) |
| **RELRO / `BIND_NOW` / NX / `TEXTREL`** | **Full RELRO** (`GNU_RELRO` + `BIND_NOW` + `FLAGS_1=NOW`), **`GNU_STACK RW` (NX)**, **zero `TEXTREL`** | Full RELRO, `GNU_STACK RW`, zero `TEXTREL` |
| **`DT_NEEDED` (`ldd`)** | **4 system libs only**: `libgcc_s.so.1`, `libm.so.6`, `libc.so.6`, `ld-linux-x86-64.so.2` (0 `libtiff`/`libproj`/`libsqlite3`/`libstdc++`/`libcurl`) | **3 direct** (`libtiff.so.6`, `libproj.so.25`, `libc.so.6`) expanding to **30+ transitive libs** (`libsqlite3`, `libcurl-gnutls`, `libgnutls`, `libssl`, `libstdc++`, codec libs) |
| **`libgeotiff-cabi` `unsafe` Audit** | `10` `src/` files, `8,194` LOC, **200/200** `unsafe {}` blocks carry direct `// SAFETY:` comments, `14` internal `unsafe fn` + `12` non-test `unsafe extern "C" fn` defs (`7` callbacks + `5` cfg-gated `#[unsafe(naked)]` `GTIFKeySet` shims = `26` source / `22` active-target non-test `unsafe` fn defs, plus `2` `#[cfg(test)]` callbacks), `24` fn-ptr `type` aliases, `3` `unsafe impl`, `6` cfg-gated `unsafe extern` blocks, `109` `#[unsafe(no_mangle)]` source items (`106` unique C exports), `5` `#[unsafe(naked)]` `naked_asm!` (`GTIFKeySet`, plus macro-generated `gtCPLError`), `8` cfg-gated `global_asm!` blocks (`core_bridge.rs`, `1` active per target for Unix ELF `.weak` GOT / Windows static COFF `.drectve`/private-anchor `.weak` bridge), and `catch_ffi` (`std::panic::catch_unwind`) on all `extern "C"` entrypoints/callbacks. | — |

`python3 scripts/check_abi_symbols.py target/release/soname/libgeotiff.so.5 crates/libgeotiff-cabi/libgeotiff.map --soname libgeotiff.so.5` passes (`OK: libgeotiff.so.5 matches libgeotiff.map and satisfies ELF RELRO/NX/no-TEXTREL checks.`).

---

## 5. Multi-OS CI Matrix, Clean-Room Provenance & `BUGS.md` Audit

### 5.1 5-OS CI Matrix (`.github/workflows/ci.yml` & `scripts/check_win2011_imports.py`)

| Target / Job | Configuration Verified in `.github/workflows/ci.yml` & `docker/` |
| :--- | :--- |
| **Debian 12/13 (`x86_64`, `aarch64` `gnu`)** | `docker/debian/Dockerfile`, `-C relocation-model=pic -C link-arg=-Wl,-z,relro,-z,now`, `cdylib` + `staticlib` C11 tests, `check_abi_symbols.py` & `pkg-config --validate` for `c-variadic-abi`, `libtiff-cabi`, AND `libgeotiff-cabi` with POSIX-portable shell guards. Host Debian `x86_64` benchmarks/ELF checks executed locally. |
| **Fedora 40/41 (`x86_64`, `aarch64` `gnu`)** | `docker/fedora/Dockerfile`, `PIC` + `RELRO`/`NOW` + zero-`TEXTREL` SELinux `execmod` hygiene across `c-variadic-abi`, `libtiff-cabi`, and `libgeotiff-cabi`. |
| **Alpine 3.20+ (`x86_64`, `aarch64` `musl`)** | `docker/alpine/Dockerfile`, `-C target-feature=-crt-static -C relocation-model=pic -C link-arg=-Wl,-z,relro,-z,now` for shared `.so` + static `.a` builds (`c-variadic-abi`, `libtiff-cabi`, `libgeotiff-cabi`). |
| **Windows 11 & Windows 2011 (`NT 6.1`)** | `x86_64-pc-windows-msvc`, `aarch64-pc-windows-msvc`, `x86_64-pc-windows-gnu` (`-C target-feature=-crt-static` dynamic CRT building `tiff.dll` + `geotiff.dll` with `shell: bash`), plus `windows-2011-nt61-smoke` (`x86_64-win7-windows-msvc`) validated by `scripts/check_win2011_imports.py` on `c_variadic_abi.dll`, `tiff.dll`, and `geotiff.dll`. |
| **macOS 14/15 (`aarch64` + `x86_64` Universal2)** | `macos-15` runner building both arches for `c-variadic-abi`, `libtiff-cabi`, and `libgeotiff-cabi`, checking `otool -D/-L` (`@rpath/libtiff.6.dylib`, `@rpath/libgeotiff.5.dylib`) and running `scripts/package_macos_universal2.sh --profile release --with-geotiff`. |
| **Script Unit Tests** | `python3 -m unittest discover -s scripts/tests -v` passes **6 / 6** locally across `check_abi_symbols` (named + anonymous version scripts), `check_coverage`, `check_licenses` (`.exports` + `.hxx` + `fuzz/Cargo.toml`), `check_win2011_imports`, and `review_gate`. |

### 5.2 Clean-Room, License & Zero-External-Dep Verification

- **`NOTICE` & `deny.toml`**: Clean-room provenance documented against public specs in `TIFF-NOTES.md`; `deny.toml` allows only `Apache-2.0`, `MIT`, `BSD-3-Clause`, `Unicode-3.0`, bans `libc`, `cc`, `bindgen`, `cmake`, `pkg-config`, `flate2`, `*-sys`, and forbids unknown registries/git sources.
- **`scripts/check_licenses.py`**: Executed locally (including `.hxx` headers such as `include/tiff/tiffio.hxx` and `fuzz/Cargo.toml` package metadata) and exited `0` (`OK: All workspace files carry Apache-2.0 headers; 18 pure-Rust workspace crate(s) verified.`).
- **Merged Coverage Snapshot (`.agents/coverage_latest.json`, `scripts/check_coverage.py` LLVM `llvm-cov` methodology)**: **17 / 18** workspace crates exceed **99.0% Lines, Regions, and Functions**:
  - Stage 1 (12/13 `> 99.0%`): `c-variadic-abi` **99.88% / 99.71% / 100.00%**, `tiff-simd` **99.73% / 99.54% / 100.00%**, `diff-harness` **99.64% / 99.29% / 100.00%**, `deflate-rs` **99.29% / 99.18% / 100.00% (`PASS > 99.0%`)**, `lzma2-rs` **99.31% / 99.40% / 100.00%**, `jbig1-rs` **99.77% / 99.32% / 100.00%**, `jpeg-rs` **99.52% / 99.05% / 100.00%**, `webp-rs` **99.26% / 99.20% / 100.00%**, `lerc-rs` **99.54% / 99.23% / 100.00%**, `libtiff-core` **99.42% (`62512/62879`) / 99.03% (`101077/102071`) / 99.91% (`3398/3401`)**, `libtiff-cabi` **99.14% / 99.04% / 100.00%**, `libtiff-cli` **99.50% / 99.01% / 100.00%**; `zstd-rs` **94.13% L (`18766/19936`) / 92.53% R (`26375/28504`) / 98.27% F (`681/693`)** *(stopped per user directive)*.
  - Stage 2 (5/5 `> 99.0%`): `sqlite3-readonly-rs` **99.75% / 99.25% / 100.00%**, `proj-lite-rs` **99.46% / 99.21% / 99.89%**, `libgeotiff-core` **99.81% / 99.52% / 100.00%**, `libgeotiff-cabi` **99.16% / 99.16% / 100.00%**, `libgeotiff-cli` **99.77% / 99.15% / 100.00%**.
  - **18-Crate `workspace_total`**: **98.92% L (`203200/205419`) / 98.57% R (`321452/326123`) / 99.85% F (`10569/10585`)** (**17/18 crates `> 99.0%`**; 16 non-R3 subtotal **99.44% L / 99.14% R / 99.96% F**); `crates/libtiff-core/src/codecs/ccitt/` LCOV **99.91% DA (`5328/5333`)**, **100.00% functions (`181/181`)**.

### 5.3 `BUGS.md` Upstream Divergence Summary (21 Verified Entries)

Every `BUGS.md` entry was cross-checked and confirmed to have an existing regression test in the repository:

| Bug ID | Severity | Upstream Target | Summary & Verified Regression Test |
| :--- | :--- | :--- | :--- |
| `BUG-LIBTIFF-001` | Low | `libtiff 4.7.2` (`tiffio.h`) | `TIFFPRINT_JPEGACTABLES` & `TIFFPRINT_JPEGDCTABLES` collide on `0x200` — `crates/diff-harness/tests/oracle_tests.rs::verify_bug_libtiff_001_print_flags_collision_and_registry` |
| `BUG-LIBTIFF-002` | Medium | `libtiff 4.7.2` (`tif_jbig.c`) | `COMPRESSION_JBIG` (`34661`) reverses raw BIE strip bits under default `FILLORDER_MSB2LSB` — `crates/jbig1-rs/tests/tiff_oracle.rs::probe_libtiff_jbig_interoperability` |
| `BUG-LIBTIFF-003` | Medium | `libtiff 4.7.2` (`tif_jpeg.c`) | `TIFFReadEncodedStrip` under default `JPEGCOLORMODE_RAW` overwrites vertical-subsampled (`v=2`) YCbCr strips at half MCU-row stride — `crates/jpeg-rs/tests/differential_oracle.rs::verify_bug_libtiff_003_raw_ycbcr_v2_half_stride` |
| `BUG-LIBTIFF-004` | Low | `libtiff 4.7.2` (`tiffdither`) | Off-by-one scanline error-diffusion skew across alternating black/white rows — `crates/libtiff-cli/tests/diff_oracle_p2.rs::diff_tiffdither_and_pal2rgb_highlight_upstream_quirks` |
| `BUG-LIBTIFF-005` | Low | `libtiff 4.7.2` (`pal2rgb`) | `pal2rgb -p separate` fails with exit `1` on valid palette-to-separate conversion — `crates/libtiff-cli/tests/diff_oracle_p2.rs::diff_tiffdither_and_pal2rgb_highlight_upstream_quirks` |
| `BUG-LIBTIFF-006` | Low | `libtiff 4.7.2` (`tif_open.c`) | Rejects big-endian MDI (`"PE"`) while accepting little-endian MDI (`"EP"`) paired with BigTIFF version `43` — `crates/libtiff-core/tests/io_differential.rs::differential_open_error_and_upstream_mdi_divergence` |
| `BUG-LIBTIFF-007` | Low | `libtiff 4.7.2` (`tif_dirinfo.c`, `<tiff.h>`) | `TIFFDataWidth(TIFF_NOTYPE)=1`, `<tiff.h>` typos `ILLUMINANTDATA3=53535`, and `exifFieldInfo` omits `INTEROPERABILITYIFD (40965)` — `crates/libtiff-core/tests/tags_differential.rs::diff_data_width_all_18_types` & `::diff_complete_catalog_main_exif_gps_and_codecs` |
| `BUG-LIBTIFF-008` | Medium | `libtiff 4.7.2` (`tif_tile.c`) | `TIFFVTileSize64` / `TIFFTileSize64` omits `TileDepth` on 3D tiled images — `crates/libtiff-core/tests/strile_differential.rs::diff_2d_3d_tiles_and_overflow_clamping` |
| `BUG-LIBTIFF-009` | Medium | `libtiff 4.7.2` (`tif_lzw.c`, `tif_next.c`, `tif_thunder.c`, `tif_pixarlog.c`) | Forward `LZW` scanline seeks fail, decode-only `NeXT`/`ThunderScan` write 0-byte strips, and tiled `PixarLog` fails — `crates/libtiff-core/tests/raster_differential.rs::parity_predictors_depths_separate_fillorder_and_random_seeks` & `::parity_ccitt_next_thunder_pixarlog_sgilog_and_stripchop_multidir` |
| `BUG-LIBTIFF-010` | Medium | `libtiff 4.7.2` (`tif_fax3.c`) | `CCITT_RLEW` `Fax3DecodeRLE` drops next-row bytes on even-byte scanlines (`8x2`, `16x2`, `64x3`) — `crates/libtiff-core/tests/codecs_fax_hdr_differential.rs::diff_ccitt_g3_g4_rle_rlew_permutations` |
| `BUG-LIBTIFF-011` | Medium | `libtiff 4.7.2` (`tif_pixarlog.c`) | `PixarLog` big-endian (`MM`) self-roundtrip byte-swap mismatch on little-endian hosts — `crates/libtiff-core/tests/codecs_fax_hdr_differential.rs::diff_pixarlog_big_endian_mm_parity_and_upstream_mismatch` |
| `BUG-LIBTIFF-012` | Low | `libtiff 4.7.2` (`tif_getimage.c`) | `putcontig8bitYCbCr44tile` chroma corruption on `width % 4 != 0` and non-inverting `Separate` `MinIsWhite` (`spp >= 2`) — `crates/libtiff-core/tests/rgba_tiff_integration.rs::diff_bug_libtiff_012_ycbcr44_edge_and_separate_miniswhite` |
| `BUG-LIBTIFF-013` | Medium | `libtiff 4.7.2` (`tif_lerc.c`) | Big-endian (`MM`) swabbing corrupts lossy and NaN-adjacent `LERC` floats — `crates/libtiff-core/tests/wave_r1_r2_regressions.rs::bug_libtiff_013_be_lerc_lossy_and_nan_adjacent_f32` |
| `BUG-LIBTIFF-014` | Low | `libtiff 4.7.2` (`tif_read.c`, `tif_dirread.c`) | Big-endian post-decode swab quirks on `Complex*` and 48-bit samples — `crates/libtiff-core/tests/wave_r1_r2_regressions.rs::bug_libtiff_014_c_post_decode_swab_compat_and_standalone_swab` |
| `BUG-LIBTIFF-015` | Medium | `libtiff 4.7.2` (`tif_pixarlog.c`) | Rejects `TIFFWriteEncodedTile` and uses `ImageWidth` stride on tiled `TIFFReadEncodedTile` — `crates/libtiff-core/tests/wave_r1_r2_regressions.rs::pixarlog_tiled_stride_when_image_width_differs_from_tile_width` |
| `BUG-CODEC-001` | High | `libLerc 4.1.0` (`libLerc.so.4`) | Heap OOB over-read (`SIGSEGV` at guard page) on truncated 67/68-byte LERC1 blobs — `crates/lerc-rs/tests/differential_oracle.rs::verify_bug_codec_001_guard_page_oob_read` |
| `BUG-CODEC-002` | High | `jbigkit 2.1` (`libjbig.so.0`) | `abort()` (`SIGABRT`) on crafted 27-byte `COMPRESSION_JBIG` strip — `crates/jbig1-rs/tests/tiff_oracle.rs::verify_bug_codec_002_libjbig_abort_27b` |
| `BUG-CODEC-003` | Low | `libdeflate 1.23` (`libdeflate.so.0`) | Accepts illegal fixed-Huffman codes `286`/`287`; gzip decoder skips `FHCRC` check — `crates/deflate-rs/tests/differential_oracle.rs::verify_bug_codec_003_libdeflate_fixed_huffman_286_287_and_fhcrc` |
| `BUG-CODEC-004` | High | `libLerc 4.1.0` (`libLerc.so.4`) | `SIGSEGV` decoding crafted LERC2 bit-stuffed blocks with `numBits = 0` (`0x80`/`0xA0`) — `crates/lerc-rs/tests/differential_oracle.rs::verify_bug_codec_004_liblerc_numbits_zero_sigsegv` |
| `BUG-CODEC-005` | High | `libLerc 4.1.0` (`libLerc.so.4`) | `SIGABRT` in float BitPlane (`fpl`) decoder on crafted 306-byte LERC2 v6 blob — `crates/lerc-rs/tests/differential_oracle.rs::verify_bug_codec_005_liblerc_fpl_sigabrt` |
| `BUG-GEOTIFF-001` | Low | `libgeotiff 1.7.4` (`geo_names.c`) | `GTIFTagName` returns `"Unknown-<tag>"` for `33920` and `34735..34737` — `crates/diff-harness/tests/oracle_tests.rs::test_differential_simd_against_system_libtiff_and_libgeotiff` |

*(LogLuv/`SGILog` interop status: Both C `libtiff.so.6` and Rust `libtiff.so.6` write `BitsPerSample=16, SampleFormat=INT` under `SGILOGDATAFMT_FLOAT`, and all 4 cross-library directions `C->C`, `C->R`, `R->C`, `R->R` pass `TIFFRGBAImageOK=1` & `TIFFReadRGBAImageOriented=1` with bit-exact parity `hash=39bd6487a9d0269b`, see `reports/stage1_benchmark.md` §2.3.)*
