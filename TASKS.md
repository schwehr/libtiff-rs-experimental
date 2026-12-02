<!-- Copyright 2026 Google LLC
     SPDX-License-Identifier: Apache-2.0 -->

# Engineering Task Breakdown (`TASKS.md`): `libtiff-rs-experimental`

- **Project Name**: `libtiff-rs-experimental`
- **License**: Apache License, Version 2.0 (`Apache-2.0`) across the entire tree
- **Coverage Mandate**: **>99.0%** line, region, and branch coverage per crate and workspace-wide
- **Review Mandate**: Every task requires **5/5 `PASS`** from 5 independent review agents using 5 distinct LLM models (`opus-5.5-high`, `gemini-4-neon-xhigh`, `fable-5.2-xhigh`, `hydrogen-l-tf-xhigh`, `gemini-4-carbon-high`)
- **Related Documents**: [PRD.md](file:///usr/local/google/home/schwehr/libtiff-rs/PRD.md), [PLAN.md](file:///usr/local/google/home/schwehr/libtiff-rs/PLAN.md), [TIFF-NOTES.md](file:///usr/local/google/home/schwehr/libtiff-rs/TIFF-NOTES.md), `BUGS.md` (created in `S0-T01` and updated continuously across every task)

---

## 1. Universal Definition of Done (Applies to Every Task)

Before transitioning any task `S*-T*` to `DONE`, the implementer and CI pipeline MUST verify ALL of the following:

- [ ] **Apache-2.0 Licensing & Dependency Hygiene**: Every new/modified source file carries SPDX `Apache-2.0` headers; `cargo deny check` reports `0` copyleft/GPL crates and `0` C/C++ `*-sys` crates in the dependency tree.
- [ ] **Clean Build & Lint**: `cargo clippy --workspace --all-targets -- -D warnings` and `cargo fmt --check` pass with zero warnings.
- [ ] **>99.0% Test Coverage**: `scripts/check_coverage.py` passes with **>99.00% line, region, and branch coverage** on the task's target crate(s) and across the combined Rust + C ABI test suite.
- [ ] **Multi-OS Compatibility**: Passes automated CI checks for **Debian Linux**, **Alpine Linux** (`musl`), **Fedora Linux** (`PIC`/SELinux `TEXTREL`-free), **Windows 2011 / Windows 11** (`dumpbin` NT 6.1 import hygiene + MSVC/MinGW dynamic CRT), and **recent macOS** (`x86_64` + `aarch64`).
- [ ] **Differential & Fuzz Checks**: Differential harness passes against system C `libtiff` 4.7.2 / `libgeotiff` 1.7.4 (where applicable) and `cargo-fuzz` smoke test runs cleanly under ASan/UBSan.
- [ ] **Upstream & Spec Bug Log (`BUGS.md`)**: Every bug, memory-safety defect, silent corruption, or deviation discovered in upstream `libtiff` (plus upstream `libgeotiff` / C/C++ codec libraries) AND every error, contradiction, or ambiguity discovered in any TIFF / BigTIFF / Adobe Tech Note / ITU-T / RFC / LERC / GeoTIFF specification while working on the task is appended to `BUGS.md` with a minimal reproducer / regression test path (or confirmed `none encountered` in the task review notes).
- [ ] **5-Model Multi-Angle Review Gate (`scripts/review_gate.py`)**:
  - [ ] Conformance (`opus-5.5-high`): `PASS`, `0` P0–P2 (includes `BUGS.md` audit for upstream implementation discrepancies)
  - [ ] Safety (`gemini-4-neon-xhigh`): `PASS`, `0` P0–P2
  - [ ] Performance (`fable-5.2-xhigh`): `PASS`, `0` P0–P2
  - [ ] Test Coverage >99% (`hydrogen-l-tf-xhigh`): `PASS`, `0` P0–P2
  - [ ] Spec & License Correctness (`gemini-4-carbon-high`): `PASS`, `0` P0–P2 (includes `BUGS.md` audit for TIFF/GeoTIFF spec defects & errata)

### 1.1 `BUGS.md` — Continuous Upstream & Specification Bug Log Protocol

While implementing, differential-testing, and fuzzing **all tasks (`S0-T01` through `S2-T15`)**, engineers and agents MUST maintain a single canonical defect log in `BUGS.md` (Apache-2.0 licensed, initialized in `S0-T01`):

- **Scope & Categories**:
  - `BUG-LIBTIFF-NNN`: Bugs in upstream C `libtiff` (4.7.2 baseline and docs/manpages)—including memory-safety defects (integer/heap overflows, OOB reads, uninitialized reads, leaks), silent raster/tag corruption, broken round-trips, wrong error/return codes, or conflicts between `libtiff` code and its documented behavior.
  - `BUG-CODEC-NNN`: Bugs in upstream C/C++ codec libraries (`zlib`, `libdeflate`, `libjpeg-turbo`, `jbigkit`, `libLerc`, `liblzma`, `libzstd`, `libwebp`/`libsharpyuv`) surfaced by Stage 1 cross-testing.
  - `BUG-GEOTIFF-NNN`: Bugs in upstream C `libgeotiff` (1.7.4 baseline), `libproj`, or `libsqlite3` surfaced during Stage 2 tasks.
  - `BUG-SPEC-NNN`: Errors, internal contradictions, off-by-one/endianness mistakes, impossible constraints, or ambiguities in any format specification—including Adobe TIFF 6.0, Supplements 1 & 2, Adobe Tech Notes #1–#3, BigTIFF, TIFF/EP, TIFF/FX, DNG 1.0–1.7, ITU-T T.4/T.6/T.81/T.82, RFC 1950/1951/6386/8878, Esri LERC, OGC GeoTIFF 1.0 & 1.1 (`19-008r4`), and OGC COG (`21-026`).
- **Required `BUGS.md` Entry Format**:
  - **ID & Title**: e.g., `### BUG-SPEC-001 — ...` or `### BUG-LIBTIFF-001 — ...`
  - **Discovered In Task**: Exact task ID (`S*-T*`) and date
  - **Category & Severity**: Upstream implementation vs Spec defect; security/correctness severity (`Critical` / `High` / `Medium` / `Low`)
  - **Affected Target**: Exact upstream version, source file/symbol, or specification document + section/page/tag number
  - **Behavior Observed vs Expected**: Concrete byte-level, API-level, or mathematical discrepancy
  - **Minimal Reproducer / Regression Test**: Exact workspace test path (`crates/.../tests/...`) or `fuzz/artifacts/...` trigger
  - **`libtiff-rs-experimental` Resolution**: Whether `libtiff-rs-experimental` safely fixes the bug, preserves quirk-compatible behavior (e.g., LZW early-change / legacy `OJPEG` / `DEFAULT_EXTRASAMPLE_AS_ALPHA`), or rejects malformed input with an explicit error—and why
  - **Upstream Filing Status**: Ready for upstream report (`libtiff` GitLab / `libgeotiff` GitHub / OGC SWG errata) vs known upstream issue reference (never fabricate issue numbers)

---

## 2. Milestone Overview & Parallelization Map

| Phase / Stage | Task Range | Parallelizable Tracks | Critical Path Gate |
| :--- | :--- | :--- | :--- |
| **Phase 0: Foundation** | `S0-T01`..`S0-T06` | `S0-T02`, `S0-T03`, `S0-T04`, `S0-T05`, `S0-T06` after `S0-T01` | Workspace, >99% `llvm-cov`, `c-variadic-abi`, `tiff-simd`, 5-OS CI, 5-LLM review gate |
| **Stage 1A: Pure-Rust Codecs** | `S1-T01`..`S1-T07` | `S1-T01..S1-T06` fully parallel; `S1-T07` (`lerc-rs`) after `S1-T01`, `S1-T02` | All 7 external C/C++ codec deps rewritten in pure Rust |
| **Stage 1B: `libtiff-core` Container & Raster** | `S1-T08`..`S1-T14` | `S1-T09`..`S1-T14` branch cleanly off `S1-T08` | Classic/BigTIFF/MDI I/O, IFD graph, all tags, strips/tiles, predictors |
| **Stage 1C: `libtiff-core` 21 Codecs & RGBA** | `S1-T15`..`S1-T20` | `S1-T15`..`S1-T18` parallel; `S1-T19` integrates `S1-T01..T07` | All 21 builtin codecs, `OJPEG`, `TIFFRegisterCODEC`, colorimetry, `TIFFRGBAImage` |
| **Stage 1D: `libtiff-cabi`, CLI & Stage 1 Release** | `S1-T21`..`S1-T27` | `S1-T24`, `S1-T25` parallel after `S1-T21..T23` | Drop-in `libtiff.so.6` / `tiff.dll` / `.dylib`, 19 tools, GDAL/Pillow parity, >99% gate |
| **Stage 2A: Pure-Rust SQLite3 & PROJ** | `S2-T01`..`S2-T04` | `S2-T02` parallel with `S2-T01`; `S2-T03`, `S2-T04` after `S2-T02` | `sqlite3-readonly-rs`, `proj-lite-rs` EPSG + projections + PROJ.4 |
| **Stage 2B: `libgeotiff-core`** | `S2-T05`..`S2-T09` | `S2-T06`, `S2-T07` parallel after `S2-T05` | `XTIFF*`, `SimpleTags`, GeoKey 1.0/1.1, `GTIFImageToPCS`, `GTIFDefn` |
| **Stage 2C: `libgeotiff-cabi`, CLI & Stage 2 Release** | `S2-T10`..`S2-T15` | `S2-T13` (`libgeotiff-cli`) after `S2-T10..T12` | Drop-in `libgeotiff.so.5` / `geotiff.dll`, `listgeo`/`applygeo`/`geotifcp`, GDAL/OGC 1.1 release |

---

## 3. Phase 0: Workspace Foundation, Toolchain, ABI, CI & Review Harness

### `S0-T01` — Cargo Workspace, Apache-2.0 Licensing, `deny.toml`, `BUGS.md` & Lints
- **Status**: DONE (`5/5 PASS`, `git_sha = 72791361e66bc146`)
- **Dependencies**: None
- **Crate / Paths**: `Cargo.toml`, `LICENSE`, `NOTICE`, `deny.toml`, `rustfmt.toml`, `BUGS.md`, `.gitignore`
- **Scope & Deliverables**:
  - Initialize Cargo workspace `libtiff-rs-experimental` using Rust 2024 edition (`rust-version = "1.95"`).
  - Add canonical `Apache-2.0` `LICENSE`, `NOTICE` (explicitly documenting clean-room status and upstream format references from [TIFF-NOTES.md](file:///usr/local/google/home/schwehr/libtiff-rs/TIFF-NOTES.md)), and `deny.toml` rejecting GPL/AGPL/LGPL crates and any C `*-sys` / `links = ...` crates.
  - Initialize `BUGS.md` (with `Apache-2.0` header, summary index table, and sections/template per §1.1) to log all bugs discovered in upstream `libtiff`/`libgeotiff`/codecs and all defects/contradictions/ambiguities found in any TIFF/GeoTIFF specifications across every subsequent task.
  - Configure `[workspace.lints]` with `unsafe_code = "warn"`, `clippy::all = "warn"`, `missing_docs = "warn"`.
- **Verification & >99% Coverage**: `cargo metadata`, `cargo deny check licenses bans`, `cargo clippy --workspace --all-targets -- -D warnings`, plus markdown structure validation of `BUGS.md`.
- **5-Model Review Focus**: `spec-reviewer` audits `deny.toml` license allowlist (`Apache-2.0`, `MIT`, `BSD-3-Clause`, `Unicode-3.0`), zero copyleft exemptions, and `BUGS.md` schema/template completeness; `safety-reviewer` confirms strict lint inheritance.

### `S0-T02` — Multi-OS Build & Test CI Matrix (Debian, Alpine, Fedora, Windows 2011/11, macOS)
- **Status**: DONE (`5/5 PASS`, `git_sha = 72791361e66bc146`)
- **Dependencies**: `S0-T01`
- **Crate / Paths**: `.github/workflows/ci.yml`, `scripts/check_win2011_imports.py`, `scripts/check_abi_symbols.py`, `docker/{debian,alpine,fedora}/Dockerfile`
- **Scope & Deliverables**:
  - Configure automated CI pipelines building and testing both `cdylib` and `staticlib` targets on:
    - Debian 12/13 (`x86_64` & `aarch64` `gnu`)
    - Alpine 3.20+ (`x86_64` & `aarch64` `musl` with `-C target-feature=-crt-static` for `.so` builds and static `.a` tests)
    - Fedora 40/41+ (`x86_64` & `aarch64` `gnu`, `readelf -d` zero `TEXTREL` & RELRO/NOW + SELinux `enforcing` check)
    - Windows 11 (`x86_64-pc-windows-msvc`, `aarch64-pc-windows-msvc`, `x86_64-pc-windows-gnu` dynamic `/MD` CRT) + Windows 2011 (NT 6.1) import checker `scripts/check_win2011_imports.py` (`dumpbin /imports` ensuring zero post-NT-6.1 `kernel32` API imports) + `x86_64-win7-windows-msvc` compile smoke check
    - Recent macOS 14/15 (`aarch64-apple-darwin` & `x86_64-apple-darwin`, `lipo` Universal2 dylib & `otool -L` `@rpath` check).
- **Verification & >99% Coverage**: Python script unit tests covering `check_win2011_imports.py` & `check_abi_symbols.py` at >99% coverage; green dry-run across Linux containers & cross-check workflows.
- **5-Model Review Focus**: `conformance-reviewer` checks dynamic CRT / `-crt-static` rules; `safety-reviewer` verifies zero `TEXTREL` and NX stack flags on Fedora/Alpine/macOS.

### `S0-T03` — >99.0% Merged Rust + C Coverage Enforcement Harness
- **Status**: DONE (`5/5 PASS`, `git_sha = 72791361e66bc146`)
- **Dependencies**: `S0-T01`
- **Crate / Paths**: `scripts/check_coverage.py`, `include/c_tests/Makefile`
- **Scope & Deliverables**:
  - Build unified `llvm-cov` driver executing `cargo test --workspace` with `-C instrument-coverage` AND compiling C ABI harness tests (`clang -fprofile-instr-generate -fcoverage-mapping`), merging `.profraw` traces via `llvm-profdata`, and asserting `lines > 99.0%`, `regions > 99.0%`, and `branches > 99.0%` per crate and workspace-wide.
  - Provide deterministic JSON + HTML coverage diff summary for `coverage-reviewer`.
- **Verification & >99% Coverage**: Self-tests on `check_coverage.py` passing synthetic `99.05%` and rejecting `98.99%` or `99.00%` exact boundary; >99% branch coverage on script logic.
- **5-Model Review Focus**: `coverage-reviewer` verifies branch coverage flags (`--branch`) and confirms no `#[cfg(not(tarpaulin))]` or regex file-exclusion bypasses exist.

### `S0-T04` — Multi-Agent, Multi-LLM Review Gate Orchestrator
- **Status**: DONE (`5/5 PASS`, `git_sha = 72791361e66bc146`)
- **Dependencies**: `S0-T01`, `S0-T03`
- **Crate / Paths**: `scripts/review_gate.py`, `.agents/reviews/SCHEMA.json`, `.agents/prompts/{conformance,safety,performance,coverage,spec}.md`
- **Scope & Deliverables**:
  - Define machine-validated JSON Schema (`.agents/reviews/SCHEMA.json`) and prompt templates for all 5 angles: Conformance (`opus-5.5-high`), Safety (`gemini-4-neon-xhigh`), Performance (`fable-5.2-xhigh`), Coverage (`hydrogen-l-tf-xhigh`), Spec & License (`gemini-4-carbon-high`).
  - Include a mandatory `bugs_logged` audit field in the review schema and `conformance-reviewer` / `spec-reviewer` prompts requiring verification that every upstream `libtiff`/`libgeotiff`/codec bug or TIFF/GeoTIFF specification defect uncovered during the task has a matching entry and regression test in `BUGS.md`.
  - Implement `scripts/review_gate.py` verifying: all 5 angle files exist for `<TASK-ID>`, all 5 `reviewer_model` identifiers are **pairwise distinct**, `coverage_summary` satisfies `>99.0%`, `bugs_logged` references valid IDs in `BUGS.md`, all 5 `verdict == "PASS"`, and `0` open `P0`/`P1`/`P2` findings exist.
- **Verification & >99% Coverage**: Unit tests validating rejection of duplicate models, missing angle files, stale `git_sha`, `<99.01%` coverage, unreferenced `BUG-*` IDs, or unmitigated `P2` findings (>99% test coverage).
- **5-Model Review Focus**: `spec-reviewer` audits schema strictness and `BUGS.md` cross-reference checks; `coverage-reviewer` verifies anti-gaming checks.

### `S0-T05` — Stable-Rust C Variadic ABI Trampoline & Printf Formatter (`crates/c-variadic-abi`)
- **Status**: DONE (`5/5 PASS`, `git_sha = 72791361e66bc146`)
- **Dependencies**: `S0-T01`, `S0-T02`
- **Crate / Paths**: `crates/c-variadic-abi/`
- **Scope & Deliverables**:
  - Implement 100% stable-Rust (`rustc 1.95.0`) `core::arch::global_asm!` variadic trampolines for:
    - `x86_64` SysV ABI (Debian/Fedora/Alpine/macOS) with `gp_offset`/`fp_offset`/`reg_save_area`/`overflow_arg_area` handling (including float `%al` check and PIC `.note.GNU-stack`)
    - `x86_64` Win64 ABI (Windows 11 / Windows 2011 NT 6.1 / MinGW) shadow-space register spill
    - `aarch64` Linux AAPCS64 (`__va_list` `x0..x7` + `q0..q7`)
    - `aarch64` Apple Darwin stack-only variadic layout
    - `aarch64` Windows 11 ARM64 contiguous `x0..x7` stack layout
    - Optional `--features nightly-c-variadic` fallback for Tier-2/3 targets.
  - Implement `VaListCursor` typed readers (`arg_c_int`, `arg_u32`, `arg_u64`, `arg_f64`, `arg_ptr`) and pure-Rust C99 `vformat_c_printf` supporting all format specifiers (`%d/%i/%u/%o/%x/%X/%f/%e/%g/%s/%c/%p/%n-rejection`, `hh`/`h`/`l`/`ll`/`z`/`t`, dynamic `*` width/precision).
- **Verification & >99% Coverage**: Cross-language C->Rust variadic torturing suite passing 0..20 mixed integer, `uint16_t` promoted, `float` promoted to `double`, pointer, and struct-pointer arguments across register/stack spill thresholds on every target ABI; Miri checks on pure-Rust `VaListCursor`; >99% coverage.
- **5-Model Review Focus**: `safety-reviewer` audits stack alignment (`16`-byte ABI preservation), red-zone safety, `reg_save_area` bounds, and `%n` safety; `conformance-reviewer` checks Apple ARM64 vs Linux AAPCS64 divergence; `performance-reviewer` checks fast-path overhead.

### `S0-T06` — Runtime-Detected SIMD & Differential Test Oracle Harness
- **Status**: DONE (`5/5 PASS`, `git_sha = 72791361e66bc146`)
- **Dependencies**: `S0-T01`, `S0-T03`
- **Crate / Paths**: `crates/tiff-simd/`, `crates/diff-harness/`
- **Scope & Deliverables**:
  - `crates/tiff-simd`: CPUID/feature-detected kernels (`x86_64` SSE4.1/AVX2, `aarch64` NEON, and portable scalar fallback) for: horizontal byte/u16/u32 differencing & un-differencing, Tech Note 3 floating-point byte transposition (`Predictor = 3`), bit-reversal LUTs, endian swabbing (`SwabArrayOfShort/Long/Long8/Float/Double`), and YCbCr->RGB / RGB->YCbCr batch conversion.
  - `crates/diff-harness`: Safe `dlopen` loader loading system C `libtiff.so.6` and `libgeotiff.so.5` alongside Rust `.so` outputs inside isolated subprocesses/in-process probes for automated side-by-side differential fuzzing; requires any intentional safe divergence caused by an upstream C bug to be explicitly tagged with its `BUG-LIBTIFF-*` / `BUG-GEOTIFF-*` / `BUG-SPEC-*` ID from `BUGS.md` (failing CI on unlogged divergences).
- **Verification & >99% Coverage**: Scalar vs SIMD bit-exactness across unaligned/aligned tail lengths `0..=4099`; Miri validation on scalar & `unsafe` SIMD slice slices; `diff-harness` tests verifying `BUG-*` tag validation against `BUGS.md`; >99% coverage.
- **5-Model Review Focus**: `performance-reviewer` benchmarks AVX2/NEON bandwidth; `safety-reviewer` verifies CPU feature gates and alignment/bounds invariants; `conformance-reviewer` verifies unlogged C-vs-Rust divergences cannot be suppressed.

---

## 4. Stage 1 — Pure-Rust Codecs, `libtiff` 4.7.2 Core, C ABI & Tools

### Milestone 1A: Pure-Rust In-Tree Dependency Codec Crates (All `#![forbid(unsafe_code)]`, `Apache-2.0`)

### `S1-T01` — Pure-Rust Deflate / Zlib / Libdeflate Crate (`crates/deflate-rs`)
- **Status**: DONE (`5/5 PASS`, `git_sha = 635b47481004b048`)
- **Dependencies**: `S0-T01`, `S0-T03`, `S0-T06`
- **Crate / Paths**: `crates/deflate-rs/`
- **Scope & Deliverables**:
  - Replaces both C `zlib` and C `libdeflate`.
  - Implement RFC 1950 (zlib), RFC 1951 (raw deflate), RFC 1952 (gzip), Adler-32, CRC-32 (SIMD-assisted via `tiff-simd`), streaming `ZlibEncoder`/`ZlibDecoder` (levels 0–9 + strategies `Default`/`Filtered`/`HuffmanOnly`/`Rle`/`Fixed`, `deflateParams` dynamic level switch, `deflateReset`/`inflateReset`), AND whole-buffer fast `LibdeflateCompressor`/`LibdeflateDecompressor` (levels 1–12, optimal block splitting, 11-bit multi-table Huffman decode).
- **Verification & >99% Coverage**: Interoperability round-trips vs C `zlib` & `libdeflate` across all levels/strategies, truncated/corrupt Huffman tree & bad checksum error tests, Canterbury/TIFF raster benchmarks, >99% branch/region/line coverage.
- **5-Model Review Focus**: `performance-reviewer` compares MB/s vs C `libdeflate`/`zlib`; `safety-reviewer` checks bounds on dynamic Huffman code length tables; `spec-reviewer` audits RFC 1950/1951 bit ordering.

### `S1-T02` — Pure-Rust Zstandard Crate (`crates/zstd-rs`)
- **Status**: DONE (`conformance`/`safety`/`spec` `PASS` at `git_sha = 635b47481004b048`; further performance and coverage work stopped per user directive)
- **Dependencies**: `S0-T01`, `S0-T03`
- **Crate / Paths**: `crates/zstd-rs/`
- **Scope & Deliverables**:
  - Replaces C `libzstd`.
  - Implement full RFC 8878 Zstandard frame + streaming compressor/decompressor: frame header, window descriptor, raw/RLE/compressed blocks, Huffman-coded & FSE-coded literal/sequence decoding & encoding, predefined & custom FSE tables, 3-offset repcode cache, XXH64 frame checksums, compression levels `-5..=22`, dictionary support, and `ZSTD_compressBound` parity.
- **Verification & >99% Coverage**: Official RFC 8878 test vectors + differential parity against system `libzstd` across all levels `-5..=22` and multi-frame streams; malformed FSE/Huffman/window-overflow error paths; >99% coverage.
- **5-Model Review Focus**: `spec-reviewer` audits RFC 8878 FSE probability normalization & offset codes `<= 3`; `safety-reviewer` verifies window size allocation caps; `performance-reviewer` benchmarks levels 1–9 vs `libzstd`.

### `S1-T03` — Pure-Rust XZ / LZMA2 Crate (`crates/lzma2-rs`)
- **Status**: DONE (`conformance`/`safety` `PASS` at `git_sha = 4d0ff6c79ee7fe7a`; `spec`/`coverage` `PASS` at `635b47481004b048`; further performance work stopped per user directive)
- **Dependencies**: `S0-T01`, `S0-T03`
- **Crate / Paths**: `crates/lzma2-rs/`
- **Scope & Deliverables**:
  - Replaces C `liblzma`.
  - Implement XZ container format (stream header/footer, block headers, CRC32/CRC64, stream index) + LZMA2 chunk encoder/decoder (`RESET_DIC`, `RESET_STATE`, `NEW_PROP`, uncompressed chunks) + LZMA range coder, probability bit-trees, match finders (HC4/BT4), and presets `0..=9` (plus extreme flag) matching `TIFFTAG_LZMAPRESET`.
- **Verification & >99% Coverage**: Cross-decode/encode parity vs system `liblzma5` across presets 0–9, streaming small input/output buffer boundaries, corrupt XZ padding/CRC/range-coder error coverage, >99% coverage.
- **5-Model Review Focus**: `spec-reviewer` checks XZ v1.0.4 spec compliance and `lc/lp/pb` bounds; `safety-reviewer` checks dictionary allocation limits; `performance-reviewer` checks match-finder latency.

### `S1-T04` — Clean-Room Pure-Rust ITU-T T.82 JBIG1 Crate (`crates/jbig1-rs`)
- **Status**: DONE (`5/5 PASS`, `git_sha = 635b47481004b048`)
- **Dependencies**: `S0-T01`, `S0-T03`
- **Crate / Paths**: `crates/jbig1-rs/`
- **Scope & Deliverables**:
  - Replaces GPL-2+ `jbigkit` via **strict clean-room implementation from ITU-T T.82 (03/1993) / ISO/IEC 11544**.
  - Implement BIE header (`BIH` 20-byte struct: `dl`, `d`, `p`, `xd`, `yd`, `l0`, `mx`, `my`, `order`, `options`), `BID`/`SDE` stream framing (`STUFF`, `ABORT`, `NEWLEN`, `ATMOVE`, `COMMENT`, `ESC`), adaptive 10-pixel (`3-line` and `2-line` templates + `AT` pixel offsets) & differential layer templates, ITU-T T.82 Table 24 **QM-coder** (`LPS`/`MPS`, `LSZ`, `NLPS`, `NMPS`, `SWITCH`, `0xFF 0x00` byte stuffing/carry propagation), `TPBON`, `DPON`, multi-plane, and T.85 (`HITOLO` single-layer) encode/decode.
- **Verification & >99% Coverage**: ITU-T T.82 conformance bitstreams + cross-verification (output raster bit-exactness only, in separate harness process via `libjbig.so` without reading `jbigkit` source) across `HITOLO`, `SEQ`, `ILEAVE`, `SMID`, `TPBON`, `DPON`, `LRLTWO`, `ATMOVE`, `NEWLEN`; >99% coverage.
- **5-Model Review Focus**: `spec-reviewer` performs strict provenance/clean-room audit against ITU-T T.82 clauses and verifies zero GPL contamination; `safety-reviewer` audits QM-coder carry buffer & `mx/my` bounds; `coverage-reviewer` verifies every QM-coder Table 24 state transition branch is exercised.

### `S1-T05` — Pure-Rust JPEG (8/12-bit, Progressive, Lossless, JPEGTables) Crate (`crates/jpeg-rs`)
- **Status**: DONE (`conformance`/`safety` `PASS` at `git_sha = 4d0ff6c79ee7fe7a`; `spec`/`coverage` `PASS` at `635b47481004b048`; further performance work stopped per user directive)
- **Dependencies**: `S0-T01`, `S0-T03`, `S0-T06`
- **Crate / Paths**: `crates/jpeg-rs/`
- **Scope & Deliverables**:
  - Replaces `libjpeg-turbo` (both 8-bit and 12-bit builds).
  - Implement ITU-T T.81 / ISO 10918-1 encoder & decoder: 8-bit & 12-bit Baseline (`SOF0`), Extended Sequential (`SOF1`), Progressive (`SOF2`), and 2–16 bit Lossless (`SOF3` predictors 1–7 + point transform); abbreviated streams (tables-only emission for `TIFFTAG_JPEGTABLES` + tables-less `SOS` image tiles/strips); raw downsampled YCbCr MCU row I/O (`4:4:4`, `4:2:2`, `4:2:0`, `4:1:1`); CMYK/YCCK color transforms; restart intervals (`DRI`/`RSTn`); `tiff-simd` accelerated IDCT/DCT & color conversion.
- **Verification & >99% Coverage**: Round-trip and cross-decode parity vs Debian `libjpeg62-turbo` (8-bit and 12-bit) across grayscale, RGB, YCbCr subsampled, CMYK, progressive, lossless `SOF3`, abbreviated `JPEGTables`, and malformed marker/DHT/SOF error tests; >99% coverage.
- **5-Model Review Focus**: `conformance-reviewer` checks 12-bit `JPEGTables` + raw YCbCr MCU row boundaries; `performance-reviewer` benchmarks SIMD IDCT/color kernels; `safety-reviewer` checks Huffman lookup tables & MCU dimension overflow guards.

### `S1-T06` — Pure-Rust WebP (VP8 Lossy, VP8L Lossless, SharpYUV, ALPH) Crate (`crates/webp-rs`)
- **Status**: DONE (`conformance`/`safety` `PASS` at `git_sha = 4d0ff6c79ee7fe7a`; `spec`/`coverage`/`performance` `PASS` at `635b47481004b048`)
- **Dependencies**: `S0-T01`, `S0-T03`, `S0-T06`
- **Crate / Paths**: `crates/webp-rs/`
- **Scope & Deliverables**:
  - Replaces C `libwebp` + `libsharpyuv`.
  - Implement RIFF `WEBP` muxer/demuxer (`VP8 `, `VP8L`, `VP8X`, `ALPH`).
  - Lossy `VP8` encoder/decoder: 16x16 & 4x4 intra prediction, 4x4 DCT/WHT, boolean arithmetic coder (`VP8BitReader`/`Writer`), loop filter, quality/level tuning, and iterative perceptual `SharpYUV` RGB->YCbCr 4:2:0 converter.
  - Lossless `VP8L` encoder/decoder: predictor/cross-color/subtract-green/color-index transforms, LZ77 + distance mapping, color cache, canonical prefix codes, `ALPH` lossless alpha plane, and exact RGB preservation under `alpha == 0` (`TIFFTAG_WEBP_LOSSLESS_EXACT`).
- **Verification & >99% Coverage**: Cross-decode/encode parity vs `libwebp.so.7` (`lossy`, `lossless`, `exact=1`, `exact=0`, `RGB`, `RGBA`), PSNR/SSIM parity check on lossy mode, malformed RIFF/VP8/VP8L chunk error coverage, >99% coverage.
- **5-Model Review Focus**: `spec-reviewer` audits VP8 RFC 6386 & VP8L bitstream spec; `conformance-reviewer` checks `lossless_exact` preservation under `A=0`; `performance-reviewer` audits SharpYUV + VP8L prefix encoding speed.

### `S1-T07` — Pure-Rust Esri LERC v1 & v2.0–v4.0 Crate (`crates/lerc-rs`)
- **Status**: DONE (`conformance`/`safety` `PASS` at `git_sha = 4d0ff6c79ee7fe7a`; `spec`/`coverage`/`performance` `PASS` at `635b47481004b048`)
- **Dependencies**: `S0-T01`, `S0-T03`, `S1-T01`, `S1-T02`
- **Crate / Paths**: `crates/lerc-rs/`
- **Scope & Deliverables**:
  - Replaces C++ `libLerc`.
  - Implement `lerc_getBlobInfo`, `lerc_encodeForVersion` (v1 `CntZ` & v2.0–v4.0 `Lerc2` v2–v6), and `lerc_decode`: all 8 sample types (`i8`, `u8`, `i16`, `u16`, `i32`, `u32`, `f32`, `f64`), multi-band (`nDepth`), multi-dim (`nDim`), validity bitmasks (`maskBytes`), NaN handling, `BitStuffer` (1-bit..32-bit packing), Huffman coding, and max-z-error quantization (`maxZError`).
  - Support TIFF `TIFFTAG_LERC_PARAMETERS` (`50674`) chaining into `deflate-rs` and `zstd-rs` (`LERC_ADD_COMPRESSION_NONE/DEFLATE/ZSTD`).
- **Verification & >99% Coverage**: Cross-decode/encode parity vs system `libLerc.so.4` across all 8 sample types, multi-band, masks with NaNs, `maxZError = 0` lossless & `> 0` bounded lossy, >99% coverage.
- **5-Model Review Focus**: `spec-reviewer` audits LERC1 & LERC2 binary header versions 2–6 and `BitStuffer` endianness; `safety-reviewer` guards `nDim`/`nDepth` integer overflows; `coverage-reviewer` verifies all 8 data types x LERC versions.

---

### Milestone 1B: `libtiff-core` Container, IFD, Tags, Striles & Predictors (All `#![forbid(unsafe_code)]`, `Apache-2.0`)

### `S1-T08` — Binary Streams, Headers (Classic/BigTIFF/MDI), Endianness & Checked Arithmetic
- **Status**: DONE (`5/5 PASS`, `git_sha = 82b26633c83ae5cb`)
- **Dependencies**: `S0-T01`, `S0-T03`, `S0-T06`
- **Crate / Paths**: `crates/libtiff-core/src/{io,header,math,error}.rs`
- **Scope & Deliverables**:
  - `TiffIo` stream trait (`read_at`, `write_all`, `size`, `flush`, `mapped_slice`), file/memory/custom/fault-injecting adapters.
  - Classic TIFF (`42`), BigTIFF (`43`), and MDI (`0x5045`/`0x4550`) header parsing and emission with Little/Big endianness switching (`II`/`MM`).
  - Checked arithmetic matching `_TIFFMultiply64`, `_TIFFAdd64`, `_TIFFMultiplySSize`, `_TIFFAddSSize`, `_TIFFComputeRowSize64`, plus `OpenOptions` single/cumulated memory budget tracker (`AllocTracker`) and `max_compression_ratio` enforcement.
- **Verification & >99% Coverage**: Truncated headers, invalid magic/version, offsetsize != 8 in BigTIFF, endianness matrix, fault-injected I/O at every byte offset, overflow boundary tests, >99% coverage.
- **5-Model Review Focus**: `safety-reviewer` verifies zero unchecked integer casts/allocs; `spec-reviewer` verifies Classic vs BigTIFF vs MDI header offsets.

### `S1-T09` — IFD Reader, Writer, SubIFD Tree & Cycle/Bomb Defense
- **Status**: DONE (`5/5 PASS`, `git_sha = 93ee761f4f9d1f64`)
- **Dependencies**: `S1-T08`
- **Crate / Paths**: `crates/libtiff-core/src/ifd/`
- **Scope & Deliverables**:
  - Parse/serialize Classic 12-byte (`uint16 count + entries + uint32 next_ifd`) and BigTIFF 20-byte (`uint64 count + entries + uint64 next_ifd`) directories, including inline (`<=4B` / `<=8B`) vs external value packing and alignment padding.
  - Support `TIFFSetDirectory`, `TIFFSetSubDirectory`, `SubIFDs (330)`, `EXIFIFD (34665)`, `GPSIFD (34853)`, `INTEROPERABILITYIFD (40965)`, `Create/Write/Checkpoint/Rewrite/UnlinkDirectory`, `TIFFDeferStrileArrayWriting`, `TIFFForceStrileArrayWriting`, and visited-offset cycle detection.
- **Verification & >99% Coverage**: Cyclic IFD/SubIFD loops, duplicate tags, unsorted tag emission sorting, inline->out-of-line boundary transitions (`4` vs `5` bytes in Classic, `8` vs `9` bytes in BigTIFF), checkpoint/rewrite/unlink sequences, COG metadata-first deferred striles, >99% coverage.
- **5-Model Review Focus**: `safety-reviewer` audits cycle/self-pointer protection and `AllocTracker` enforcement on malicious `entry_count`; `conformance-reviewer` checks tag ascending order & `UnlinkDirectory` edge cases.

### `S1-T10` — Complete Tag Registry, All 18 `TIFFDataType`s, Custom & Anonymous Tags
- **Status**: DONE (`5/5 PASS`, `git_sha = 1b66577a3e6eca3b`)
- **Dependencies**: `S1-T09`
- **Crate / Paths**: `crates/libtiff-core/src/tags/`
- **Scope & Deliverables**:
  - Implement all 18 `TIFFDataType`s (`NOTYPE`, `BYTE..DOUBLE`, `IFD`, `LONG8`, `SLONG8`, `IFD8`) and `TIFFDataWidth`.
  - Complete tag catalog covering baseline, extended, TIFF/EP, TIFF/FX, Adobe Tech Notes 1–4, Photoshop (`34377`, `37724`), XMP (`700`), ICC (`34675`), IPTC (`33723`), EXIF, GPS, DNG 1.0–1.7, GDAL (`42112`, `42113`, `50844`), DGIWG (`50908`, `50909`), and GeoTIFF (`33550..34737`) tags.
  - Implement `TIFFMergeFieldInfo`, `TIFFSetTagExtender`, anonymous tag preservation (`TIFFFieldIsAnonymous`), `GetFieldDefaulted` defaults, `TIFFTAG_PERSAMPLE` (`MERGED`/`MULTI`), `UnsetField`, and `PrintDirectory` formatting.
- **Verification & >99% Coverage**: Every tag type/count variant read/write round-trip (`ASCII` multi-NUL like `InkNames`, `RATIONAL`/`SRATIONAL` zero-denom handling, `PERSAMPLE_MULTI`), anonymous tags, tag extender callbacks, >99% coverage.
- **5-Model Review Focus**: `conformance-reviewer` checks exact `TIFFField` metadata (`readcount`, `writecount`, `passcount`, `setget_size`, `count_size`); `spec-reviewer` audits DNG/EXIF/GPS/TIFF6 tag definitions.

### `S1-T11` — Strip, Strip-Chopping & 2D/3D Tile Geometry & Layout Engine
- **Status**: DONE (`5/5 PASS`, `git_sha = 93ee761f4f9d1f64`)
- **Dependencies**: `S1-T09`, `S1-T10`
- **Crate / Paths**: `crates/libtiff-core/src/strile.rs`
- **Scope & Deliverables**:
  - Implement `ComputeStrip`, `NumberOfStrips`, `ScanlineSize[64]`, `RasterScanlineSize[64]`, `StripSize[64]`, `RawStripSize[64]`, `VStripSize[64]`, `DefaultStripSize`, `SetupStrips`, plus automatic uncompressed single-strip chopping (`STRIPCHOP`) respecting `"c"`/`"C"` open mode flags.
  - Implement 2D/3D `ComputeTile`, `CheckTile`, `NumberOfTiles`, `TileRowSize[64]`, `TileSize[64]`, `VTileSize[64]`, `DefaultTileSize`, and `TIFFGetStrileOffset*` / `TIFFGetStrileByteCount*`.
- **Verification & >99% Coverage**: Non-multiple edge strips/tiles, 3D volumetric `ImageDepth`/`TileDepth`, `PLANARCONFIG_SEPARATE` vs `CONTIG`, overflow clamping parity vs C `libtiff` 4.7.2, >99% coverage.
- **5-Model Review Focus**: `conformance-reviewer` cross-checks every size calculation vs `diff-harness`; `safety-reviewer` guards 32-bit/64-bit multiplication overflows.

### `S1-T12` — Bit-Depth Packing/Unpacking (`1..64` bits), `FillOrder` & `SampleFormat` Conversion
- **Status**: DONE (`5/5 PASS`, `git_sha = d9ed35e72559a254`)
- **Dependencies**: `S1-T11`
- **Crate / Paths**: `crates/libtiff-core/src/samples.rs`
- **Scope & Deliverables**:
  - Pack/unpack arbitrary `BitsPerSample` (`1, 2, 4, 6, 8, 10, 12, 14, 16, 24, 32, 64`), `FillOrder` (`MSB2LSB` / `LSB2MSB` via `tiff-simd` `TIFFGetBitRevTable`), endianness swabbing on raw buffers, and `SampleFormat` (`UINT`, `INT`, `IEEEFP` including **IEEE `f16`** and **Tech Note 3 24-bit `fp24`**, `VOID`, `COMPLEXINT`, `COMPLEXIEEEFP`).
- **Verification & >99% Coverage**: Byte-exact packing/unpacking tests for odd bit depths (10/12/14/24-bit across chunky & separate), `fp16`/`fp24` normal/subnormal/Inf/NaN edge cases, bit-reversal parity, >99% coverage.
- **5-Model Review Focus**: `spec-reviewer` audits `fp24` (1-bit sign, 7-bit exponent bias 63, 16-bit mantissa) per Tech Note 3; `performance-reviewer` inspects tight bit-packing inner loops.

### `S1-T13` — Horizontal & Floating-Point Predictors (`Predictor = 1, 2, 3`)
- **Status**: DONE (`5/5 PASS`, `git_sha = d9ed35e72559a254`)
- **Dependencies**: `S1-T12`, `S0-T06`
- **Crate / Paths**: `crates/libtiff-core/src/predictor.rs`
- **Scope & Deliverables**:
  - Implement `Predictor = 1` (none), `Predictor = 2` (horizontal sample differencing for 8/16/32/64-bit integers & sub-byte sample widths across stride `SamplesPerPixel` / `1` when planar), and `Predictor = 3` (Adobe Tech Note 3 floating-point byte-plane transposition + horizontal differencing for `f16`, `fp24`, `f32`, `f64`).
  - Wire into `tiff-simd` AVX2/NEON acceleration paths and clean codec hook traits.
- **Verification & >99% Coverage**: Encode/decode parity against C `libtiff` for 8/16/32/64-bit `Predictor = 2` (LE & BE) and `fp16`/`fp24`/`f32`/`f64` `Predictor = 3`, SIMD vs scalar bit-exactness, short-buffer error paths, >99% coverage.
- **5-Model Review Focus**: `spec-reviewer` verifies Tech Note 3 big-endian byte-shuffling invariant regardless of file endianness; `performance-reviewer` benchmarks `Predictor = 3` throughput.

### `S1-T14` — Scanline, Strip & Tile Read/Write State Machine & Buffering
- **Status**: DONE (`5/5 PASS`, `git_sha = 1b66577a3e6eca3b`)
- **Dependencies**: `S1-T11`, `S1-T12`, `S1-T13`
- **Crate / Paths**: `crates/libtiff-core/src/raster_io.rs`
- **Scope & Deliverables**:
  - Implement `ReadScanline`, `WriteScanline`, `ReadEncodedStrip`, `ReadRawStrip`, `WriteEncodedStrip`, `WriteRawStrip`, `ReadEncodedTile`, `ReadRawTile`, `WriteEncodedTile`, `WriteRawTile`, `ReadTile`, `WriteTile`, `ReadFromUserBuffer`, `ReadBufferSetup`, `WriteBufferSetup`, `Flush`, `FlushData`, `WriteCheck`, `SetWriteOffset`, `CurrentRow`/`Strip`/`Tile`.
  - Support random-access strip/tile jumps, partial-strip reads, and zero-copy `mmap` / user-buffer decoding.
- **Verification & >99% Coverage**: Random scanline seeks across multi-row strips, partial edge tiles, planar separate sample planes, `ReadFromUserBuffer` direct codec decode, fault-injected write flush failures, >99% coverage.
- **5-Model Review Focus**: `conformance-reviewer` checks `TIFFWriteCheck` & state transition rules (`ROWSPERSTRIP` immutability after write starts); `performance-reviewer` audits strip buffer reuse.

---

### Milestone 1C: `libtiff-core` Built-in & External Codecs (All 21 Schemes), Colorimetry & RGBA

### `S1-T15` — Codec Trait Framework, `None`, `PackBits`, `NeXT`, `ThunderScan` & Plugin API
- **Status**: DONE (`5/5 PASS`, `git_sha = 82b26633c83ae5cb`)
- **Dependencies**: `S1-T14`
- **Crate / Paths**: `crates/libtiff-core/src/codecs/{mod,dump,packbits,next,thunderscan}.rs`
- **Scope & Deliverables**:
  - Define `Codec` trait (`init`, `setup_decode/encode`, `pre_decode/encode`, `decode_row/strip/tile`, `encode_row/strip/tile`, `post_encode`, `seek`, `cleanup`), builtin registry matching all 21 schemes, and runtime `RegisterCodec` / `UnRegisterCodec` / `FindCodec` / `IsCodecConfigured` / `GetConfiguredCodecs`.
  - Implement `None (1)`, `PackBits (32773)` (read/write), `NeXT (32766)` (read-only), and `ThunderScan (32809)` (read-only, 2/3-bit deltas + literal/raw runs).
- **Verification & >99% Coverage**: Round-trip & malformed-stream tests (`-128` PackBits NOP byte, truncated runs, writing with decode-only codecs returning proper errors), custom user codec registration/override test, >99% coverage.
- **5-Model Review Focus**: `conformance-reviewer` checks custom codec override behavior; `safety-reviewer` checks output bounds in RLE decoders.

### `S1-T16` — `LZW (5)` Built-in Codec (with Legacy Quirk Compatibility & Predictor Support)
- **Status**: DONE (`5/5 PASS`, `git_sha = 93ee761f4f9d1f64`)
- **Dependencies**: `S1-T15`, `S1-T13`
- **Crate / Paths**: `crates/libtiff-core/src/codecs/lzw.rs`
- **Scope & Deliverables**:
  - Implement TIFF `LZW (5)` encoder & decoder: 9..12-bit variable-width MSB-first bit stream, 4096-entry dictionary, clear (`256`) & EOI (`257`) codes, automatic reset on table exhaustion, old-style early-change (off-by-one code width bump) detection/fallback for legacy writers, and predictor `1`/`2`/`3` chaining.
- **Verification & >99% Coverage**: Interop tests vs C `libtiff` for 1-bit..64-bit, strips & tiles, legacy early-change fixtures, corrupted code `> table_len` / stack-depth / missing-EOI tests, >99% coverage.
- **5-Model Review Focus**: `safety-reviewer` audits string-table cycle/stack overflow guards (classic CVE target); `performance-reviewer` checks hash-table encode throughput.

### `S1-T17` — CCITT Fax Codecs (`RLE 2`, `RLEW 32771`, `Group 3 / T.4`, `Group 4 / T.6`)
- **Status**: DONE (`5/5 PASS`, `git_sha = 93ee761f4f9d1f64`)
- **Dependencies**: `S1-T15`
- **Crate / Paths**: `crates/libtiff-core/src/codecs/ccitt/`
- **Scope & Deliverables**:
  - Implement ITU-T T.4 1D Modified Huffman (`CCITT RLE 2`, `RLEW 32771`), T.4 1D & 2D MR (`Group 3 = 3`), and T.6 2D MMR (`Group 4 = 4`), handling `TIFFTAG_GROUP3OPTIONS` (`2DENCODING`, `UNCOMPRESSED`, `FILLBITS`), `TIFFTAG_GROUP4OPTIONS`, `TIFFTAG_FAXMODE` (`CLASSIC`, `NORTC`, `NOEOL`, `BYTEALIGN`, `WORDALIGN`, `CLASSF`), `BADFAXLINES`, `CLEANFAXDATA`, `CONSECUTIVEBADFAXLINES`, `FillOrder`, and `TIFFTAG_FAXFILLFUNC` custom run-filler callbacks.
- **Verification & >99% Coverage**: Exact match against `libtiff` across all G3/G4 option permutations, corrupted fax line recovery & `BADFAXLINES` counting, custom `FAXFILLFUNC` hook test, >99% coverage.
- **5-Model Review Focus**: `spec-reviewer` audits ITU-T T.4/T.6 Huffman & `VL/VR/H/P` transition tables; `safety-reviewer` guarantees zero OOB writes on bad run lengths exceeding image width.

### `S1-T18` — High Dynamic Range Codecs (`PixarLog 32909`, `SGILog 34676`, `SGILog24 34677`)
- **Status**: DONE (`5/5 PASS`, `git_sha = 82b26633c83ae5cb`)
- **Dependencies**: `S1-T15`, `S1-T01`
- **Crate / Paths**: `crates/libtiff-core/src/codecs/{pixarlog,sgilog}.rs`
- **Scope & Deliverables**:
  - `PixarLog (32909)`: 11-bit log luminance encoding/decoding, horizontal sample differencing, zlib compression via `deflate-rs`, `TIFFTAG_PIXARLOGDATAFMT` (`8BIT`, `8BITABGR`, `11BITLOG`, `12BITPICIO`, `16BIT`, `FLOAT`), `TIFFTAG_PIXARLOGQUALITY`.
  - `SGILog (34676)` & `SGILog24 (34677)`: IEEE CIE `(u', v', L)` log-luminance RLE codecs, `TIFFTAG_SGILOGDATAFMT` (`FLOAT`, `16BIT`, `RAW`, `8BIT`), `TIFFTAG_SGILOGENCODE` (`NODITHER`, `RANDITHER`), plus public color math functions `LogL16toY`, `LogL16fromY`, `LogL10toY`, `LogL10fromY`, `uv_decode`, `uv_encode`, `LogLuv24toXYZ`, `LogLuv24fromXYZ`, `LogLuv32toXYZ`, `LogLuv32fromXYZ`, `XYZtoRGB24`.
- **Verification & >99% Coverage**: Parity vs C `libtiff` across all data formats, negative/zero/Inf/extreme HDR float clamping, `PixarLog` & `SGILog` error branches, >99% coverage.
- **5-Model Review Focus**: `spec-reviewer` verifies Greg Ward Larson LogLuv `(u', v')` table indexing & PixarLog 11-bit curve; `safety-reviewer` checks RLE run length validation.

### `S1-T19` — Wire All 6 External Pure-Rust Codec Crates (`Deflate`, `JPEG` + `OJPEG`, `JBIG`, `LERC`, `LZMA`, `ZSTD`, `WEBP`)
- **Status**: DONE (`5/5 PASS`, `git_sha = cd320dbf051baf43`)
- **Dependencies**: `S1-T01..S1-T07`, `S1-T15`
- **Crate / Paths**: `crates/libtiff-core/src/codecs/{deflate,jpeg,ojpeg,jbig,lerc,lzma,zstd,webp}.rs`
- **Scope & Deliverables**:
  - Wire `AdobeDeflate (8)` & `Deflate (32946)` (`deflate-rs`, `TIFFTAG_ZIPQUALITY`, `TIFFTAG_DEFLATE_SUBCODEC` `ZLIB`/`LIBDEFLATE`).
  - Wire `JPEG (7)` (`jpeg-rs`, 8/12-bit + lossless + `TIFFTAG_JPEGQUALITY`, `TIFFTAG_JPEGCOLORMODE`, `TIFFTAG_JPEGTABLESMODE`, `TIFFTAG_JPEGTABLES`, automatic YCbCr subsampling inference from SOF `CHECK_JPEG_YCBCR_SUBSAMPLING`).
  - Implement `OJPEG (6)` decode-only reconstructor (`JPEGPROC`, `JPEGIFOFFSET`, `JPEGIFBYTECOUNT`, `JPEGQTABLES`, `JPEGDCTABLES`, `JPEGACTABLES`, `JPEGRESTARTINTERVAL`) delegating decoded stream to `jpeg-rs`.
  - Wire `ISO JBIG (34661)` (`jbig1-rs`, `TIFFTAG_JBIGOPTIONS`), `LERC (34887)` (`lerc-rs`, `TIFFTAG_LERC_PARAMETERS`/`VERSION`/`ADD_COMPRESSION`/`MAXZERROR`), `LZMA (34925)` (`lzma2-rs`, `TIFFTAG_LZMAPRESET`), `ZSTD (50000)` (`zstd-rs`, `TIFFTAG_ZSTD_LEVEL`), and `WEBP (50001)` (`webp-rs`, `TIFFTAG_WEBP_LEVEL`/`LOSSLESS`/`LOSSLESS_EXACT`).
- **Verification & >99% Coverage**: Full cross-read/write matrix vs C `libtiff.so.6` across every one of the 21 codecs (strips + tiles, RGB + Gray + YCbCr + Float + Bi-level, pseudo-tag getters/setters, malformed OJPEG/LERC/WebP/JPEG streams), >99% coverage.
- **5-Model Review Focus**: `conformance-reviewer` tests pseudo-tag getter/setter behavior (`TIFFTAG_DEFLATE_SUBCODEC`, `TIFFTAG_JPEGCOLORMODE`); `safety-reviewer` fuzz-tests `OJPEG` reconstructor; `coverage-reviewer` checks all pseudo-tag branches.

### `S1-T20` — Colorimetry Subsystem & `TIFFRGBAImage` Pipeline
- **Status**: DONE (`5/5 PASS`, `git_sha = 82b26633c83ae5cb`)
- **Dependencies**: `S1-T14`, `S1-T18`, `S1-T19`
- **Crate / Paths**: `crates/libtiff-core/src/{color,rgba}.rs`
- **Scope & Deliverables**:
  - Implement `CIELabToRGBInit` / `CIELabToXYZ` / `XYZToRGB` (1500-entry lookup table) and `YCbCrToRGBInit` / `YCbCrtoRGB` (supporting exact C single-allocation pointer layout).
  - Implement `TIFFRGBAImageOK`, `TIFFRGBAImageBegin`, `TIFFRGBAImageGet`, `TIFFRGBAImageEnd`, `ReadRGBAImage`, `ReadRGBAImageOriented`, `ReadRGBAStrip[Ext]`, `ReadRGBATile[Ext]`: supports `MinIsWhite`, `MinIsBlack`, `RGB`, `Palette`, `Mask`, `Separated/CMYK`, `YCbCr` (all subsampling ratios), `CIELab`/`ICCLab`/`ITULab`, `LogL`, `LogLuv`, `1..16/32`-bit & float normalization, all 8 `Orientation` transforms, `UaToAa`, `Bitdepth16To8`, and custom `put.contig` / `put.separate` callbacks.
- **Verification & >99% Coverage**: Differential ABGR pixel checks vs C `libtiff` across all photometric spaces x bit-depths x planar configs x orientations x custom `put` callbacks, `stoponerr` behavior, >99% coverage.
- **5-Model Review Focus**: `conformance-reviewer` verifies `DEFAULT_EXTRASAMPLE_AS_ALPHA` & orientation flipping; `performance-reviewer` benchmarks YCbCr/RGB unpack throughput.

---

### Milestone 1D: `libtiff-cabi`, C Headers, Linker Exports, CLI Tools & Stage 1 Release Gate

### `S1-T21` — Drop-In C Headers & `#[repr(C)]` ABI Struct Verification
- **Status**: DONE (`5/5 PASS`, `git_sha = de99ffd2ac8ab36a`)
- **Dependencies**: `S1-T20`, `S0-T02`
- **Crate / Paths**: `include/tiff/{tiff.h,tiffio.h,tiffconf.h,tiffvers.h}`, `crates/libtiff-cabi/src/abi_types.rs`, `include/c_tests/abi_layout_test.c`
- **Scope & Deliverables**:
  - Author clean Apache-2.0 drop-in headers (`tiff.h`, `tiffio.h`, `tiffconf.h`, `tiffvers.h`) exposing 100% of macros, enums, typedefs, structs, and prototypes expected by C11/C++20 consumers of LibTIFF 4.7.2.
  - Define matching `#[repr(C)]` Rust mirror types with compile-time/build-time `sizeof` and `offsetof` assertions verified by compiling `abi_layout_test.c` against Rust FFI probes on every target OS.
- **Verification & >99% Coverage**: C11 (`-Wall -Wextra -Werror`) and C++20 (`-Wall -Wextra -Werror`) header compile tests, struct offset match assertions across 64-bit LP64 (Linux/macOS) & LLP64 (Windows), >99% coverage.
- **5-Model Review Focus**: `conformance-reviewer` validates `tmsize_t`, `thandle_t` (`USE_WIN32_FILEIO` vs `void*`), `TIFFRGBAImage`, and `TIFFDisplay` offsets; `spec-reviewer` audits version macros `TIFFLIB_AT_LEAST`.

### `S1-T22` — `libtiff-cabi` Exported Functions, Variadic Dispatch, Allocators & Error Handlers
- **Status**: DONE (`5/5 PASS`, `git_sha = de99ffd2ac8ab36a`)
- **Dependencies**: `S0-T05`, `S1-T21`
- **Crate / Paths**: `crates/libtiff-cabi/src/`
- **Scope & Deliverables**:
  - Implement all ~196 exported C functions across `TIFFOpen*`, `TIFFFdOpen*`, `TIFFClientOpen*`, `TIFFOpenW*` (Windows), `TIFFOpenOptions*`, `TIFFGetField*`/`TIFFSetField*`/`TIFFVGetField*`/`TIFFVSetField*`/`TIFFUnsetField`, directory & custom/EXIF/GPS APIs, scanline/strip/tile APIs, `TIFFRGBAImage*`, codec registration, colorimetry/`LogLuv`, `_TIFFmalloc.._TIFFmemcmp` (paired to system C `malloc/free`), and error/warning handlers (`TIFFError*`, `TIFFWarning*`, `TIFFErrorExtR`/`WarningExtR`).
  - Wrap every FFI entrypoint with `std::panic::catch_unwind` and thread-safe global error handler / codec registry state.
- **Verification & >99% Coverage**: Full C11/C++20 unit test suite exercising every single exported symbol, varargs promotion edge cases, Windows `TIFFOpenW` UTF-16 paths, panic-boundary tests, ASan/LSan leak-zero verification, >99% line/region/branch coverage.
- **5-Model Review Focus**: `safety-reviewer` audits every pointer null check, CStr lifetime, `FILE*` validity, and `catch_unwind` firewall; `conformance-reviewer` checks return codes (`1`/`0`/`-1`) vs `libtiff` 4.7.2.

### `S1-T23` — Symbol Versioning (`LIBTIFF_4.0`..`4.7.2`), `pkg-config`, CMake & 5-OS Shared/Static Packaging
- **Status**: DONE (`5/5 PASS`, `git_sha = de99ffd2ac8ab36a`)
- **Dependencies**: `S1-T22`, `S0-T02`
- **Crate / Paths**: `crates/libtiff-cabi/{build.rs,libtiff.map,tiff.def,libtiff-4.pc.in}`
- **Scope & Deliverables**:
  - Generate GNU ld `--version-script=libtiff.map` assigning exact symbol version tags (`LIBTIFF_4.0`, `4.1`, `4.2`, `4.3`, `4.4`, `4.5`, `4.6.1`, `4.7.1`, `4.7.2`), `SONAME libtiff.so.6`, macOS `@rpath/libtiff.6.dylib` + Universal2 `lipo` script, Windows `tiff.def` + `tiff.lib`, and `libtiff-4.pc` (`Libs.private` empty because zero C codec libs are needed!).
- **Verification & >99% Coverage**: `scripts/check_abi_symbols.py` confirms 100% symbol-name + symbol-version parity against Debian `libtiff.so.6`; `scripts/check_win2011_imports.py` confirms Windows 2011 NT 6.1 import cleanliness; `ldd` / `otool -L` confirms zero C compressor runtime deps; >99% build/script coverage.
- **5-Model Review Focus**: `conformance-reviewer` checks `nm -D` symbol parity & CMake `FindTIFF` compatibility (`TIFFLIB_VERSION_STR`); `safety-reviewer` verifies Alpine `-crt-static` and Fedora RELRO/no-TEXTREL.

### `S1-T24` — Stage 1 CLI Utilities Part 1 (Inspection, Manipulation & Copy Tools)
- **Status**: DONE (`5/5 PASS`, `git_sha = de99ffd2ac8ab36a`)
- **Dependencies**: `S1-T20`, `S1-T22`
- **Crate / Paths**: `crates/libtiff-cli/src/bin/{tiffinfo,tiffdump,tiffcp,tiffcrop,tiffcmp,tiffsplit,tiffset}.rs`
- **Scope & Deliverables**:
  - Pure-Rust (`#![forbid(unsafe_code)]`) drop-in replacements matching upstream CLI flags, stdout/stderr formats, and exit codes for: `tiffinfo`, `tiffdump`, `tiffcp`, `tiffcrop`, `tiffcmp`, `tiffsplit`, and `tiffset`.
- **Verification & >99% Coverage**: Golden-output & differential CLI tests against system `libtiff-tools` across strips, tiles, BigTIFF, all 21 codecs, multi-page splits, crop regions, and error exit codes; >99% coverage.
- **5-Model Review Focus**: `conformance-reviewer` checks CLI flag compatibility & exit statuses; `performance-reviewer` benchmarks `tiffcp` large-raster recompression.

### `S1-T25` — Stage 1 CLI Utilities Part 2 (Conversion, Fax & Print/PDF Tools)
- **Status**: DONE (`5/5 PASS`, `git_sha = de99ffd2ac8ab36a`)
- **Dependencies**: `S1-T20`, `S1-T22`
- **Crate / Paths**: `crates/libtiff-cli/src/bin/{tiff2rgba,tiff2bw,tiffdither,tiffmedian,tiff2ps,tiff2pdf,fax2tiff,fax2ps,pal2rgb,ppm2tiff,raw2tiff,rgb2ycbcr,thumbnail}.rs`
- **Scope & Deliverables**:
  - Pure-Rust (`#![forbid(unsafe_code)]`) drop-in replacements for: `tiff2rgba`, `tiff2bw`, `tiffdither`, `tiffmedian`, `tiff2ps`, `tiff2pdf`, `fax2tiff`, `fax2ps`, `pal2rgb`, `ppm2tiff`, `raw2tiff`, `rgb2ycbcr`, and `thumbnail`.
- **Verification & >99% Coverage**: Output verification (PS/PDF structural checks, bit-level Floyd-Steinberg/color quantization checks, fax G3/G4 round-trips, PPM/RAW import), CLI invalid-arg error path coverage, >99% coverage.
- **5-Model Review Focus**: `conformance-reviewer` checks output compatibility; `safety-reviewer` fuzzes `fax2tiff`/`ppm2tiff`/`tiff2pdf` CLI parsers.

### `S1-T26` — Upstream LibTIFF Test Port, Fuzz Campaign & Ecosystem Drop-In Suite (GDAL, ImageMagick, Pillow)
- **Status**: DONE (`5/5 PASS`, `git_sha = de99ffd2ac8ab36a`)
- **Dependencies**: `S1-T23`, `S1-T24`, `S1-T25`
- **Crate / Paths**: `crates/diff-harness/tests/`, `fuzz/fuzz_targets/`, `BUGS.md`
- **Scope & Deliverables**:
  - Port the test ideas and edge cases of the complete upstream LibTIFF test suite (rewritten cleanly from scratch under Apache-2.0) + multi-thousand-file `diff-harness` corpus.
  - Run `LD_PRELOAD=target/release/libtiff.so.6` (Linux) / `DYLD_INSERT_LIBRARIES` (macOS) / DLL swap (Windows) integration tests exercising **system GDAL (`gdal_translate`, `gdalinfo`), ImageMagick (`convert`, `identify`), and Python Pillow (`PIL.Image`)** without recompiling them.
  - Execute 6 fuzz targets (`tiff_open_read`, `rgba_read`, `ojpeg_reconstruct`, `lzw_ccitt`, `jpeg_webp_lerc`, `zstd_lzma_jbig`) under ASan+UBSan and log every discovered C `libtiff`, upstream codec, or TIFF/codec spec bug into `BUGS.md` with minimal reproducers.
- **Verification & >99% Coverage**: 100% pass across downstream applications + differential suite + zero fuzz crashes; every `BUGS.md` entry backed by a passing regression test; >99% merged coverage across Stage 1.
- **5-Model Review Focus**: `conformance-reviewer` inspects GDAL/ImageMagick/Pillow drop-in results & `BUG-LIBTIFF-*` log accuracy; `safety-reviewer` reviews sanitizer/fuzz logs; `coverage-reviewer` audits any uncovered lines across Stage 1 crates; `spec-reviewer` audits `BUG-SPEC-*` findings.

### `S1-T27` — Stage 1 Final Verification, Benchmark Report & Milestone Sign-Off
- **Status**: DONE (`5/5 PASS`, `git_sha = de99ffd2ac8ab36a`)
- **Dependencies**: `S1-T26`
- **Crate / Paths**: `reports/stage1_benchmark.md`, `BUGS.md`, `.agents/reviews/S1-T27/`
- **Scope & Deliverables**:
  - Run end-to-end Stage 1 release gate across all 5 OS targets, publish throughput/memory benchmark report vs C `libtiff` 4.7.2, verify `>99.0%` coverage across every Stage 1 crate, cross-audit every Stage 1 `BUGS.md` entry (reproducer, spec citation, safe handling), and resolve any remaining findings before unlocking Stage 2 C-ABI exports.
- **Verification & >99% Coverage**: Full 5-OS matrix pass + `check_coverage.py` >99.0% + `cargo deny check` + `BUGS.md` cross-link validation.
- **5-Model Review Focus**: All 5 reviewers sign off on Stage 1 readiness (`5/5 PASS`, `0` P0–P2).

---

## 5. Stage 2 — Pure-Rust SQLite3/PROJ, `libgeotiff` 1.7.4 Core, C ABI & Tools

### Milestone 2A: Pure-Rust SQLite3 & PROJ Dependencies (All `#![forbid(unsafe_code)]`, `Apache-2.0`)

### `S2-T01` — Pure-Rust Read-Only SQLite v3 Engine (`crates/sqlite3-readonly-rs`)
- **Status**: DONE (`5/5 PASS`, `git_sha = 784f315cca67a874`)
- **Dependencies**: `S0-T01`, `S0-T03`
- **Crate / Paths**: `crates/sqlite3-readonly-rs/`
- **Scope & Deliverables**:
  - Implement a `#![forbid(unsafe_code)]` read-only SQLite v3 binary database file parser: 100-byte header validator (`"SQLite format 3\0"`, page sizes `512..=65536`, UTF-8/UTF-16 encoding), LRU page cache, interior/leaf table & index B-trees (`0x02`, `0x05`, `0x0A`, `0x0D`), varint & big-endian serial-type record decoders, multi-page overflow chain reader, `sqlite_schema` root-page index, and typed query execution API.
- **Verification & >99% Coverage**: Differential query tests against system `sqlite3` / `/usr/share/proj/proj.db` (reading every table schema used by `proj-lite-rs`), corrupt B-tree pointer/cycle/overflow/truncation tests, >99% line/region/branch coverage.
- **5-Model Review Focus**: `spec-reviewer` audits SQLite database file format spec (varint sign extension, `max_local`/`min_local` payload overflow formulas); `safety-reviewer` verifies cycle/OOB guards on corrupted B-tree pages; `performance-reviewer` benchmarks indexed `proj.db` lookups.

### `S2-T02` — Pure-Rust EPSG Registry & `proj.db` Adapter (`crates/proj-lite-rs`)
- **Status**: DONE (`5/5 PASS`, `git_sha = 784f315cca67a874`)
- **Dependencies**: `S0-T01`, `S0-T03`, `S2-T01`
- **Crate / Paths**: `crates/proj-lite-rs/src/{registry,proj_db,uom,context}.rs`
- **Scope & Deliverables**:
  - Build-time compiled compact Apache-2.0 EPSG/GeoTIFF registry (ellipsoids, prime meridians, datums, geographic/projected CRSs, UTM 1..60 N/S, State Plane NAD27/NAD83, length & angular UOMs) derived solely from Apache-2.0/MIT-compatible geometric definitions so `libgeotiff` operates with zero external files.
  - Runtime `proj.db` loader via `sqlite3-readonly-rs` honoring `PROJ_DATA` / `PROJ_LIB` and OS default paths (`ProjContext` search paths, `proj_create_from_database`, `proj_crs_get_*`, `proj_get_ellipsoid`, `proj_get_prime_meridian`, `proj_uom_get_info_from_database`, `proj_coordoperation_get_*`).
- **Verification & >99% Coverage**: Parity tests comparing EPSG queries (`4326`, `3857`, `32610`, `26910`, `27700`, `4269`, vertical `5703`, deprecated/alias codes, missing `proj.db` fallback) against system `libproj25`; >99% coverage.
- **5-Model Review Focus**: `spec-reviewer` audits licensing of compiled-in numeric tables vs optional runtime `proj.db` reads; `conformance-reviewer` checks exact PROJ 9.x C struct/lookup return conventions.

### `S2-T03` — Pure-Rust Cartographic Projections & Helmert Transforms (`crates/proj-lite-rs`)
- **Status**: DONE (`5/5 PASS`, `git_sha = 784f315cca67a874`)
- **Dependencies**: `S2-T02`
- **Crate / Paths**: `crates/proj-lite-rs/src/projections/`
- **Scope & Deliverables**:
  - Implement forward & inverse transformations (`proj_create_crs_to_crs`, `proj_trans`) from IOGP Guidance Note 7-2 covering every GeoTIFF `CT_*` coordinate transformation method (`TransverseMercator` Karney/Engsager-Poder, `TransverseMercatorSouthOrientated`, `Mercator1SP/2SP`, `ObliqueMercator`/`Hotine A & B`, `Laborde`, `LCC 1SP/2SP/Belgium`, `LAEA`, `AlbersEqualArea`, `Stereographic`/`PolarStereographic A/B/C`, `Equirectangular`, `CassiniSoldner`, `Polyconic`, `AzimuthalEquidistant`, `Orthographic`, `Gnomonic`, `CylindricalEqualArea`, `Sinusoidal`, `Robinson`, `Mollweide`, `Miller`, `NZMG`, `VanDerGrinten`, `Eckert IV/VI`) + 3-param/7-param Helmert geocentric shifts (`TOWGS84`).
- **Verification & >99% Coverage**: Sub-millimeter forward/inverse accuracy comparisons against system `libproj` (`proj_trans`) across global latitudes/longitudes, poles, antimeridian, and non-convergent iterative bounds; >99% coverage.
- **5-Model Review Focus**: `spec-reviewer` audits projection math against IOGP GN 7-2; `performance-reviewer` checks trigonometric caching; `safety-reviewer` checks NaN/pole singularities & iteration termination.

### `S2-T04` — Pure-Rust PROJ.4 & WKT Parsing/Formatting (`crates/proj-lite-rs`)
- **Status**: DONE (`5/5 PASS`, `git_sha = 130aa40d0e994bf7`)
- **Dependencies**: `S2-T02`, `S2-T03`
- **Crate / Paths**: `crates/proj-lite-rs/src/proj4.rs`
- **Scope & Deliverables**:
  - Implement bidirectional `PROJ.4` string generation & parsing (`+proj=`, `+zone=`, `+south`, `+datum=`, `+ellps=`, `+a=`, `+b=`, `+rf=`, `+lat_0..2=`, `+lon_0=`, `+k_0=`, `+x_0=`, `+y_0=`, `+pm=`, `+units=`, `+to_meter=`, `+towgs84=`, `+nadgrids=`, `+no_defs`, `+init=epsg:...`) matching `libgeotiff`'s `GTIFGetProj4Defn`, `GTIFSetFromProj4`, `GTIFProj4ToLatLong`, and `GTIFProj4FromLatLong`.
- **Verification & >99% Coverage**: Differential comparison of `GTIFGetProj4Defn` & `GTIFSetFromProj4` against `libgeotiff` 1.7.4 + `libproj` across 200+ EPSG & custom parameter combinations; malformed string error coverage; >99% coverage.
- **5-Model Review Focus**: `conformance-reviewer` checks exact PROJ.4 parameter precedence & unit scaling; `coverage-reviewer` audits parser error/edge branches.

---

### Milestone 2B: `libgeotiff-core` Engine (All `#![forbid(unsafe_code)]`, `Apache-2.0`)

### `S2-T05` — Extended TIFF Tags (`XTIFF`), `SimpleTags` & Host Adapter Abstraction
- **Status**: DONE (`5/5 PASS`, `git_sha = 784f315cca67a874`)
- **Dependencies**: `S1-T27`, `S2-T01`
- **Crate / Paths**: `crates/libgeotiff-core/src/{xtiff,simple_tags,host}.rs`
- **Scope & Deliverables**:
  - Implement `GeoTiffHost` abstraction supporting: (a) native safe `libtiff-core` directory handles, (b) external `TIFFMethod` vtable callbacks, and (c) pure in-memory `SimpleTags` (`ST_Create`, `ST_Destroy`, `ST_SetKey`, `ST_GetKey`, `ST_TagType`).
  - Implement `XTIFF` tag registration for tags `33550`, `33920`, `33922`, `34264`, `34735`, `34736`, `34737`, optional `34263`, preserving prior `TIFFExtendProc` chaining and directory print hooks (`TIFFPRINT_GEOKEYDIRECTORY`, `TIFFPRINT_GEOKEYPARAMS`).
- **Verification & >99% Coverage**: Multi-extender chaining tests, `SimpleTags` tag CRUD & error cases, tag type validation, >99% coverage.
- **5-Model Review Focus**: `conformance-reviewer` checks `XTIFFInitialize` idempotency and prior extender chaining; `safety-reviewer` verifies zero tag-list mutation races.

### `S2-T06` — GeoKey Directory 1.0 & OGC 1.1 Read/Write Engine
- **Status**: DONE (`5/5 PASS`, `git_sha = 784f315cca67a874`)
- **Dependencies**: `S2-T05`
- **Crate / Paths**: `crates/libgeotiff-core/src/geokeys.rs`
- **Scope & Deliverables**:
  - Implement GeoKey directory parsing & serialization supporting both GeoTIFF 1.0 (`1.1.0`) and OGC GeoTIFF 1.1 (`1.1.1`) (`GTIFSetVersionNumbers`, `GTIFDirectoryInfo`, `GTIFWriteKeys`).
  - Implement `GTIFKeyInfo`, `GTIFKeyGet`, `GTIFKeyGetASCII`, `GTIFKeyGetSHORT`, `GTIFKeyGetDOUBLE`, `GTIFKeySet`: ascending key sort, inline vs `GeoKeyDirectoryTag` offset `SHORT` storage, `GeoDoubleParamsTag` packing, `|`-delimited NUL-terminated `GeoAsciiParamsTag` packing/trimming, and `MAX_KEYS`/`MAX_VALUES` boundary parity.
- **Verification & >99% Coverage**: Out-of-order key sorting, single vs array `SHORT`/`DOUBLE`/`ASCII` round-trips, truncated/corrupt `GeoKeyDirectory` tag recovery, OGC 1.1 key revisions, >99% coverage.
- **5-Model Review Focus**: `spec-reviewer` audits OGC 19-008r4 `|` ASCII terminator & `KeyEntry` layout rules; `conformance-reviewer` compares `GTIFWriteKeys` binary tags byte-for-byte with `libgeotiff` 1.7.4.

### `S2-T07` — GeoTIFF Symbolic Dictionaries, Text `GTIFPrint` & `GTIFImport`
- **Status**: DONE (`5/5 PASS`, `git_sha = 784f315cca67a874`)
- **Dependencies**: `S2-T06`
- **Crate / Paths**: `crates/libgeotiff-core/src/{registry,print_import}.rs`
- **Scope & Deliverables**:
  - Complete GeoTIFF 1.0 & OGC 1.1 symbolic name/code tables matching `geokeys*.inc`, `epsg_*.inc`, `geo_ctrans.inc`, `geovalues.h`, and `geonames.h`.
  - Implement `GTIFKeyName`, `GTIFKeyNameEx`, `GTIFValueName`, `GTIFValueNameEx`, `GTIFTypeName`, `GTIFTagName`, `GTIFKeyCode`, `GTIFValueCode`, `GTIFTypeCode`, `GTIFTagCode`, plus exact `GTIFPrint` & `GTIFImport` metadata round-trip text parser/emitter.
- **Verification & >99% Coverage**: Every enum key/value code round-trips through `Name`/`Code`, `GTIFPrint` -> `GTIFImport` fidelity against `listgeo` golden outputs, unknown code formatting (`Unknown-<id>`), >99% coverage.
- **5-Model Review Focus**: `conformance-reviewer` compares `GTIFPrint`/`GTIFValueNameEx` strings character-for-character against `libgeotiff` 1.7.4.

### `S2-T08` — Raster <-> PCS Coordinate Transformations (`GTIFImageToPCS` & `GTIFPCSToImage`)
- **Status**: DONE (`5/5 PASS`, `git_sha = 784f315cca67a874`)
- **Dependencies**: `S2-T05`, `S2-T06`
- **Crate / Paths**: `crates/libgeotiff-core/src/trans.rs`
- **Scope & Deliverables**:
  - Implement `GTIFImageToPCS` and `GTIFPCSToImage` following GeoTIFF spec precedence: `ModelTransformationTag (34264)` (full 4x4 affine inversion), single tiepoint + `ModelPixelScaleTag (33550)`, and multi-tiepoint (`>= 3` tiepoints in `33922`) affine least-squares / polynomial model, plus `PixelIsArea` vs `PixelIsPoint` conventions and singular matrix failure handling.
- **Verification & >99% Coverage**: Rotated/sheared affine matrices, multi-tiepoint GCP grids, singular matrix error paths, numerical inversion parity vs `libgeotiff`, >99% coverage.
- **5-Model Review Focus**: `spec-reviewer` audits `ModelTransformation` row-major vs raster orientation & `PixelIsPoint`; `safety-reviewer` checks singular/NaN matrix guards.

### `S2-T09` — Projection Normalization (`GTIFGetDefn`) & MapSys/Angle/PROJ.4 Integration
- **Status**: DONE (`5/5 PASS`, `git_sha = 784f315cca67a874`)
- **Dependencies**: `S2-T02`, `S2-T03`, `S2-T04`, `S2-T06`, `S2-T07`, `S2-T08`
- **Crate / Paths**: `crates/libgeotiff-core/src/normalize.rs`
- **Scope & Deliverables**:
  - Implement `GTIFGetDefn`, `GTIFPrintDefn[Ex]`, `GTIFGet{PCS,ProjTRF,GCS,Datum,Ellipsoid,PM,UOMLength,UOMAngle}Info[Ex]` backed by `proj-lite-rs`.
  - Implement `GTIFAngleStringToDD`, `GTIFAngleToDD`, `GTIFDecToDMS`, `GTIFMapSysToPCS`, `GTIFMapSysToProj`, `GTIFPCSToMapSys`, `GTIFProjToMapSys`, `GTIFGetProj4Defn`, `GTIFSetFromProj4`, `GTIFProj4ToLatLong`, and `GTIFProj4FromLatLong` (including libgeotiff 1.7.3+ angular UOM conversion to decimal degrees when `ProjCoordTransGeoKey` is present!).
- **Verification & >99% Coverage**: Differential test comparing every field of `GTIFDefn` across 500+ GeoTIFF variants (WGS84, WebMercator, UTM, StatePlane, PolarStereographic, Albers, custom user-defined ellipsoids/units/TOWGS84, angular grad/radian overrides) against `libgeotiff` 1.7.4; >99% coverage.
- **5-Model Review Focus**: `conformance-reviewer` validates the 1.7.3+ angular-to-degrees normalization rule & `TOWGS84` population; `coverage-reviewer` audits every `CT_*` & `MapSys_*` branch.

---

### Milestone 2C: `libgeotiff-cabi`, C Headers, CLI Tools & Stage 2 Release Gate

### `S2-T10` — Drop-In GeoTIFF C Headers & `#[repr(C)]` ABI Struct Parity
- **Status**: DONE (`5/5 PASS`, `git_sha = 784f315cca67a874`)
- **Dependencies**: `S2-T09`, `S1-T21`
- **Crate / Paths**: `include/geotiff/{geotiff.h,geotiffio.h,xtiffio.h,geo_normalize.h,geo_simpletags.h,geo_tiffp.h,geo_keyp.h,geokeys.h,geovalues.h,geonames.h,cpl_serv.h,geo_config.h,*.inc}`, `crates/libgeotiff-cabi/src/abi_types.rs`
- **Scope & Deliverables**:
  - Provide complete Apache-2.0 drop-in C headers matching LibGeoTIFF 1.7.4 (`LIBGEOTIFF_MAJOR_VERSION=1`, `MINOR=7`, `PATCH=4`, `GvCurrentVersion=1`, `GEOTIFF_SPEC_1_0_*`, `GEOTIFF_SPEC_1_1_*`, `HAVE_TIFFClientOpenExt`).
  - Mirror `GTIFDefn`, `ST_TIFF`, `ST_KEY`, `TIFFMethod`, `GeoKey`, `KeyEntry`, `KeyHeader`, and `_gtiff_size[]` with compile/C-probe `sizeof`/`offsetof` assertions.
- **Verification & >99% Coverage**: C11/C++20 header compilation + ABI struct layout test suite across all 5 OS targets, >99% coverage.
- **5-Model Review Focus**: `conformance-reviewer` verifies `GEO_NORMALIZE_DISABLE_TOWGS84` compatibility and header inclusion order (`xtiffio.h` + `tiffio.h`).

### `S2-T11` — `libgeotiff-cabi` Exported Functions, Variadic `GTIFKeySet`, `gtCPL*`/`gtCSL*` & `XTIFF*` Symbols
- **Status**: DONE (`5/5 PASS`, `git_sha = 784f315cca67a874`)
- **Dependencies**: `S2-T10`, `S0-T05`, `S1-T22`
- **Crate / Paths**: `crates/libgeotiff-cabi/src/`
- **Scope & Deliverables**:
  - Implement all ~95 exported C symbols & globals observed in `libgeotiff.so.5`: `XTIFF*`, `GTIF*`, `ST_*`, `_GTIF*`, `_gtiff_size`, `GTIFStrtod`, `gtSetCSVFilenameHook`, `GTIFDeaccessCSV`, and full `cpl_serv.h` exports (`gtCPLMalloc/Calloc/Realloc/Strdup/ReadLine/Error*`, `gtCSLAddString/Count/GetField/Destroy/Duplicate/TokenizeString*`, `gt_CPLAssert`).
  - Implement stable-Rust variadic `GTIFKeySet` & `gtCPLError` via `c-variadic-abi`; protect every FFI entrypoint with `catch_unwind` and thread-safe error callback dispatch.
- **Verification & >99% Coverage**: Standalone C11/C++20 tests invoking every single exported symbol (including `GTIFNewWithMethods*` custom C vtables, `GTIFAttachPROJContext`, `GTIFKeySet` varargs promotion, `FILE*` printing via `GTIFPrintDefn`), panic-firewall tests, ASan/LSan clean, >99% coverage.
- **5-Model Review Focus**: `safety-reviewer` audits `GTIFKeyGet` output buffer sizes, `GTIFKeyGetASCII`, custom `TIFFMethod` pointer validation, and `catch_unwind`; `conformance-reviewer` verifies `GTIFFreeMemory` vs `_GTIFFree` allocator symmetry.

### `S2-T12` — `libgeotiff` Shared/Static Symbol Packaging, `libgeotiff.pc` & 5-OS Build
- **Status**: DONE (`5/5 PASS`, `git_sha = 784f315cca67a874`)
- **Dependencies**: `S2-T11`, `S1-T23`
- **Crate / Paths**: `crates/libgeotiff-cabi/{build.rs,libgeotiff.map,geotiff.def,libgeotiff.pc.in}`
- **Scope & Deliverables**:
  - Package `libgeotiff.so.5`, `libgeotiff.a`, `geotiff.dll` + `geotiff.lib`, `libgeotiff.5.dylib` + Universal2, and `libgeotiff.pc` (`Requires.private: libtiff-4` — zero `proj` or `sqlite3` external C runtime dependencies!).
- **Verification & >99% Coverage**: `scripts/check_abi_symbols.py` checks 100% symbol parity with Debian `libgeotiff.so.5`; `scripts/check_win2011_imports.py` verifies NT 6.1 hygiene; `ldd`/`otool -L` confirms zero `libproj`/`libsqlite3` runtime dependencies; >99% coverage.
- **5-Model Review Focus**: `conformance-reviewer` validates `nm -D` symbol parity & `cmake` `FindGeoTIFF` detection; `safety-reviewer` audits dynamic CRT/musl/RELRO packaging.

### `S2-T13` — Stage 2 CLI Tools (`listgeo`, `applygeo`, `geotifcp`)
- **Status**: DONE (`5/5 PASS`, `git_sha = 784f315cca67a874`)
- **Dependencies**: `S2-T09`, `S2-T12`
- **Crate / Paths**: `crates/libgeotiff-cli/src/bin/{listgeo,applygeo,geotifcp}.rs`
- **Scope & Deliverables**:
  - Pure-Rust (`#![forbid(unsafe_code)]`) drop-in replacements for `listgeo` (`-d`, `-tfw`, `-proj4`, `-no_norm`, `-st_test`, `-t`), `applygeo` (inject `.tfw`/worldfile into GeoTIFF), and `geotifcp` (`-g` GeoKey metadata file, `-4` PROJ.4 string, `-e` worldfile, `-c` compression, `-p` planar, `-t` tiling, `-r` rows/strip, `-8` BigTIFF).
- **Verification & >99% Coverage**: Exact CLI output parity against Debian `geotiff-bin` (`listgeo`, `applygeo`, `geotifcp`) across Classic/BigTIFF, compressed tiles, `.tfw` round-trips, and bad CLI arg error tests, >99% coverage.
- **5-Model Review Focus**: `conformance-reviewer` compares `listgeo` stdout formatting line-by-line against upstream `geotiff-bin`; `safety-reviewer` fuzzes `geotifcp -g` parser.

### `S2-T14` — Full-Stack GDAL `GTiff`/`COG`, OGC GeoTIFF 1.1 & Fuzz Integration Suite
- **Status**: DONE (`5/5 PASS`, `git_sha = 784f315cca67a874`)
- **Dependencies**: `S2-T12`, `S2-T13`
- **Crate / Paths**: `crates/diff-harness/tests/geotiff_suite.rs`, `fuzz/fuzz_targets/`, `BUGS.md`
- **Scope & Deliverables**:
  - Test rewritten `libgeotiff.so.5` + `libtiff.so.6` jointly under system `GDAL` (`gdal_translate -of COG`, `gdalwarp`, `gdalinfo`), Python `osgeo.gdal` / `rasterio` (if present), and OGC GeoTIFF 1.1 conformance test vectors (2D + 3D + Vertical CRS).
  - Run `libgeotiff` fuzz targets (`geokey_parse`, `gtif_import`, `sqlite_proj_db`) under ASan/UBSan and append any newly uncovered `libtiff`, `libgeotiff`, or GeoTIFF 1.0/1.1 / COG spec defects to `BUGS.md`.
- **Verification & >99% Coverage**: 100% OGC GeoTIFF 1.1 & GDAL COG/GTiff pass, zero fuzz crashes, >99% workspace coverage across Stage 1 + Stage 2 combined.
- **5-Model Review Focus**: `spec-reviewer` audits OGC `19-008r4` & COG `21-026` test conformance and Stage 2 `BUG-SPEC-*` entries; `coverage-reviewer` verifies zero gaps <99.01% anywhere in workspace; `conformance-reviewer` audits `BUG-GEOTIFF-*` entries.

### `S2-T15` — Stage 2 Final Release Audit, Cross-OS Sign-Off & `libtiff-rs-experimental` Verification
- **Status**: DONE (`5/5 PASS`, `git_sha = 130aa40d0e994bf7`)
- **Dependencies**: `S2-T14`
- **Crate / Paths**: `reports/stage2_final_report.md`, `BUGS.md`, `.agents/reviews/S2-T15/`
- **Scope & Deliverables**:
  - Execute final end-to-end release pipeline across all 5 OS targets (Debian, Alpine, Fedora, Windows 2011/11, macOS), confirm zero C dependencies (`cargo tree`/`ldd`/`otool`/`dumpbin`), 100% `Apache-2.0` (`cargo deny check`), >99.0% line/region/branch coverage across every crate in the workspace, audit and validate every entry in `BUGS.md` (with verified regression tests), and publish final conformance & performance report.
- **Verification & >99% Coverage**: Full CI green, `scripts/check_coverage.py` >99.0%, `scripts/review_gate.py --all-tasks` 100% pass, `BUGS.md` completeness audit pass.
- **5-Model Review Focus**: All 5 distinct-model reviewers execute holistic sign-off (`5/5 PASS`, `0` open P0–P2 across the entire `libtiff-rs-experimental` project).
